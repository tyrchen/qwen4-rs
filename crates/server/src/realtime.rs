//! Fish Audio Realtime1-Mini full-duplex voice agent server plugin (`WS /v1/realtime` &
//! `WS /v1/atd/session`) reusing `VoxCPM2` for low-latency streaming speech output
//! (`clade:RFC-134`).
#![forbid(unsafe_code)]

use std::{
    any::Any,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use axum::{
    Router,
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    response::IntoResponse,
    routing::get,
};
use fish_atd::{AtdSessionOptions, AtdStreamingSession, FishAtdModel};
use fish_audio_encoder::{feat_extract_output_len, frames_available};
use fish_duplex::{
    ClientEvent, DuplexAction, DuplexSession, ErrorBody, SentenceChunker, ServerEvent,
    TalkerAudioChunk, TalkerStream, decimate_48k_to_24k, decode_wire_audio,
};
use fish_thinker::{FishThinkerModel, GenerateOptions, ThinkerStreamEvent};
use futures_util::{SinkExt as _, StreamExt as _};
use serde::Deserialize;
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tokio::sync::mpsc;
use tracing::{debug, warn};
use uuid::Uuid;
use voxcpm_rs_core::{StreamEvent, SynthesisRequest};

use crate::{
    plugin::{CapabilityPlugin, PluginContext, PluginRegistration},
    tts::{LoadedVoxCpm, TtsActorHandle},
};

/// Default catalog ID for `fishaudio/realtime1-mini-atd`.
pub const DEFAULT_ATD_MODEL_ID: &str = "fish-realtime1-mini-atd";
/// Default catalog ID for `fishaudio/realtime1-mini-thinker`.
pub const DEFAULT_THINKER_MODEL_ID: &str = "fish-realtime1-mini-thinker";
/// Default catalog ID for VoxCPM2 Talker.
pub const DEFAULT_TALKER_MODEL_ID: &str = "voxcpm2";

/// Resident GPU-loaded `FishAtdModel` inside [`ModelManager`].
#[derive(Debug)]
pub struct LoadedFishAtd {
    model: Arc<FishAtdModel<tensa::DefaultBackend>>,
    capabilities: Vec<ModelCapability>,
}

impl LoadedFishAtd {
    /// Returns a cloned handle to the underlying GPU-resident ATD model.
    #[must_use]
    pub fn model(&self) -> Arc<FishAtdModel<tensa::DefaultBackend>> {
        Arc::clone(&self.model)
    }
}

impl LoadedModel for LoadedFishAtd {
    fn memory_bytes(&self) -> u64 {
        self.model.memory_bytes() as u64
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for `fishaudio/realtime1-mini-atd`.
#[derive(Debug)]
pub struct FishAtdLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
}

impl FishAtdLoader {
    /// Creates a new ATD loader pointing at `model_dir`.
    #[must_use]
    pub fn new(backend: Arc<tensa::DefaultBackend>, model_dir: PathBuf) -> Self {
        Self { backend, model_dir }
    }
}

impl ModelLoader for FishAtdLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model =
            FishAtdModel::load(Arc::clone(&self.backend), &self.model_dir).map_err(|e| {
                RuntimeError::LoadFailed {
                    id: desc.id.clone(),
                    reason: e.to_string(),
                }
            })?;
        Ok(Box::new(LoadedFishAtd {
            model: Arc::new(model),
            capabilities: desc.capabilities.clone(),
        }))
    }
}

/// Resident GPU-loaded `FishThinkerModel` inside [`ModelManager`].
#[derive(Debug)]
pub struct LoadedFishThinker {
    model: Arc<FishThinkerModel<tensa::DefaultBackend>>,
    capabilities: Vec<ModelCapability>,
}

impl LoadedFishThinker {
    /// Returns a cloned handle to the underlying GPU-resident Thinker model.
    #[must_use]
    pub fn model(&self) -> Arc<FishThinkerModel<tensa::DefaultBackend>> {
        Arc::clone(&self.model)
    }
}

impl LoadedModel for LoadedFishThinker {
    fn memory_bytes(&self) -> u64 {
        self.model.memory_bytes() as u64
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] for `fishaudio/realtime1-mini-thinker`.
#[derive(Debug)]
pub struct FishThinkerLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
}

impl FishThinkerLoader {
    /// Creates a new Thinker loader pointing at `model_dir`.
    #[must_use]
    pub fn new(backend: Arc<tensa::DefaultBackend>, model_dir: PathBuf) -> Self {
        Self { backend, model_dir }
    }
}

impl ModelLoader for FishThinkerLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model =
            FishThinkerModel::load(Arc::clone(&self.backend), &self.model_dir).map_err(|e| {
                RuntimeError::LoadFailed {
                    id: desc.id.clone(),
                    reason: e.to_string(),
                }
            })?;
        Ok(Box::new(LoadedFishThinker {
            model: Arc::new(model),
            capabilities: desc.capabilities.clone(),
        }))
    }
}

/// [`TalkerStream`] adapter driving `tensa`'s resident `VoxCPM2` streaming GPU actor
/// (`48 kHz -> 24 kHz` FIR decimation + cooperative barge-in cancellation).
#[derive(Debug, Clone)]
pub struct VoxCpmTalker {
    handle: TtsActorHandle,
}

impl VoxCpmTalker {
    /// Wraps an active [`TtsActorHandle`] from [`LoadedVoxCpm`].
    #[must_use]
    pub const fn new(handle: TtsActorHandle) -> Self {
        Self { handle }
    }
}

impl TalkerStream for VoxCpmTalker {
    fn synthesize_sentence(
        &self,
        generation_id: u64,
        sentence: String,
        _voice: Option<String>,
        cancel: Arc<AtomicBool>,
        tx: mpsc::Sender<TalkerAudioChunk>,
    ) {
        let handle = self.handle.clone();
        tokio::spawn(async move {
            if cancel.load(Ordering::Acquire) {
                return;
            }
            let req = SynthesisRequest::builder().text(sentence.clone()).build();
            let Ok(mut stream_rx) = handle.synthesize_stream(req).await else {
                return;
            };
            let mut first = true;
            while let Some(ev) = stream_rx.recv().await {
                if cancel.load(Ordering::Acquire) {
                    drop(stream_rx);
                    return;
                }
                match ev {
                    StreamEvent::Chunk(chunk) => {
                        let pcm_24k = if chunk.sample_rate == 48_000 {
                            decimate_48k_to_24k(&chunk.samples)
                        } else {
                            fish_duplex::resample_linear(
                                &chunk.samples,
                                chunk.sample_rate as usize,
                                24_000,
                            )
                        };
                        let msg = TalkerAudioChunk {
                            generation_id,
                            sentence_text: if first { Some(sentence.clone()) } else { None },
                            pcm_24k,
                            is_sentence_end: false,
                        };
                        first = false;
                        if tx.send(msg).await.is_err() {
                            return;
                        }
                    }
                    StreamEvent::Done(_) => {
                        let _ = tx
                            .send(TalkerAudioChunk {
                                generation_id,
                                sentence_text: if first { Some(sentence.clone()) } else { None },
                                pcm_24k: Vec::new(),
                                is_sentence_end: true,
                            })
                            .await;
                        return;
                    }
                    StreamEvent::Error(err) => {
                        warn!(error = %err, "VoxCPM2 streaming synthesis failed during realtime turn");
                        return;
                    }
                }
            }
        });
    }
}

/// Shared state mounted on `/v1/realtime` and `/v1/atd/session`.
#[derive(Debug, Clone)]
pub struct RealtimeRouterState {
    models: ModelManager,
    atd_model_id: String,
    thinker_model_id: String,
    tts_model_id: String,
}

/// Builds the `/v1` sub-router exposing `WS /v1/realtime` and `WS /v1/atd/session`.
pub fn realtime_v1_router(state: RealtimeRouterState) -> Router {
    Router::new()
        .route("/realtime", get(ws_realtime_upgrade))
        .route("/atd/session", get(ws_atd_upgrade))
        .with_state(state)
}

async fn ws_realtime_upgrade(
    ws: WebSocketUpgrade,
    State(state): State<RealtimeRouterState>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_realtime_ws(socket, state))
}

async fn ws_atd_upgrade(
    ws: WebSocketUpgrade,
    State(state): State<RealtimeRouterState>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_atd_ws(socket, state))
}

async fn send_server_event(
    ws_tx: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    ev: &ServerEvent,
) -> bool {
    match serde_json::to_string(ev) {
        Ok(json) => ws_tx.send(Message::Text(json.into())).await.is_ok(),
        Err(_) => false,
    }
}

async fn handle_realtime_ws(socket: WebSocket, state: RealtimeRouterState) {
    let (mut ws_tx, mut ws_rx) = socket.split();

    // Acquire ATD + Thinker + VoxCPM2 atomically as a co-resident composite lease!
    let leases = match state
        .models
        .acquire_composite(
            &[
                state.atd_model_id.as_str(),
                state.thinker_model_id.as_str(),
                state.tts_model_id.as_str(),
            ],
            AcquireOptions::default(),
        )
        .await
    {
        Ok(l) => l,
        Err(err) => {
            let _ = send_server_event(
                &mut ws_tx,
                &ServerEvent::Error {
                    error: ErrorBody {
                        code: "model_unavailable",
                        message: err.to_string(),
                    },
                },
            )
            .await;
            return;
        }
    };

    let Some(atd_loaded) = leases[0].downcast_ref::<LoadedFishAtd>() else {
        return;
    };
    let Some(thinker_loaded) = leases[1].downcast_ref::<LoadedFishThinker>() else {
        return;
    };
    let Some(voxcpm_loaded) = leases[2].downcast_ref::<LoadedVoxCpm>() else {
        return;
    };

    let atd_model = atd_loaded.model();
    let thinker_model = thinker_loaded.model();
    let talker = Arc::new(VoxCpmTalker::new(voxcpm_loaded.handle()));

    let Ok(mut atd_session) = AtdStreamingSession::new(atd_model, AtdSessionOptions::default())
    else {
        return;
    };

    let (mut duplex, created_ev) = DuplexSession::new(&format!(
        "{}+{}",
        state.thinker_model_id, state.tts_model_id
    ));
    if !send_server_event(&mut ws_tx, &created_ev).await {
        return;
    }

    let (talker_tx, mut talker_rx) = mpsc::channel::<TalkerAudioChunk>(32);
    let (gen_done_tx, mut gen_done_rx) = mpsc::channel::<(u64, Vec<ServerEvent>)>(8);

    loop {
        tokio::select! {
            Some(chunk) = talker_rx.recv() => {
                for action in duplex.on_talker_chunk(chunk) {
                    if let DuplexAction::SendEvent(ev) = action
                        && !send_server_event(&mut ws_tx, &ev).await
                    {
                        return;
                    }
                }
            }
            Some((gen_id, extra_events)) = gen_done_rx.recv() => {
                for ev in extra_events {
                    if !send_server_event(&mut ws_tx, &ev).await {
                        return;
                    }
                }
                for action in duplex.on_generation_complete(gen_id) {
                    if let DuplexAction::SendEvent(ev) = action
                        && !send_server_event(&mut ws_tx, &ev).await
                    {
                        return;
                    }
                }
            }
            incoming = ws_rx.next() => {
                let Some(Ok(msg)) = incoming else {
                    break;
                };
                let text = match msg {
                    Message::Text(t) => t,
                    Message::Close(_) => break,
                    _ => continue,
                };
                let event: ClientEvent = match serde_json::from_str(&text) {
                    Ok(ev) => ev,
                    Err(err) => {
                        let _ = send_server_event(
                            &mut ws_tx,
                            &ServerEvent::Error {
                                error: ErrorBody {
                                    code: "invalid_event",
                                    message: err.to_string(),
                                },
                            },
                        )
                        .await;
                        continue;
                    }
                };
                match event {
                    ClientEvent::SessionUpdate { session } => {
                        let updated = duplex.apply_update(session);
                        if !send_server_event(&mut ws_tx, &updated).await {
                            return;
                        }
                    }
                    ClientEvent::InputAudioBufferAppend { audio } => {
                        let wire_pcm = match decode_wire_audio(&audio, duplex.input_format()) {
                            Ok(s) => s,
                            Err(msg) => {
                                let _ = send_server_event(
                                    &mut ws_tx,
                                    &ServerEvent::Error {
                                        error: ErrorBody {
                                            code: "invalid_audio",
                                            message: msg,
                                        },
                                    },
                                )
                                .await;
                                continue;
                            }
                        };
                        let (atd_chunks, playout_actions) = duplex.ingest_caller_audio(&wire_pcm);
                        for action in playout_actions {
                            if let DuplexAction::SendEvent(ev) = action
                                && !send_server_event(&mut ws_tx, &ev).await
                            {
                                return;
                            }
                        }
                        for pcm_chunk in atd_chunks {
                            let playing = duplex.is_assistant_playing();
                            let step_res = match atd_session.step(&pcm_chunk, playing) {
                                Ok(r) => r,
                                Err(err) => {
                                    warn!(error = %err, "ATD chunk step failed");
                                    continue;
                                }
                            };
                            debug!(
                                chunk = step_res.chunk,
                                token = %step_res.decoded_token,
                                step_ms = step_res.step_ms,
                                "ATD step"
                            );
                            for action in duplex.on_atd_token(step_res.decoded_token) {
                                match action {
                                    DuplexAction::SendEvent(ev) => {
                                        if !send_server_event(&mut ws_tx, &ev).await {
                                            return;
                                        }
                                    }
                                    DuplexAction::StartGeneration {
                                        generation_id,
                                        response_id,
                                        caller_audio_16k,
                                        cancel,
                                    } => {
                                        spawn_thinker_and_talker(
                                            Arc::clone(&thinker_model),
                                            Arc::clone(&talker),
                                            generation_id,
                                            response_id,
                                            duplex.voice().map(str::to_owned),
                                            caller_audio_16k,
                                            cancel,
                                            talker_tx.clone(),
                                            gen_done_tx.clone(),
                                        );
                                    }
                                    DuplexAction::CancelGeneration { .. } => {}
                                }
                            }
                        }
                    }
                    ClientEvent::InputAudioBufferClear | ClientEvent::ConversationItemCreate { .. } => {}
                    ClientEvent::ResponseCancel => {
                        for action in duplex.on_client_cancel() {
                            if let DuplexAction::SendEvent(ev) = action
                                && !send_server_event(&mut ws_tx, &ev).await
                            {
                                return;
                            }
                        }
                    }
                }
            }
        }
    }
    drop(leases);
}

#[allow(clippy::too_many_arguments)]
fn spawn_thinker_and_talker(
    thinker: Arc<FishThinkerModel<tensa::DefaultBackend>>,
    talker: Arc<VoxCpmTalker>,
    generation_id: u64,
    response_id: String,
    voice: Option<String>,
    caller_audio_16k: Vec<f32>,
    cancel: Arc<AtomicBool>,
    talker_tx: mpsc::Sender<TalkerAudioChunk>,
    gen_done_tx: mpsc::Sender<(u64, Vec<ServerEvent>)>,
) {
    tokio::task::spawn_blocking(move || {
        let mut tool_events = Vec::new();
        let Ok(mut cache) = thinker.new_cache(4096) else {
            let _ = gen_done_tx.blocking_send((generation_id, tool_events));
            return;
        };
        let n_audio_tokens = feat_extract_output_len(frames_available(caller_audio_16k.len()));
        if n_audio_tokens == 0 {
            let _ = gen_done_tx.blocking_send((generation_id, tool_events));
            return;
        }
        let pad_id = thinker.config().audio_pad_token_id;
        let prompt: Vec<u32> = std::iter::repeat_n(pad_id, n_audio_tokens).collect();
        let mut chunker = SentenceChunker::default();
        let opts = GenerateOptions::default();

        let _ = thinker.generate_stream(
            &mut cache,
            &prompt,
            &[caller_audio_16k.as_slice()],
            &opts,
            &cancel,
            |ev| match ev {
                ThinkerStreamEvent::ThinkingDelta(_) => {}
                ThinkerStreamEvent::SpeakDelta(delta) => {
                    for sentence in chunker.push(&delta) {
                        talker.synthesize_sentence(
                            generation_id,
                            sentence,
                            voice.clone(),
                            Arc::clone(&cancel),
                            talker_tx.clone(),
                        );
                    }
                }
                ThinkerStreamEvent::ToolCall(call) => {
                    tool_events.push(ServerEvent::FunctionCallArgumentsDone {
                        response_id: response_id.clone(),
                        call_id: format!("call_{}", Uuid::new_v4().simple()),
                        name: call.name,
                        arguments: call.arguments.to_string(),
                    });
                }
            },
        );
        if !cancel.load(Ordering::Acquire)
            && let Some(tail) = chunker.flush()
        {
            talker.synthesize_sentence(generation_id, tail, voice, Arc::clone(&cancel), talker_tx);
        }
        let _ = gen_done_tx.blocking_send((generation_id, tool_events));
    });
}

/// Standalone ATD WebSocket message for `WS /v1/atd/session`.
#[derive(Debug, Deserialize)]
struct AtdWsChunkMsg {
    /// Base64 16 kHz signed 16-bit PCM chunk (`5360` samples first chunk, `5120` thereafter).
    pcm16_b64: String,
    /// Whether assistant audio is currently playing.
    #[serde(default)]
    playing: bool,
}

async fn handle_atd_ws(socket: WebSocket, state: RealtimeRouterState) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let lease = match state
        .models
        .acquire(&state.atd_model_id, AcquireOptions::default())
        .await
    {
        Ok(l) => l,
        Err(err) => {
            let _ = ws_tx
                .send(Message::Text(
                    serde_json::json!({ "error": err.to_string() })
                        .to_string()
                        .into(),
                ))
                .await;
            return;
        }
    };
    let Some(atd) = lease.downcast_ref::<LoadedFishAtd>() else {
        return;
    };
    let Ok(mut session) = AtdStreamingSession::new(atd.model(), AtdSessionOptions::default())
    else {
        return;
    };

    while let Some(Ok(msg)) = ws_rx.next().await {
        let Message::Text(text) = msg else {
            if matches!(msg, Message::Close(_)) {
                break;
            }
            continue;
        };
        let Ok(req) = serde_json::from_str::<AtdWsChunkMsg>(&text) else {
            continue;
        };
        let Ok(samples) =
            decode_wire_audio(&req.pcm16_b64, fish_duplex::WireAudioFormat::Pcm16_24k)
        else {
            continue;
        };
        match session.step(&samples, req.playing) {
            Ok(res) => {
                if let Ok(json) = serde_json::to_string(&res)
                    && ws_tx.send(Message::Text(json.into())).await.is_err()
                {
                    break;
                }
            }
            Err(err) => {
                let _ = ws_tx
                    .send(Message::Text(
                        serde_json::json!({ "error": err.to_string() })
                            .to_string()
                            .into(),
                    ))
                    .await;
                break;
            }
        }
    }
    drop(lease);
}

/// Open-Closed [`CapabilityPlugin`] registering Fish Audio Realtime1-Mini (`ATD` + `Thinker`)
/// and mounting `WS /v1/realtime` + `WS /v1/atd/session` when local weights are configured.
#[derive(Debug)]
pub struct FishRealtimePlugin {
    backend: Arc<tensa::DefaultBackend>,
    atd_model_dir: Option<PathBuf>,
    thinker_model_dir: Option<PathBuf>,
    atd_model_id: String,
    thinker_model_id: String,
    tts_model_id: String,
}

impl FishRealtimePlugin {
    /// Creates a new [`FishRealtimePlugin`].
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        atd_model_dir: Option<PathBuf>,
        thinker_model_dir: Option<PathBuf>,
        tts_model_id: String,
    ) -> Self {
        Self {
            backend,
            atd_model_dir,
            thinker_model_dir,
            atd_model_id: DEFAULT_ATD_MODEL_ID.to_owned(),
            thinker_model_id: DEFAULT_THINKER_MODEL_ID.to_owned(),
            tts_model_id,
        }
    }
}

impl CapabilityPlugin for FishRealtimePlugin {
    fn name(&self) -> &'static str {
        "fish-realtime"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        const GIB: u64 = 1024 * 1024 * 1024;
        let atd_dir = self
            .atd_model_dir
            .clone()
            .or_else(|| std::env::var_os("TENSA_FISH_ATD_DIR").map(PathBuf::from));
        let thinker_dir = self
            .thinker_model_dir
            .clone()
            .or_else(|| std::env::var_os("TENSA_FISH_THINKER_DIR").map(PathBuf::from));

        let mut reg = PluginRegistration::default();
        let mut any_registered = false;

        if let Some(dir) = atd_dir
            && dir.join("config.json").is_file()
        {
            ctx.models.register_model(
                ModelDescriptor {
                    id: self.atd_model_id.clone(),
                    family: "fish-atd".to_owned(),
                    capabilities: vec![ModelCapability::TurnDetection],
                    estimated_bytes: 6 * GIB,
                    source_path: Some(dir.clone()),
                    default_keep_alive_s: Some(ctx.default_keep_alive_s),
                },
                Arc::new(FishAtdLoader::new(Arc::clone(&self.backend), dir)),
            );
            reg.registered_models.push(self.atd_model_id.clone());
            reg.advertised_capabilities
                .push("turn-detection".to_owned());
            any_registered = true;
        }

        if let Some(dir) = thinker_dir
            && dir.join("config.json").is_file()
        {
            ctx.models.register_model(
                ModelDescriptor {
                    id: self.thinker_model_id.clone(),
                    family: "fish-thinker".to_owned(),
                    capabilities: vec![ModelCapability::Chat, ModelCapability::Realtime],
                    estimated_bytes: 21 * GIB,
                    source_path: Some(dir.clone()),
                    default_keep_alive_s: Some(ctx.default_keep_alive_s),
                },
                Arc::new(FishThinkerLoader::new(Arc::clone(&self.backend), dir)),
            );
            reg.registered_models.push(self.thinker_model_id.clone());
            reg.advertised_capabilities.push("realtime".to_owned());
            any_registered = true;
        }

        if !any_registered {
            return Ok(None);
        }

        let router_state = RealtimeRouterState {
            models: ctx.models.clone(),
            atd_model_id: self.atd_model_id.clone(),
            thinker_model_id: self.thinker_model_id.clone(),
            tts_model_id: self.tts_model_id.clone(),
        };
        reg.v1_router = Some(realtime_v1_router(router_state));
        Ok(Some(reg))
    }
}
