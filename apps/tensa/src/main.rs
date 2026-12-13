//! Unified `tensa` CLI and multi-model local inference daemon (`clade:RFC-109`).
#![forbid(unsafe_code)]

mod client;
#[cfg(feature = "qwen4")]
mod qwen4_provider;

use std::{
    io::{self, Write},
    net::SocketAddr,
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use tensa_core::Backend;
use tensa_runtime::{ArtifactStore, BackendMemoryDriver, JobManager, ModelManager, RuntimeConfig};
#[cfg(feature = "qwen4")]
use tensa_runtime::{ModelCapability, ModelDescriptor};
use tensa_server::{TensaServerState, build_platform_router};
use tower_http::services::{ServeDir, ServeFile};

use crate::client::TensaClient;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_URL: &str = "http://127.0.0.1:8420";
const GIB: u64 = 1024 * 1024 * 1024;

#[derive(Debug, Parser)]
#[command(
    name = "tensa",
    version = VERSION,
    about = "Unified native Rust multi-model AI runtime (LLM, TTS, ASR, Music, Video, SVG)"
)]
struct Cli {
    /// Base URL of a running `tensa serve` daemon.
    #[arg(long, env = "TENSA_URL", default_value = DEFAULT_URL, global = true)]
    url: String,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Inspect local GPU hardware, backend tier, and default memory budget.
    Hardware,
    /// Start the unified HTTP/SSE/UDS inference server and Studio UI.
    Serve {
        /// Bind address (`host:port`).
        #[arg(long, default_value = "127.0.0.1:8420")]
        bind: SocketAddr,
        /// Explicit GPU memory budget in GiB (defaults to 78% of recommended working set).
        #[arg(long)]
        memory_budget_gib: Option<u64>,
        /// Default idle TTL in seconds before unpinned models are automatically unloaded.
        #[arg(long, default_value_t = 300)]
        keep_alive_s: u64,
        /// Local data directory for SQLite history and generated artifacts.
        #[arg(long)]
        data_dir: Option<PathBuf>,
        /// Optional Unix Domain Socket path for zero-port local CLI access.
        #[arg(long)]
        uds: Option<PathBuf>,
        /// Optional local Qwen4 checkpoint directory to register for on-demand loading.
        #[arg(long)]
        qwen4_model_dir: Option<PathBuf>,
        /// Model ID exposed for `--qwen4-model-dir`.
        #[arg(long, default_value = "qwen4-35b-a3b")]
        qwen4_model_id: String,
        /// Optional Studio static frontend directory (defaults to `apps/studio/dist` if present).
        #[arg(long)]
        studio_dir: Option<PathBuf>,
    },
    /// Show live GPU memory usage and resident models on the running daemon.
    Ps,
    /// List all registered models and their capabilities/load states.
    Models,
    /// Pre-load a model into GPU memory on the running daemon.
    Load {
        /// Model identifier.
        model_id: String,
        /// Pin the model against LRU eviction and idle TTL expiry.
        #[arg(long)]
        pin: bool,
        /// Override idle TTL in seconds (`0` unloads immediately after each request).
        #[arg(long)]
        keep_alive_s: Option<u64>,
    },
    /// Unload one model (or `--all` idle models) to reclaim GPU memory immediately.
    Unload {
        /// Model identifier to unload.
        model_id: Option<String>,
        /// Unload every idle model.
        #[arg(long)]
        all: bool,
    },
    /// List or cancel asynchronous multimodal jobs.
    Jobs {
        /// Cancel the specified job ID.
        #[arg(long)]
        cancel: Option<String>,
    },
    /// Text generation / chat capability (Phase P1.5: backed by qwen4).
    Chat {
        /// Target model ID.
        #[arg(long, default_value = "qwen4-35b-a3b")]
        model: String,
        /// Prompt text.
        prompt: String,
    },
    /// Text-to-speech synthesis capability (Phase P2/P3: voxcpm & index-tts).
    Tts {
        /// Text to synthesize.
        text: String,
    },
    /// Automatic speech recognition capability (Phase P2: cohere-transcribe).
    Asr {
        /// Audio file path.
        audio: PathBuf,
    },
    /// Music generation capability (Phase P4: ace-music).
    Music {
        /// Music prompt.
        prompt: String,
    },
    /// Video generation capability (Phase P4: ltfx).
    Video {
        /// Video prompt.
        prompt: String,
    },
    /// Image-to-SVG vectorization capability (Phase P4: unlimited-svg).
    Svg {
        /// Input raster image path.
        image: PathBuf,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Command::Hardware => cmd_hardware(),
        Command::Serve {
            bind,
            memory_budget_gib,
            keep_alive_s,
            data_dir,
            uds,
            qwen4_model_dir,
            qwen4_model_id,
            studio_dir,
        } => {
            cmd_serve(
                bind,
                memory_budget_gib,
                keep_alive_s,
                data_dir,
                uds,
                qwen4_model_dir,
                qwen4_model_id,
                studio_dir,
            )
            .await
        }
        Command::Ps => cmd_ps(&cli.url).await,
        Command::Models => cmd_models(&cli.url).await,
        Command::Load {
            model_id,
            pin,
            keep_alive_s,
        } => cmd_load(&cli.url, &model_id, pin, keep_alive_s).await,
        Command::Unload { model_id, all } => cmd_unload(&cli.url, model_id.as_deref(), all).await,
        Command::Jobs { cancel } => cmd_jobs(&cli.url, cancel.as_deref()).await,
        Command::Chat { model, prompt } => {
            let mut out = io::stdout().lock();
            writeln!(
                out,
                "Chat target `{model}` on {} (prompt: {} chars).\n\
                 Start the daemon with `tensa serve --qwen4-model-dir <DIR>` or use the \
                 OpenAI-compatible `/v1/chat/completions` endpoint.",
                cli.url,
                prompt.chars().count()
            )?;
            Ok(())
        }
        Command::Tts { .. } => {
            bail!("TTS models (voxcpm / index-tts) will be migrated in Phase P2/P3 (clade:RFC-109)")
        }
        Command::Asr { .. } => {
            bail!("ASR models (cohere-transcribe) will be migrated in Phase P2 (clade:RFC-109)")
        }
        Command::Music { .. } => {
            bail!("Music models (ace-music) will be migrated in Phase P4 (clade:RFC-109)")
        }
        Command::Video { .. } => {
            bail!("Video models (ltfx) will be migrated in Phase P4 (clade:RFC-109)")
        }
        Command::Svg { .. } => {
            bail!("SVG models (unlimited-svg) will be migrated in Phase P4 (clade:RFC-109)")
        }
    }
}

fn cmd_hardware() -> Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "tensa hardware (v{VERSION})\n")?;
    let dev = tensa::DefaultBackend::open().context("failed to open default GPU backend")?;
    let caps = dev.caps();
    let max_ws = dev.recommended_max_working_set_bytes();
    let budget = max_ws.saturating_mul(78).saturating_div(100);
    writeln!(out, "  Backend       : {}", tensa::DefaultBackend::NAME)?;
    writeln!(out, "  Device        : {}", dev.device_name())?;
    if let Some(tier) = caps.metal_tier {
        writeln!(out, "  Metal tier    : {}", tier.as_str())?;
    }
    if let Some((maj, min)) = caps.compute_capability {
        writeln!(
            out,
            "  CUDA SM       : {maj}.{min} ({} SMs)",
            caps.compute_units
        )?;
    }
    writeln!(
        out,
        "  Features      : native_bf16={} matrix_units={} wide_gpu={}",
        caps.has_native_bf16, caps.has_matrix_units, caps.is_wide_gpu
    )?;
    writeln!(
        out,
        "  Working set   : {:.1} GiB (default 78% budget: {:.1} GiB)",
        max_ws as f64 / GIB as f64,
        budget as f64 / GIB as f64
    )?;
    writeln!(
        out,
        "  Allocated now : {:.2} MiB",
        dev.current_allocated_bytes() as f64 / (1024.0 * 1024.0)
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_serve(
    bind: SocketAddr,
    memory_budget_gib: Option<u64>,
    keep_alive_s: u64,
    data_dir: Option<PathBuf>,
    uds: Option<PathBuf>,
    qwen4_model_dir: Option<PathBuf>,
    qwen4_model_id: String,
    studio_dir: Option<PathBuf>,
) -> Result<()> {
    let backend =
        Arc::new(tensa::DefaultBackend::open().context("failed to initialize shared GPU backend")?);
    let driver = Arc::new(BackendMemoryDriver::new(Arc::clone(&backend)));
    let models = ModelManager::new(
        driver,
        RuntimeConfig {
            memory_budget_bytes: memory_budget_gib.map(|g| g.saturating_mul(GIB)),
            default_keep_alive: Duration::from_secs(keep_alive_s),
            ..RuntimeConfig::default()
        },
    );

    #[cfg_attr(not(feature = "qwen4"), allow(unused_mut))]
    let mut advertised_caps = Vec::new();
    #[cfg(feature = "qwen4")]
    if let Some(dir) = qwen4_model_dir {
        let loader = Arc::new(qwen4_provider::Qwen4Loader::new(
            Arc::clone(&backend),
            qwen4_rs_engine::ModelLoadOptions::default(),
        ));
        models.register_model(
            ModelDescriptor {
                id: qwen4_model_id.clone(),
                family: "qwen4".to_owned(),
                capabilities: vec![ModelCapability::Chat],
                estimated_bytes: 20 * GIB,
                source_path: Some(dir),
                default_keep_alive_s: Some(keep_alive_s),
            },
            loader,
        );
        advertised_caps.push("chat".to_owned());
    }
    #[cfg(not(feature = "qwen4"))]
    let _ = (qwen4_model_dir, qwen4_model_id);

    let watchdog = models.spawn_watchdog();
    let jobs = JobManager::new();
    let resolved_data_dir = data_dir.unwrap_or_else(default_data_dir);
    let artifacts = ArtifactStore::open(&resolved_data_dir).with_context(|| {
        format!(
            "failed to open artifact store at {}",
            resolved_data_dir.display()
        )
    })?;

    let mut router = build_platform_router(TensaServerState::new(
        models.clone(),
        jobs,
        artifacts,
        VERSION,
    ));

    let studio_path = studio_dir.unwrap_or_else(|| PathBuf::from("apps/studio/dist"));
    if tokio::fs::try_exists(studio_path.join("index.html"))
        .await
        .unwrap_or(false)
    {
        tracing::info!(dir = %studio_path.display(), "serving Tensa Studio static UI");
        let index = studio_path.join("index.html");
        router =
            router.fallback_service(ServeDir::new(studio_path).fallback(ServeFile::new(index)));
    }

    let model_summary = models
        .list_models()
        .into_iter()
        .map(|m| m.descriptor.id)
        .collect::<Vec<_>>()
        .join(",");

    let result = tensa_server::serve(router, bind, uds, advertised_caps, model_summary).await;
    watchdog.stop().await;
    let _ = models.unload_all_idle().await;
    result.context("tensa server exited with error")
}

async fn cmd_ps(url: &str) -> Result<()> {
    let client = TensaClient::new(url)?;
    let status = client.status().await?;
    let models = client.models().await?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "GPU: {} ({})  Allocated: {:.2} GiB / Budget: {:.1} GiB  Loaded: {}/{}",
        status.device_name,
        status.backend,
        status.device_allocated_bytes as f64 / GIB as f64,
        status.memory_budget_bytes as f64 / GIB as f64,
        status.loaded_models,
        status.registered_models
    )?;
    writeln!(
        out,
        "\n{:<28} {:<10} {:>10} {:>7} {:>6} {:>10}",
        "MODEL", "STATE", "MEMORY", "LEASES", "PIN", "IDLE"
    )?;
    for m in models {
        let mem = format!("{:.2} GiB", m.allocated_bytes as f64 / GIB as f64);
        let idle = m
            .idle_seconds
            .map_or_else(|| "-".to_owned(), |s| format!("{s}s"));
        writeln!(
            out,
            "{:<28} {:<10} {:>10} {:>7} {:>6} {:>10}",
            m.descriptor.id,
            format!("{:?}", m.state),
            mem,
            m.active_leases,
            if m.pinned { "yes" } else { "no" },
            idle
        )?;
    }
    Ok(())
}

async fn cmd_models(url: &str) -> Result<()> {
    let client = TensaClient::new(url)?;
    let models = client.models().await?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "{:<28} {:<16} {:<18} {:<10}",
        "MODEL", "FAMILY", "CAPABILITIES", "STATE"
    )?;
    for m in models {
        let caps = m
            .descriptor
            .capabilities
            .iter()
            .map(|c| c.as_str())
            .collect::<Vec<_>>()
            .join(",");
        writeln!(
            out,
            "{:<28} {:<16} {:<18} {:?}",
            m.descriptor.id, m.descriptor.family, caps, m.state
        )?;
    }
    Ok(())
}

async fn cmd_load(url: &str, model_id: &str, pin: bool, keep_alive_s: Option<u64>) -> Result<()> {
    let client = TensaClient::new(url)?;
    let snap = client.load_model(model_id, pin, keep_alive_s).await?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "Loaded `{}` ({:?}, {:.2} GiB, pinned={})",
        snap.descriptor.id,
        snap.state,
        snap.allocated_bytes as f64 / GIB as f64,
        snap.pinned
    )?;
    Ok(())
}

async fn cmd_unload(url: &str, model_id: Option<&str>, all: bool) -> Result<()> {
    let client = TensaClient::new(url)?;
    let val = client.unload_model(model_id, all).await?;
    let mut out = io::stdout().lock();
    writeln!(out, "{}", serde_json::to_string_pretty(&val)?)?;
    Ok(())
}

async fn cmd_jobs(url: &str, cancel: Option<&str>) -> Result<()> {
    let client = TensaClient::new(url)?;
    let mut out = io::stdout().lock();
    if let Some(id) = cancel {
        let rec = client.cancel_job(id).await?;
        writeln!(out, "Cancelled job {} ({:?})", rec.id, rec.state)?;
        return Ok(());
    }
    let jobs = client.jobs().await?;
    writeln!(
        out,
        "{:<38} {:<10} {:<16} {:>7} STAGE",
        "JOB ID", "CAP", "STATE", "PROG"
    )?;
    for j in jobs {
        writeln!(
            out,
            "{:<38} {:<10} {:<16} {:>6.0}% {}",
            j.id,
            j.capability.as_str(),
            format!("{:?}", j.state),
            j.progress * 100.0,
            j.stage
        )?;
    }
    Ok(())
}

fn default_data_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
    PathBuf::from(home)
        .join("Library")
        .join("Application Support")
        .join("tensa")
}
