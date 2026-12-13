//! Unified HTTP/SSE/UDS platform server for `tensa` (`clade:RFC-109`).
//!
//! Exposes the three-tier API architecture:
//! 1. Ecosystem-compatible endpoints (`/v1/models`, plus pluggable capability routes such as
//!    `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/audio/speech`,
//!    `/v1/audio/transcriptions`).
//! 2. Unified multimodal async jobs & media artifacts (`/v1/jobs/*`, `/v1/artifacts/*`,
//!    `/v1/history`).
//! 3. Live runtime & GPU memory control plane (`/v1/runtime/status`, `/v1/runtime/events`,
//!    `/v1/runtime/models`, `/v1/runtime/models/{load,unload}`).
#![forbid(unsafe_code)]

pub mod registry;
pub mod routes;

use std::{net::SocketAddr, path::PathBuf, time::Duration};

use axum::{
    Router,
    extract::DefaultBodyLimit,
    routing::{get, post},
};
use tensa_runtime::{ArtifactStore, JobManager, ModelManager};
use tokio::net::{TcpListener, UnixListener};
use tower_http::trace::TraceLayer;

pub use registry::{EndpointRecord, EndpointRegistryGuard};

/// Default HTTP body limit (64 MiB to accommodate audio/image uploads while bounding DoS).
const DEFAULT_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Shared state injected into all `tensa-server` control-plane, job, and artifact handlers.
#[derive(Debug, Clone)]
pub struct TensaServerState {
    /// On-demand model lifecycle manager.
    pub models: ModelManager,
    /// Unified async job state machine and SSE progress channels.
    pub jobs: JobManager,
    /// Unified SQLite + disk artifact & history store.
    pub artifacts: ArtifactStore,
    /// Package version reported in `/health`.
    pub version: &'static str,
}

impl TensaServerState {
    /// Creates a new server state bundle.
    #[must_use]
    pub const fn new(
        models: ModelManager,
        jobs: JobManager,
        artifacts: ArtifactStore,
        version: &'static str,
    ) -> Self {
        Self {
            models,
            jobs,
            artifacts,
            version,
        }
    }
}

/// Builds the platform router exposing `/health`, `/v1/models`, `/v1/runtime/*`, `/v1/jobs/*`,
/// `/v1/artifacts/*`, and `/v1/history`.
///
/// Additional capability routers (e.g. Qwen4 OpenAI/Anthropic chat routes) and the embedded
/// Studio SPA fallback can be merged onto this router.
pub fn build_platform_router(state: TensaServerState) -> Router {
    let v1 = Router::new()
        .route("/models", get(routes::list_models))
        .route("/models/{id}", get(routes::get_model))
        .route("/runtime/status", get(routes::runtime_status))
        .route("/runtime/events", get(routes::runtime_events))
        .route("/runtime/models", get(routes::runtime_models))
        .route("/runtime/models/load", post(routes::runtime_load_model))
        .route("/runtime/models/unload", post(routes::runtime_unload_model))
        .route("/jobs", get(routes::list_jobs))
        .route("/jobs/{id}", get(routes::get_job))
        .route("/jobs/{id}/events", get(routes::job_events))
        .route("/jobs/{id}/cancel", post(routes::cancel_job))
        .route(
            "/artifacts/{id}",
            get(routes::get_artifact).delete(routes::delete_artifact),
        )
        .route("/history", get(routes::list_history));

    Router::new()
        .route("/health", get(routes::health))
        .nest("/v1", v1)
        .layer(DefaultBodyLimit::max(DEFAULT_MAX_BODY_BYTES))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

/// Serves `router` over TCP (and optionally a Unix Domain Socket for zero-port local CLI access),
/// atomically registering the bound endpoint in `local-ai/endpoints` until graceful shutdown.
///
/// # Errors
///
/// Returns an I/O error if binding TCP or Unix listeners fails.
pub async fn serve(
    router: Router,
    addr: SocketAddr,
    uds_path: Option<PathBuf>,
    capabilities: Vec<String>,
    model_summary: String,
) -> std::io::Result<()> {
    let tcp_listener = TcpListener::bind(addr).await?;
    let local_addr = tcp_listener.local_addr()?;
    tracing::info!(addr = %local_addr, "tensa HTTP server listening");

    let _registry = EndpointRegistryGuard::register(
        "tensa",
        local_addr,
        &model_summary,
        "native",
        capabilities,
    )
    .await;

    let uds_task = if let Some(path) = uds_path {
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let _ = tokio::fs::remove_file(&path).await;
        let uds_listener = UnixListener::bind(&path)?;
        tracing::info!(socket = %path.display(), "tensa UDS listener ready");
        let uds_router = router.clone();
        let path_cleanup = path.clone();
        Some((
            tokio::spawn(async move {
                let _ = axum::serve(uds_listener, uds_router).await;
            }),
            path_cleanup,
        ))
    } else {
        None
    };

    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
        tracing::info!("received shutdown signal, draining tensa server");
    };

    let res = axum::serve(tcp_listener, router)
        .with_graceful_shutdown(shutdown)
        .await;

    if let Some((handle, path)) = uds_task {
        handle.abort();
        let _ = tokio::time::timeout(Duration::from_secs(1), handle).await;
        let _ = tokio::fs::remove_file(&path).await;
    }

    res
}
