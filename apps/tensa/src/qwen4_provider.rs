//! Qwen4 on-demand `ModelLoader` / `LoadedModel` plugin for `tensa-runtime`.

use std::{any::Any, path::PathBuf, sync::Arc};

use qwen4_rs_backend::Qwen4Backend;
use qwen4_rs_engine::{ModelLoadOptions, Qwen4Model};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, Result as RuntimeResult,
    RuntimeError,
};

/// Resident Qwen4 engine managed by `tensa-runtime::ModelManager`.
#[derive(Debug)]
pub struct LoadedQwen4<B: Qwen4Backend> {
    model: Qwen4Model<B>,
    footprint_bytes: u64,
    capabilities: Vec<ModelCapability>,
}

impl<B: Qwen4Backend> LoadedModel for LoadedQwen4<B> {
    fn memory_bytes(&self) -> u64 {
        self.model.wired_bytes().max(self.footprint_bytes)
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Loader factory that mounts Qwen4 checkpoints onto a shared GPU backend context.
#[derive(Debug)]
pub struct Qwen4Loader<B: Qwen4Backend> {
    backend: Arc<B>,
    load_options: ModelLoadOptions,
}

impl<B: Qwen4Backend> Qwen4Loader<B> {
    /// Creates a new loader sharing `backend`.
    #[must_use]
    pub fn new(backend: Arc<B>, load_options: ModelLoadOptions) -> Self {
        Self {
            backend,
            load_options,
        }
    }
}

impl<B: Qwen4Backend> ModelLoader for Qwen4Loader<B> {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model_dir: PathBuf =
            desc.source_path
                .clone()
                .ok_or_else(|| RuntimeError::LoadFailed {
                    id: desc.id.clone(),
                    reason: "checkpoint source_path is not configured".to_owned(),
                })?;
        let before = self.backend.current_allocated_bytes() as u64;
        let model =
            Qwen4Model::from_dir_on(Arc::clone(&self.backend), &model_dir, &self.load_options)
                .map_err(|err| RuntimeError::LoadFailed {
                    id: desc.id.clone(),
                    reason: err.to_string(),
                })?;
        let after = self.backend.current_allocated_bytes() as u64;
        let wired = model.wired_bytes();
        let footprint_bytes = wired
            .max(after.saturating_sub(before))
            .max(desc.estimated_bytes);
        Ok(Box::new(LoadedQwen4 {
            model,
            footprint_bytes,
            capabilities: desc.capabilities.clone(),
        }))
    }
}
