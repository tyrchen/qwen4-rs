//! Fish Audio Realtime1-Mini Thinker (`35B-A3B` speech-in reasoning + tool-calling) engine on
//! `tensa` Metal/CUDA (`clade:RFC-134`).
#![forbid(unsafe_code)]

pub mod config;
pub mod error;
pub mod model;
pub mod parser;

pub use config::{FishThinkerConfig, FishThinkerTextConfig, ThinkerRopeParams};
pub use error::{FishThinkerError, Result};
pub use model::{DEFAULT_PREFILL_CHUNK, FishThinkerModel, GenerateOptions, ThinkerCache};
pub use parser::{ParsedToolCall, ThinkerStreamEvent, ThinkerStreamParser};
