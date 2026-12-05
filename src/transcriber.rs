use std::path::Path;

use anyhow::Result;
use serde::{Deserialize, Serialize};

pub mod qwen;

#[derive(Debug, Deserialize, Serialize)]
pub struct Transcription {
    pub schema_version: u32,
    pub audio: String,
    pub model: String,
    pub language: String,
    pub text: String,
}

pub trait Transcriber {
    fn transcribe(&self, audio_path: &Path) -> Result<Transcription>;
}
