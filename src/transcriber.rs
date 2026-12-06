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
    pub performance: Performance,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Performance {
    pub model_load_seconds: f64,
    pub transcription_seconds: f64,
    pub python_total_seconds: f64,
    pub audio_duration_seconds: f64,
    pub real_time_factor: Option<f64>,
    pub backend: String,
    pub device: String,
    pub dtype: String,
    pub torch_version: String,
    pub qwen_asr_version: String,
    pub python_version: String,
    pub machine: String,
    pub torch_num_threads: usize,
    pub mps_available: bool,
    pub max_new_tokens: u32,
    pub max_inference_batch_size: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_preparation_seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_pipeline_seconds: Option<f64>,
}

pub trait Transcriber {
    fn transcribe(&self, audio_path: &Path) -> Result<Transcription>;
}
