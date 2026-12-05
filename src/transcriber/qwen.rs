use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result, bail};

use super::{Transcriber, Transcription};

const TRANSCRIBER_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/transcriber.py");

pub struct QwenTranscriber {
    python: PathBuf,
    model: String,
    language: String,
}

impl QwenTranscriber {
    pub fn new(python: PathBuf, model: String, language: String) -> Self {
        Self {
            python,
            model,
            language,
        }
    }
}

// Backend-agnostic process helper; future process-backed adapters can share it.
fn forward_stderr<R: Read + Send + 'static>(mut source: R) -> JoinHandle<io::Result<Vec<u8>>> {
    thread::spawn(move || {
        let mut captured = Vec::new();
        let mut buffer = [0; 4096];

        loop {
            let count = source.read(&mut buffer)?;
            if count == 0 {
                break;
            }

            io::stderr().write_all(&buffer[..count])?;
            io::stderr().flush()?;
            captured.extend_from_slice(&buffer[..count]);
        }

        Ok(captured)
    })
}

// Parses the common transcript JSON contract for adapters that emit this schema.
fn parse_transcription(stdout: &str) -> Result<Transcription> {
    let transcription: Transcription =
        serde_json::from_str(stdout).context("Qwen transcriber returned invalid JSON")?;
    if transcription.schema_version != 1 {
        bail!(
            "unsupported transcript schema version: {}",
            transcription.schema_version
        );
    }

    Ok(transcription)
}

impl Transcriber for QwenTranscriber {
    fn transcribe(&self, audio_path: &Path) -> Result<Transcription> {
        let mut child = Command::new(&self.python)
            .arg(TRANSCRIBER_PATH)
            .arg("--audio-path")
            .arg(audio_path)
            .arg("--no-save")
            .arg("--model")
            .arg(&self.model)
            .arg("--language")
            .arg(&self.language)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("failed to start Python interpreter {:?}", self.python))?;

        let mut stdout = String::new();
        let mut child_stdout = child
            .stdout
            .take()
            .context("failed to capture Qwen transcriber stdout")?;
        let child_stderr = child
            .stderr
            .take()
            .context("failed to capture Qwen transcriber stderr")?;
        let stderr_thread = forward_stderr(child_stderr);

        let stdout_result = child_stdout.read_to_string(&mut stdout);
        let status_result = child.wait();
        let stderr_result = stderr_thread
            .join()
            .map_err(|_| anyhow::anyhow!("Qwen stderr reader thread panicked"))?;

        stdout_result.context("failed to read Qwen transcriber stdout")?;
        let status = status_result.context("failed to wait for Qwen transcriber")?;
        let stderr = stderr_result.context("failed to read Qwen transcriber stderr")?;

        if !status.success() {
            bail!(
                "Qwen transcriber exited with {status}: {}",
                String::from_utf8_lossy(&stderr).trim()
            );
        }

        parse_transcription(&stdout)
    }
}

#[cfg(test)]
mod tests {
    use super::parse_transcription;

    #[test]
    fn parses_transcriber_json() {
        let json = r#"{
            "schema_version": 1,
            "audio": "/project/waves/sample.wav",
            "model": "/project/models/Qwen3-ASR-1.7B",
            "language": "Chinese",
            "text": "测试文本"
        }"#;

        let result = parse_transcription(json).unwrap();
        assert_eq!(result.schema_version, 1);
        assert_eq!(result.text, "测试文本");
    }

    #[test]
    fn rejects_unsupported_schema_version() {
        let json = r#"{
            "schema_version": 2,
            "audio": "/project/waves/sample.wav",
            "model": "/project/models/Qwen3-ASR-1.7B",
            "language": "Chinese",
            "text": "测试文本"
        }"#;

        assert!(parse_transcription(json).is_err());
    }
}
