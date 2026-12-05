use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::{Deserialize, Serialize};

const TRANSCRIBER_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/transcriber.py");
const DEFAULT_MODEL_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/Qwen3-ASR-1.7B");

#[derive(Debug, Parser)]
#[command(about = "Transcribe a normalized WAV file with Qwen3-ASR")]
struct Args {
    /// WAV filename stem inside the waves/ directory (omit .wav)
    #[arg(long)]
    audio: String,

    /// Local model directory or Hugging Face model ID
    #[arg(long, default_value = DEFAULT_MODEL_PATH)]
    model: String,

    /// Speech language, or "auto" for detection
    #[arg(long, default_value = "Chinese")]
    language: String,

    /// Python interpreter with torch and qwen-asr installed
    #[arg(long, default_value = "python")]
    python: PathBuf,
}

#[derive(Debug, Deserialize, Serialize)]
struct Transcription {
    schema_version: u32,
    audio: String,
    model: String,
    language: String,
    text: String,
}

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

fn parse_transcription(stdout: &str) -> Result<Transcription> {
    let transcription: Transcription =
        serde_json::from_str(stdout).context("Python transcriber returned invalid JSON")?;
    if transcription.schema_version != 1 {
        bail!(
            "unsupported transcript schema version: {}",
            transcription.schema_version
        );
    }

    Ok(transcription)
}

fn run_transcriber(args: &Args) -> Result<Transcription> {
    let mut child = Command::new(&args.python)
        .arg(TRANSCRIBER_PATH)
        .arg("--audio")
        .arg(&args.audio)
        .arg("--model")
        .arg(&args.model)
        .arg("--language")
        .arg(&args.language)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to start Python interpreter {:?}", args.python))?;

    let mut stdout = String::new();
    let mut child_stdout = child
        .stdout
        .take()
        .context("failed to capture transcriber stdout")?;
    let child_stderr = child
        .stderr
        .take()
        .context("failed to capture transcriber stderr")?;
    let stderr_thread = forward_stderr(child_stderr);

    let stdout_result = child_stdout.read_to_string(&mut stdout);
    let status_result = child.wait();
    let stderr_result = stderr_thread
        .join()
        .map_err(|_| anyhow::anyhow!("Python stderr reader thread panicked"))?;

    stdout_result.context("failed to read transcriber stdout")?;
    let status = status_result.context("failed to wait for Python transcriber")?;
    let stderr = stderr_result.context("failed to read transcriber stderr")?;

    if !status.success() {
        bail!(
            "Python transcriber exited with {status}: {}",
            String::from_utf8_lossy(&stderr).trim()
        );
    }

    parse_transcription(&stdout)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let transcription = run_transcriber(&args)?;
    println!("{}", serde_json::to_string_pretty(&transcription)?);
    Ok(())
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
