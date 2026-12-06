use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::Parser;
use tempfile::Builder;

// const DEFAULT_MODEL_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/Qwen3-ASR-1.7B");
const DEFAULT_MODEL_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/Qwen3-ASR-0.6B");
const DEFAULT_OUTPUT_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/texts");
const WAVES_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/waves");

mod transcriber;

use transcriber::{Transcriber, qwen::QwenTranscriber};

#[derive(Debug, Parser)]
#[command(about = "Extract audio and transcribe it with Qwen3-ASR")]
struct Args {
    /// Path to a local audio or video file
    #[arg(long)]
    input: PathBuf,

    /// Directory for the JSON and text transcript files
    #[arg(long, default_value = DEFAULT_OUTPUT_DIR)]
    output_dir: PathBuf,

    /// Local model directory or Hugging Face model ID
    #[arg(long, default_value = DEFAULT_MODEL_PATH)]
    model: String,

    /// Speech language, or "auto" for detection
    #[arg(long, default_value = "Chinese")]
    language: String,

    /// Python interpreter with torch and qwen-asr installed
    #[arg(long, default_value = "python")]
    python: PathBuf,

    /// FFmpeg executable
    #[arg(long, default_value = "ffmpeg")]
    ffmpeg: PathBuf,
}

fn normalize_audio(ffmpeg: &Path, input: &Path) -> Result<PathBuf> {
    let waves_dir = Path::new(WAVES_DIR);
    fs::create_dir_all(waves_dir)
        .with_context(|| format!("failed to create WAV output directory {waves_dir:?}"))?;
    let waves_dir = waves_dir
        .canonicalize()
        .with_context(|| format!("failed to resolve WAV output directory {waves_dir:?}"))?;

    let stem = input
        .file_stem()
        .and_then(|value| value.to_str())
        .context("input filename must be valid UTF-8")?;
    let mut output_stem = stem.to_owned();
    let mut output_path = waves_dir.join(format!("{output_stem}.wav"));
    while output_path == input {
        output_stem.push_str(".normalized");
        output_path = waves_dir.join(format!("{output_stem}.wav"));
    }

    let normalized_audio = Builder::new()
        .prefix("video-to-text-")
        .suffix(".wav")
        .tempfile_in(&waves_dir)
        .context("failed to create a temporary WAV file")?;

    let output = Command::new(ffmpeg)
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(input)
        .args([
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
        ])
        .arg(normalized_audio.path())
        .output()
        .with_context(|| format!("failed to start FFmpeg executable {ffmpeg:?}"))?;

    if !output.status.success() {
        bail!(
            "FFmpeg exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }

    let size = fs::metadata(normalized_audio.path())
        .context("FFmpeg did not create the normalized WAV file")?
        .len();
    if size == 0 {
        bail!("FFmpeg produced an empty WAV file");
    }

    normalized_audio
        .persist(&output_path)
        .with_context(|| format!("failed to save normalized audio to {output_path:?}"))?;

    Ok(output_path)
}

fn write_atomic(path: &Path, contents: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .context("output path does not have a parent directory")?;
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create output directory {parent:?}"))?;

    let mut temporary_file = Builder::new()
        .prefix(".video-to-text-")
        .suffix(".tmp")
        .tempfile_in(parent)
        .with_context(|| format!("failed to create temporary output in {parent:?}"))?;
    temporary_file
        .write_all(contents)
        .with_context(|| format!("failed to write temporary output for {path:?}"))?;
    temporary_file
        .as_file()
        .sync_all()
        .with_context(|| format!("failed to flush temporary output for {path:?}"))?;
    temporary_file
        .persist(path)
        .with_context(|| format!("failed to atomically replace output file {path:?}"))?;

    Ok(())
}

fn run(args: Args) -> Result<()> {
    let input = args
        .input
        .canonicalize()
        .with_context(|| format!("input file does not exist: {:?}", args.input))?;
    if !input.is_file() {
        bail!("input is not a file: {input:?}");
    }
    let stem = input
        .file_stem()
        .and_then(|value| value.to_str())
        .context("input filename must be valid UTF-8")?;

    eprintln!("Extracting audio from {}", input.display());
    let pipeline_started_at = Instant::now();
    let audio_preparation_started_at = Instant::now();
    let normalized_audio = normalize_audio(&args.ffmpeg, &input)?;
    let audio_preparation_seconds = audio_preparation_started_at.elapsed().as_secs_f64();
    eprintln!("Normalized audio saved to {}", normalized_audio.display());
    let transcriber = QwenTranscriber::new(args.python, args.model, args.language);
    let mut transcription = transcriber.transcribe(&normalized_audio)?;
    transcription.performance.audio_preparation_seconds = Some(audio_preparation_seconds);
    transcription.performance.total_pipeline_seconds =
        Some(pipeline_started_at.elapsed().as_secs_f64());
    transcription.audio = input.display().to_string();

    let json_output = serde_json::to_string_pretty(&transcription)?;
    let json_path = args.output_dir.join(format!("{stem}.json"));
    let text_path = args.output_dir.join(format!("{stem}.txt"));
    write_atomic(&json_path, format!("{json_output}\n").as_bytes())?;
    write_atomic(&text_path, format!("{}\n", transcription.text).as_bytes())?;

    eprintln!(
        "Saved transcript files: {} and {}",
        json_path.display(),
        text_path.display()
    );
    println!("{json_output}");
    Ok(())
}

fn main() -> Result<()> {
    run(Args::parse())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::write_atomic;

    #[test]
    fn atomically_replaces_transcript_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("transcript.txt");

        write_atomic(&path, "first".as_bytes()).unwrap();
        write_atomic(&path, "second".as_bytes()).unwrap();

        assert_eq!(fs::read_to_string(path).unwrap(), "second");
    }
}
