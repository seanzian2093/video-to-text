use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::Deserialize;
use tempfile::Builder;

const DEFAULT_MODEL_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/Qwen3-ASR-1.7B");
// const DEFAULT_MODEL_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/Qwen3-ASR-0.6B");
const DEFAULT_OUTPUT_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/texts");
const WAVES_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/waves");

mod transcriber;

use transcriber::{Transcriber, qwen::QwenTranscriber};

#[derive(Debug, Parser)]
#[command(about = "Extract audio and transcribe it with Qwen3-ASR")]
struct Args {
    /// Local audio/video file or supported YouTube URL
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

    /// YouTube downloader script
    #[arg(long, default_value = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/downloader.py"))]
    downloader: PathBuf,
}

#[derive(Debug, Deserialize)]
struct DownloadResult {
    video_id: String,
    url: String,
    path: String,
}

fn parse_download_result(stdout: &[u8]) -> Result<DownloadResult> {
    let stdout_text = String::from_utf8_lossy(stdout);
    let result_json = stdout_text
        .find("VIDEO_TO_TEXT_RESULT:")
        .map(|marker| &stdout_text[marker + "VIDEO_TO_TEXT_RESULT:".len()..])
        .context(format!(
            "YouTube downloader did not return a result (stdout: {})",
            stdout_text.trim()
        ))?;
    let mut deserializer = serde_json::Deserializer::from_str(result_json);
    DownloadResult::deserialize(&mut deserializer)
        .context("YouTube downloader returned invalid result JSON")
}

fn normalize_youtube_url(original_url: &str) -> Result<(String, String)> {
    let without_fragment = original_url.split('#').next().unwrap_or(original_url);
    let (scheme, remainder) = without_fragment
        .split_once("://")
        .context("YouTube URL must use http or https")?;
    if !matches!(scheme, "http" | "https") {
        bail!("YouTube URL must use http or https");
    }

    let authority_and_path = remainder;
    let authority = authority_and_path
        .split('/')
        .next()
        .unwrap_or_default()
        .split('@')
        .next_back()
        .unwrap_or_default()
        .to_lowercase();
    let host = authority.split(':').next().unwrap_or_default();
    let host_and_path = authority_and_path
        .strip_prefix(&authority)
        .unwrap_or(authority_and_path);
    let path_and_query = host_and_path.trim_start_matches('/');
    let (path, query) = path_and_query
        .split_once('?')
        .map_or((path_and_query, ""), |(path, query)| (path, query));

    let video_id = if matches!(host, "youtu.be" | "www.youtu.be") {
        path.split('/').next().map(str::to_owned)
    } else if matches!(
        host,
        "youtube.com" | "www.youtube.com" | "m.youtube.com" | "music.youtube.com"
    ) {
        let segments: Vec<&str> = path
            .split('/')
            .filter(|segment| !segment.is_empty())
            .collect();
        if segments.first() == Some(&"watch") {
            query
                .split('&')
                .filter_map(|part| part.split_once('='))
                .find(|(key, _)| *key == "v")
                .map(|(_, value)| value.to_owned())
        } else if segments.len() >= 2 && matches!(segments[0], "shorts" | "embed" | "live") {
            Some(segments[1].to_owned())
        } else {
            None
        }
    } else {
        None
    }
    .context("Input is not a supported YouTube URL")?;

    if video_id.len() != 11
        || !video_id
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '_' | '-'))
    {
        bail!("YouTube URL must contain a valid 11-character video ID");
    }

    Ok((format!("https://youtu.be/{video_id}"), video_id))
}

fn youtube_download_command(
    python: &Path,
    downloader: &Path,
    url: &str,
    output_dir: &Path,
) -> Command {
    let mut command = Command::new(python);
    command
        .arg(downloader)
        .arg(url)
        .arg("--output-dir")
        .arg(output_dir)
        .arg("--json");
    command
}

fn resolve_input(args: &Args) -> Result<(PathBuf, Option<String>)> {
    let input_text = args.input.to_string_lossy();
    if input_text.starts_with("http://") || input_text.starts_with("https://") {
        let (effective_url, video_id) = normalize_youtube_url(&input_text)?;
        let audio_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/audios"));
        fs::create_dir_all(audio_dir)
            .with_context(|| format!("failed to create YouTube audio directory {audio_dir:?}"))?;

        eprintln!("Downloading YouTube audio: {effective_url}");
        let output =
            youtube_download_command(&args.python, &args.downloader, &input_text, audio_dir)
                .output()
                .with_context(|| format!("failed to start Python downloader {:?}", args.python))?;

        if !output.status.success() {
            bail!(
                "YouTube downloader exited with {}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }

        if !output.stderr.is_empty() {
            eprint!("{}", String::from_utf8_lossy(&output.stderr));
        }

        let result = parse_download_result(&output.stdout)?;
        if result.video_id != video_id {
            bail!(
                "YouTube downloader returned video ID {}, expected {video_id}",
                result.video_id
            );
        }

        let downloaded = PathBuf::from(result.path);
        if !downloaded.is_file() {
            bail!("YouTube downloader did not create downloaded audio: {downloaded:?}");
        }
        let downloaded = downloaded
            .canonicalize()
            .with_context(|| format!("failed to resolve downloaded audio {downloaded:?}"))?;
        eprintln!("Downloaded audio saved to {}", downloaded.display());
        return Ok((downloaded, Some(result.url)));
    }

    let input = args
        .input
        .canonicalize()
        .with_context(|| format!("input file does not exist: {:?}", args.input))?;
    if !input.is_file() {
        bail!("input is not a file: {input:?}");
    }
    Ok((input, None))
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
    let (input, source_url) = resolve_input(&args)?;
    let stem = input
        .file_stem()
        .and_then(|value| value.to_str())
        .context("input filename must be valid UTF-8")?;

    if let Some(url) = &source_url {
        eprintln!("Extracting downloaded audio for {url}: {}", input.display());
    } else {
        eprintln!("Extracting audio from {}", input.display());
    }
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

    use super::{
        normalize_youtube_url, parse_download_result, write_atomic, youtube_download_command,
    };

    #[test]
    fn atomically_replaces_transcript_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("transcript.txt");

        write_atomic(&path, "first".as_bytes()).unwrap();
        write_atomic(&path, "second".as_bytes()).unwrap();

        assert_eq!(fs::read_to_string(path).unwrap(), "second");
    }

    #[test]
    fn parses_downloader_json_when_stdout_has_diagnostics() {
        let stdout = br#"[download]   0.0% of VIDEO_TO_TEXT_RESULT:{"video_id": "jHHpEEm4w1M", "url": "https://youtu.be/jHHpEEm4w1M", "path": "/project/audios/jHHpEEm4w1M.webm"}"#;
        let result = parse_download_result(stdout).unwrap();
        assert_eq!(result.video_id, "jHHpEEm4w1M");
        assert_eq!(result.path, "/project/audios/jHHpEEm4w1M.webm");
    }

    #[test]
    fn normalizes_supported_youtube_urls() {
        let (url, id) = normalize_youtube_url("https://youtu.be/jHHpEEm4w1M?si=abc").unwrap();
        assert_eq!(url, "https://youtu.be/jHHpEEm4w1M");
        assert_eq!(id, "jHHpEEm4w1M");

        let (url, id) =
            normalize_youtube_url("https://www.youtube.com/watch?v=jHHpEEm4w1M&t=20").unwrap();
        assert_eq!(url, "https://youtu.be/jHHpEEm4w1M");
        assert_eq!(id, "jHHpEEm4w1M");
    }

    #[test]
    fn rejects_unsupported_or_invalid_youtube_urls() {
        assert!(normalize_youtube_url("https://example.com/jHHpEEm4w1M").is_err());
        assert!(normalize_youtube_url("https://youtu.be/not-an-id").is_err());
    }

    #[test]
    fn downloader_command_passes_url_output_directory_and_json_flag() {
        let python = std::path::Path::new("/venv/python");
        let downloader = std::path::Path::new("/project/scripts/downloader.py");
        let output_dir = std::path::Path::new("/project/audios");
        let command = youtube_download_command(
            python,
            downloader,
            "https://youtu.be/jHHpEEm4w1M",
            output_dir,
        );

        let args: Vec<_> = command
            .get_args()
            .map(|argument| argument.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args,
            vec![
                "/project/scripts/downloader.py",
                "https://youtu.be/jHHpEEm4w1M",
                "--output-dir",
                "/project/audios",
                "--json",
            ]
        );
    }
}
