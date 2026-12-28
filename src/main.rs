use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use reqwest::Url;
use serde::{Deserialize, Serialize};
use tempfile::Builder;

const DEFAULT_MODEL_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/Qwen3-ASR-1.7B");
// const DEFAULT_MODEL_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/Qwen3-ASR-0.6B");
const DEFAULT_OUTPUT_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/texts");
const DEFAULT_SYNTHESIS_PROMPT: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/prompts/synthesis_prompt.md");
const DEFAULT_SYNTHESIS_DOMAINS: [&str; 2] = ["Actuarial Science", "Data Science"];
const DEFAULT_SOURCE_FIELD: &str = "Psychology";
const OPENAI_RESPONSES_ENDPOINT: &str = "https://api.openai.com/v1/responses";
const GEMINI_API_BASE_URL: &str = "https://generativelanguage.googleapis.com";
const DEFAULT_LMSTUDIO_URL: &str = "http://127.0.0.1:1234";
const DEFAULT_LMSTUDIO_MAX_OUTPUT_TOKENS: u32 = 131_072;
const DEFAULT_LMSTUDIO_CONTEXT_LENGTH: u32 = 131_072;
const WAVES_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/waves");

mod synthesis;
mod transcriber;

use synthesis::{
    InputOptions as SynthesisInputOptions, Inputs as SynthesisInputs,
    Provider as SynthesisProvider, build_prompt, load_inputs, resolve_model, save_article,
    validate_generated_content, validate_provider_credentials, write_atomic,
};
use transcriber::{Transcriber, qwen::QwenTranscriber};

#[derive(Debug, Parser)]
#[command(
    about = "Transcribe media locally or synthesize transcripts with Ollama, LM Studio, OpenAI, or Gemini"
)]
struct Args {
    #[command(subcommand)]
    command: Option<Commands>,

    #[command(flatten)]
    transcription: TranscriptionArgs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
enum LmStudioReasoning {
    Off,
    Low,
    Medium,
    High,
    On,
}

#[derive(Debug, clap::Args)]
struct TranscriptionArgs {
    /// Local audio/video file or supported YouTube URL
    #[arg(long)]
    input: Option<PathBuf>,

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

#[derive(Debug, Subcommand)]
enum Commands {
    /// Download or load media, transcribe it, then synthesize an article
    Pipeline(PipelineArgs),
    /// Synthesize a transcript with Ollama, LM Studio, OpenAI, or Gemini
    Synthesize(SynthesizeArgs),
}

#[derive(Debug, clap::Args)]
struct PipelineArgs {
    /// Local audio/video file or supported YouTube URL
    #[arg(long)]
    input: PathBuf,

    /// Directory for the JSON and text transcript files
    #[arg(long, default_value = DEFAULT_OUTPUT_DIR)]
    output_dir: PathBuf,

    /// Local Qwen3-ASR model directory or Hugging Face model ID
    #[arg(long, default_value = DEFAULT_MODEL_PATH)]
    asr_model: String,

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

    /// One or more quantitative domains used to build analogies
    #[arg(
        long,
        num_args = 1..,
        value_delimiter = ',',
        default_values_t = DEFAULT_SYNTHESIS_DOMAINS
            .iter()
            .map(|domain| domain.to_string())
    )]
    domains: Vec<String>,

    /// Provider for synthesis; transcription always uses local Qwen3-ASR
    #[arg(long, value_enum, default_value = "gemini")]
    provider: SynthesisProvider,

    /// Source discipline used by the synthesis prompt
    #[arg(long, default_value = DEFAULT_SOURCE_FIELD)]
    source_field: Option<String>,

    /// Synthesis model (defaults to the provider's default; required for OpenAI and LM Studio)
    #[arg(long)]
    synthesis_model: Option<String>,

    /// Synthesis instructions in Markdown
    #[arg(long, default_value = DEFAULT_SYNTHESIS_PROMPT)]
    prompt: PathBuf,

    /// Markdown output path; defaults to articles/<audio-id>/<audio-id>-<model>.md
    #[arg(long)]
    output: Option<PathBuf>,

    /// Ollama server base URL (used only with --provider ollama)
    #[arg(long, default_value = "http://127.0.0.1:11434")]
    ollama_url: String,

    /// LM Studio REST API server base URL (used only with --provider lmstudio)
    #[arg(long, default_value = DEFAULT_LMSTUDIO_URL)]
    lmstudio_url: String,

    /// LM Studio reasoning setting (defaults to the model's automatic setting)
    #[arg(long, value_enum)]
    lmstudio_reasoning: Option<LmStudioReasoning>,

    /// Maximum tokens LM Studio may generate for the article
    #[arg(long, default_value_t = DEFAULT_LMSTUDIO_MAX_OUTPUT_TOKENS, value_parser = clap::value_parser!(u32).range(1..))]
    lmstudio_max_output_tokens: u32,

    /// LM Studio context length in tokens
    #[arg(long, default_value_t = DEFAULT_LMSTUDIO_CONTEXT_LENGTH, value_parser = clap::value_parser!(u32).range(1..))]
    lmstudio_context_length: u32,
}

#[derive(Debug, clap::Args)]
struct SynthesizeArgs {
    /// Plain-text transcript file
    #[arg(long)]
    transcript: PathBuf,

    /// One or more quantitative domains used to build analogies
    #[arg(
        long,
        num_args = 1..,
        value_delimiter = ',',
        default_values_t = DEFAULT_SYNTHESIS_DOMAINS
            .iter()
            .map(|domain| domain.to_string())
    )]
    domains: Vec<String>,

    /// Provider for synthesis
    #[arg(long, value_enum, default_value = "gemini")]
    provider: SynthesisProvider,

    /// Source discipline used by the synthesis prompt
    #[arg(long, default_value = DEFAULT_SOURCE_FIELD)]
    source_field: Option<String>,

    /// Synthesis model (defaults to the provider's default; required for OpenAI and LM Studio)
    #[arg(long)]
    model: Option<String>,

    /// Synthesis instructions in Markdown
    #[arg(long, default_value = DEFAULT_SYNTHESIS_PROMPT)]
    prompt: PathBuf,

    /// Markdown output path; defaults to articles/<audio-id>/<audio-id>-<model>.md
    #[arg(long)]
    output: Option<PathBuf>,

    /// Ollama server base URL (used only with --provider ollama)
    #[arg(long, default_value = "http://127.0.0.1:11434")]
    ollama_url: String,

    /// LM Studio REST API server base URL (used only with --provider lmstudio)
    #[arg(long, default_value = DEFAULT_LMSTUDIO_URL)]
    lmstudio_url: String,

    /// LM Studio reasoning setting (defaults to the model's automatic setting)
    #[arg(long, value_enum)]
    lmstudio_reasoning: Option<LmStudioReasoning>,

    /// Maximum tokens LM Studio may generate for the article
    #[arg(long, default_value_t = DEFAULT_LMSTUDIO_MAX_OUTPUT_TOKENS, value_parser = clap::value_parser!(u32).range(1..))]
    lmstudio_max_output_tokens: u32,

    /// LM Studio context length in tokens
    #[arg(long, default_value_t = DEFAULT_LMSTUDIO_CONTEXT_LENGTH, value_parser = clap::value_parser!(u32).range(1..))]
    lmstudio_context_length: u32,
}

#[derive(Debug, Serialize)]
struct OllamaChatRequest {
    model: String,
    messages: [ChatMessage; 2],
    stream: bool,
}

#[derive(Debug, Serialize)]
struct ChatMessage {
    role: &'static str,
    content: String,
}

#[derive(Debug, Deserialize)]
struct OllamaChatResponse {
    message: OllamaChatResponseMessage,
}

#[derive(Debug, Deserialize)]
struct OllamaChatResponseMessage {
    content: String,
}

#[derive(Debug, Serialize)]
struct LmStudioChatRequest {
    model: String,
    input: String,
    system_prompt: String,
    stream: bool,
    store: bool,
    max_output_tokens: u32,
    context_length: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<LmStudioReasoning>,
}

#[derive(Debug, Deserialize)]
struct LmStudioChatResponse {
    output: Vec<LmStudioOutput>,
    stats: Option<LmStudioChatStats>,
}

#[derive(Debug, Deserialize)]
struct LmStudioOutput {
    #[serde(rename = "type")]
    output_type: String,
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct LmStudioChatStats {
    total_output_tokens: Option<u64>,
    reasoning_output_tokens: Option<u64>,
}

#[derive(Debug, Serialize)]
struct OpenAiResponsesRequest {
    model: String,
    instructions: String,
    input: String,
}

#[derive(Debug, Deserialize)]
struct OpenAiResponsesResponse {
    output: Vec<OpenAiOutputItem>,
}

#[derive(Debug, Deserialize)]
struct OpenAiOutputItem {
    #[serde(default)]
    content: Vec<OpenAiOutputContent>,
}

#[derive(Debug, Deserialize)]
struct OpenAiOutputContent {
    #[serde(rename = "type")]
    content_type: String,
    text: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct GeminiGenerateContentRequest {
    system_instruction: GeminiContent,
    contents: [GeminiContent; 1],
}

#[derive(Debug, Serialize)]
struct GeminiContent {
    parts: [GeminiPart; 1],
}

#[derive(Debug, Serialize)]
struct GeminiPart {
    text: String,
}

#[derive(Debug, Deserialize)]
struct GeminiGenerateContentResponse {
    #[serde(default)]
    candidates: Vec<GeminiCandidate>,
    #[serde(rename = "promptFeedback")]
    prompt_feedback: Option<GeminiPromptFeedback>,
}

#[derive(Debug, Deserialize)]
struct GeminiCandidate {
    content: Option<GeminiContentResponse>,
}

#[derive(Debug, Deserialize)]
struct GeminiContentResponse {
    #[serde(default)]
    parts: Vec<GeminiPartResponse>,
}

#[derive(Debug, Deserialize)]
struct GeminiPartResponse {
    text: Option<String>,
    #[serde(default)]
    thought: bool,
}

#[derive(Debug, Deserialize)]
struct GeminiPromptFeedback {
    #[serde(rename = "blockReason")]
    block_reason: Option<String>,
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

fn resolve_input(args: &TranscriptionArgs, input: &Path) -> Result<(PathBuf, Option<String>)> {
    let input_text = input.to_string_lossy();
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

    let input = input
        .canonicalize()
        .with_context(|| format!("input file does not exist: {input:?}"))?;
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

fn build_ollama_chat_request(inputs: &SynthesisInputs) -> Result<OllamaChatRequest> {
    let prompt = build_prompt(inputs)?;
    Ok(OllamaChatRequest {
        model: inputs.model.clone(),
        messages: [
            ChatMessage {
                role: "system",
                content: prompt.system_instructions.clone(),
            },
            ChatMessage {
                role: "user",
                content: prompt.user_content.clone(),
            },
        ],
        stream: false,
    })
}

fn ollama_chat_endpoint(base_url: &str) -> Result<Url> {
    let mut endpoint =
        Url::parse(base_url).with_context(|| format!("invalid Ollama URL: {base_url}"))?;
    if !matches!(endpoint.scheme(), "http" | "https") {
        bail!("Ollama URL must use http or https");
    }
    if endpoint.host_str().is_none() {
        bail!("Ollama URL must include a host");
    }

    let base_path = endpoint.path().trim_end_matches('/');
    endpoint.set_path(&format!("{base_path}/api/chat"));
    endpoint.set_query(None);
    endpoint.set_fragment(None);
    Ok(endpoint)
}

fn send_synthesis_request(inputs: &SynthesisInputs, ollama_url: &str) -> Result<String> {
    let endpoint = ollama_chat_endpoint(ollama_url)?;
    let request = build_ollama_chat_request(inputs)?;
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30 * 60))
        .build()
        .context("failed to create Ollama HTTP client")?;
    let response = client
        .post(endpoint)
        .json(&request)
        .send()
        .context("failed to send request to Ollama")?
        .error_for_status()
        .context("Ollama returned an unsuccessful HTTP status")?;

    let response_body = response
        .text()
        .context("failed to read Ollama response body")?;
    parse_ollama_chat_response(&response_body)
}

fn parse_ollama_chat_response(response_body: &str) -> Result<String> {
    let response: OllamaChatResponse = serde_json::from_str(response_body)
        .context("Ollama returned invalid chat response JSON")?;
    validate_generated_content(response.message.content)
}

fn build_lmstudio_chat_request(
    inputs: &SynthesisInputs,
    reasoning: Option<LmStudioReasoning>,
    max_output_tokens: u32,
    context_length: u32,
) -> Result<LmStudioChatRequest> {
    let prompt = build_prompt(inputs)?;
    Ok(LmStudioChatRequest {
        model: inputs.model.clone(),
        input: prompt.user_content,
        system_prompt: prompt.system_instructions,
        stream: false,
        store: false,
        max_output_tokens,
        context_length,
        reasoning,
    })
}

fn lmstudio_chat_endpoint(base_url: &str) -> Result<Url> {
    let mut endpoint =
        Url::parse(base_url).with_context(|| format!("invalid LM Studio URL: {base_url}"))?;
    if !matches!(endpoint.scheme(), "http" | "https") {
        bail!("LM Studio URL must use http or https");
    }
    if endpoint.host_str().is_none() {
        bail!("LM Studio URL must include a host");
    }

    let base_path = endpoint.path().trim_end_matches('/');
    endpoint.set_path(&format!("{base_path}/api/v1/chat"));
    endpoint.set_query(None);
    endpoint.set_fragment(None);
    Ok(endpoint)
}

fn send_lmstudio_synthesis_request(
    inputs: &SynthesisInputs,
    base_url: &str,
    api_token: Option<&str>,
    reasoning: Option<LmStudioReasoning>,
    max_output_tokens: u32,
    context_length: u32,
) -> Result<String> {
    let endpoint = lmstudio_chat_endpoint(base_url)?;
    let request =
        build_lmstudio_chat_request(inputs, reasoning, max_output_tokens, context_length)?;
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30 * 60))
        .build()
        .context("failed to create LM Studio HTTP client")?;
    let mut http_request = client.post(endpoint).json(&request);
    if let Some(api_token) = api_token {
        http_request = http_request.bearer_auth(api_token);
    }
    let response = http_request
        .send()
        .context("failed to send request to LM Studio")?
        .error_for_status()
        .context("LM Studio returned an unsuccessful HTTP status")?;

    let response_body = response
        .text()
        .context("failed to read LM Studio response body")?;
    parse_lmstudio_chat_response(&response_body, max_output_tokens)
}

fn parse_lmstudio_chat_response(response_body: &str, max_output_tokens: u32) -> Result<String> {
    let response: LmStudioChatResponse = serde_json::from_str(response_body)
        .context("LM Studio returned invalid REST chat response JSON")?;
    let output_types = response
        .output
        .iter()
        .map(|item| item.output_type.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let content = response
        .output
        .into_iter()
        .filter(|item| item.output_type == "message")
        .filter_map(|item| item.content)
        .collect::<Vec<_>>()
        .join("\n");
    if response
        .stats
        .as_ref()
        .and_then(|stats| stats.total_output_tokens)
        .is_some_and(|tokens| tokens >= u64::from(max_output_tokens))
    {
        bail!(
            "LM Studio reached the max_output_tokens limit ({max_output_tokens}); the response may be truncated. Increase --lmstudio-max-output-tokens or reduce the prompt"
        );
    }
    if content.trim().is_empty() {
        let total_tokens = response
            .stats
            .as_ref()
            .and_then(|stats| stats.total_output_tokens)
            .map_or_else(|| "unknown".to_owned(), |tokens| tokens.to_string());
        let reasoning_tokens = response
            .stats
            .and_then(|stats| stats.reasoning_output_tokens)
            .map_or_else(|| "unknown".to_owned(), |tokens| tokens.to_string());
        bail!(
            "LM Studio returned no message text (output item types: {}; total output tokens: {total_tokens}; reasoning output tokens: {reasoning_tokens}). If this is a reasoning-only response, try --lmstudio-reasoning off",
            if output_types.is_empty() {
                "none"
            } else {
                &output_types
            }
        );
    }
    validate_generated_content(content)
}

fn run_lmstudio_synthesis(
    inputs: &SynthesisInputs,
    base_url: &str,
    api_token: Option<&str>,
    reasoning: Option<LmStudioReasoning>,
    max_output_tokens: u32,
    context_length: u32,
) -> Result<PathBuf> {
    let content = send_lmstudio_synthesis_request(
        inputs,
        base_url,
        api_token,
        reasoning,
        max_output_tokens,
        context_length,
    )?;
    save_article(&inputs.output, content)
}

fn run_synthesis(inputs: &SynthesisInputs, ollama_url: &str) -> Result<PathBuf> {
    let content = send_synthesis_request(inputs, ollama_url)?;
    save_article(&inputs.output, content)
}

fn build_openai_responses_request(inputs: &SynthesisInputs) -> Result<OpenAiResponsesRequest> {
    let prompt = build_prompt(inputs)?;
    Ok(OpenAiResponsesRequest {
        model: inputs.model.clone(),
        instructions: prompt.system_instructions,
        input: prompt.user_content,
    })
}

fn send_openai_synthesis_request(
    inputs: &SynthesisInputs,
    api_key: &str,
    endpoint: &str,
) -> Result<String> {
    let request = build_openai_responses_request(inputs)?;
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30 * 60))
        .build()
        .context("failed to create OpenAI HTTP client")?;
    let response = client
        .post(endpoint)
        .bearer_auth(api_key)
        .json(&request)
        .send()
        .context("failed to send request to OpenAI Responses API")?
        .error_for_status()
        .context("OpenAI Responses API returned an unsuccessful HTTP status")?;

    let response_body = response
        .text()
        .context("failed to read OpenAI Responses API response body")?;
    parse_openai_responses_response(&response_body)
}

fn parse_openai_responses_response(response_body: &str) -> Result<String> {
    let response: OpenAiResponsesResponse = serde_json::from_str(response_body)
        .context("OpenAI Responses API returned invalid response JSON")?;
    let content = response
        .output
        .into_iter()
        .flat_map(|item| item.content)
        .filter(|item| item.content_type == "output_text")
        .filter_map(|item| item.text)
        .collect::<String>();
    validate_generated_content(content)
}

fn run_openai_synthesis(
    inputs: &SynthesisInputs,
    api_key: &str,
    endpoint: &str,
) -> Result<PathBuf> {
    let content = send_openai_synthesis_request(inputs, api_key, endpoint)?;
    save_article(&inputs.output, content)
}

fn build_gemini_generate_content_request(
    inputs: &SynthesisInputs,
) -> Result<GeminiGenerateContentRequest> {
    let prompt = build_prompt(inputs)?;
    Ok(GeminiGenerateContentRequest {
        system_instruction: GeminiContent {
            parts: [GeminiPart {
                text: prompt.system_instructions,
            }],
        },
        contents: [GeminiContent {
            parts: [GeminiPart {
                text: prompt.user_content,
            }],
        }],
    })
}

fn gemini_generate_content_endpoint(model: &str, base_url: &str) -> Result<Url> {
    let mut endpoint =
        Url::parse(base_url).with_context(|| format!("invalid Gemini API URL: {base_url}"))?;
    if !matches!(endpoint.scheme(), "http" | "https") {
        bail!("Gemini API URL must use http or https");
    }
    if endpoint.host_str().is_none() {
        bail!("Gemini API URL must include a host");
    }

    {
        let mut path_segments = endpoint
            .path_segments_mut()
            .map_err(|()| anyhow::anyhow!("Gemini API URL cannot be used as a base"))?;
        path_segments.pop_if_empty();
        path_segments.push("v1beta");
        path_segments.push("models");
        path_segments.push(&format!("{model}:generateContent"));
    }
    endpoint.set_query(None);
    endpoint.set_fragment(None);
    Ok(endpoint)
}

fn send_gemini_synthesis_request(
    inputs: &SynthesisInputs,
    api_key: &str,
    endpoint: &str,
) -> Result<String> {
    let request = build_gemini_generate_content_request(inputs)?;
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30 * 60))
        .build()
        .context("failed to create Gemini HTTP client")?;
    let response = client
        .post(endpoint)
        .header("x-goog-api-key", api_key)
        .json(&request)
        .send()
        .context("failed to send request to Gemini generateContent API")?
        .error_for_status()
        .context("Gemini generateContent API returned an unsuccessful HTTP status")?;

    let response_body = response
        .text()
        .context("failed to read Gemini API response body")?;
    parse_gemini_generate_content_response(&response_body)
}

fn parse_gemini_generate_content_response(response_body: &str) -> Result<String> {
    let response: GeminiGenerateContentResponse = serde_json::from_str(response_body)
        .context("Gemini generateContent API returned invalid response JSON")?;
    if let Some(block_reason) = response
        .prompt_feedback
        .and_then(|feedback| feedback.block_reason)
    {
        bail!("Gemini blocked the synthesis prompt (reason: {block_reason})");
    }
    let content = response
        .candidates
        .into_iter()
        .next()
        .and_then(|candidate| candidate.content)
        .map(|content| {
            content
                .parts
                .into_iter()
                .filter(|part| !part.thought)
                .filter_map(|part| part.text)
                .collect::<String>()
        })
        .unwrap_or_default();
    validate_generated_content(content)
}

fn run_gemini_synthesis(
    inputs: &SynthesisInputs,
    api_key: &str,
    base_url: &str,
) -> Result<PathBuf> {
    let endpoint = gemini_generate_content_endpoint(&inputs.model, base_url)?;
    let content = send_gemini_synthesis_request(inputs, api_key, endpoint.as_str())?;
    save_article(&inputs.output, content)
}

fn run_transcription(mut args: TranscriptionArgs) -> Result<PathBuf> {
    let input = args
        .input
        .take()
        .context("--input is required when transcribing")?;
    let (input, source_url) = resolve_input(&args, &input)?;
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
    Ok(text_path)
}

fn run_synthesis_command(args: SynthesizeArgs) -> Result<PathBuf> {
    let provider = args.provider;
    let ollama_url = args.ollama_url;
    let lmstudio_url = args.lmstudio_url;
    let lmstudio_reasoning = args.lmstudio_reasoning;
    let lmstudio_max_output_tokens = args.lmstudio_max_output_tokens;
    let lmstudio_context_length = args.lmstudio_context_length;
    let model = resolve_model(provider, args.model)?;
    let api_key = synthesis_api_key(provider)?;
    let inputs = load_inputs(
        &args.transcript,
        &args.prompt,
        SynthesisInputOptions {
            provider,
            domains: args.domains,
            source_field: args.source_field,
            model: Some(model),
            output: args.output,
        },
    )?;
    eprintln!(
        "Preparing {} synthesis (\n\tdomains: {};\n \tsource field: {};\n \tmodel: {};\n \toutput: {}\n).",
        match provider {
            SynthesisProvider::Ollama => "Ollama",
            SynthesisProvider::Lmstudio => "LM Studio",
            SynthesisProvider::Openai => "OpenAI",
            SynthesisProvider::Gemini => "Gemini",
        },
        inputs.domains.join(", "),
        inputs.source_field.as_deref().unwrap_or("infer"),
        inputs.model,
        inputs.output.display(),
    );
    let output_path = match provider {
        SynthesisProvider::Ollama => run_synthesis(&inputs, &ollama_url)?,
        SynthesisProvider::Lmstudio => run_lmstudio_synthesis(
            &inputs,
            &lmstudio_url,
            api_key.as_deref(),
            lmstudio_reasoning,
            lmstudio_max_output_tokens,
            lmstudio_context_length,
        )?,
        SynthesisProvider::Openai => run_openai_synthesis(
            &inputs,
            api_key
                .as_deref()
                .context("OPENAI_API_KEY is unavailable for OpenAI synthesis")?,
            OPENAI_RESPONSES_ENDPOINT,
        )?,
        SynthesisProvider::Gemini => run_gemini_synthesis(
            &inputs,
            api_key
                .as_deref()
                .context("GEMINI_API_KEY is unavailable for Gemini synthesis")?,
            GEMINI_API_BASE_URL,
        )?,
    };
    eprintln!("Saved synthesized article to {}", output_path.display());
    Ok(output_path)
}

fn synthesis_api_key(provider: SynthesisProvider) -> Result<Option<String>> {
    let api_key = match provider {
        SynthesisProvider::Ollama => None,
        SynthesisProvider::Lmstudio => std::env::var("LM_API_TOKEN").ok(),
        SynthesisProvider::Openai => std::env::var("OPENAI_API_KEY").ok(),
        SynthesisProvider::Gemini => std::env::var("GEMINI_API_KEY").ok(),
    };
    validate_provider_credentials(provider, api_key.as_deref()).map(|()| api_key)
}

fn run_pipeline(args: PipelineArgs) -> Result<()> {
    let synthesis_model = resolve_model(args.provider, args.synthesis_model)?;
    let _ = synthesis_api_key(args.provider)?;

    let transcription_args = TranscriptionArgs {
        input: Some(args.input),
        output_dir: args.output_dir,
        model: args.asr_model,
        language: args.language,
        python: args.python,
        ffmpeg: args.ffmpeg,
        downloader: args.downloader,
    };
    let transcript_path = run_transcription(transcription_args)?;

    let synthesis_args = SynthesizeArgs {
        transcript: transcript_path,
        domains: args.domains,
        provider: args.provider,
        source_field: args.source_field,
        model: Some(synthesis_model),
        prompt: args.prompt,
        output: args.output,
        ollama_url: args.ollama_url,
        lmstudio_url: args.lmstudio_url,
        lmstudio_reasoning: args.lmstudio_reasoning,
        lmstudio_max_output_tokens: args.lmstudio_max_output_tokens,
        lmstudio_context_length: args.lmstudio_context_length,
    };
    run_synthesis_command(synthesis_args)?;
    Ok(())
}

fn run(args: Args) -> Result<()> {
    let Args {
        command,
        transcription,
    } = args;
    match command {
        Some(Commands::Pipeline(pipeline_args)) => run_pipeline(pipeline_args),
        Some(Commands::Synthesize(synthesis_args)) => {
            run_synthesis_command(synthesis_args)?;
            Ok(())
        }
        None => run_transcription(transcription).map(|_| ()),
    }
}

fn main() -> Result<()> {
    run(Args::parse())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::{
        LmStudioReasoning, Path, build_gemini_generate_content_request,
        build_lmstudio_chat_request, build_ollama_chat_request, build_openai_responses_request,
        gemini_generate_content_endpoint, lmstudio_chat_endpoint, normalize_youtube_url,
        ollama_chat_endpoint, parse_download_result, parse_gemini_generate_content_response,
        parse_lmstudio_chat_response, parse_ollama_chat_response, parse_openai_responses_response,
        run_gemini_synthesis, run_lmstudio_synthesis, run_openai_synthesis, run_synthesis,
        send_synthesis_request, write_atomic, youtube_download_command,
    };
    use crate::synthesis::{Inputs as SynthesisInputs, Provider as SynthesisProvider};

    fn synthesis_inputs() -> SynthesisInputs {
        SynthesisInputs {
            transcript: "A source text.\nWith a second line.".to_owned(),
            prompt: "Follow these synthesis instructions.".to_owned(),
            domains: vec!["Thermodynamics".to_owned()],
            source_field: None,
            model: "qwen3:8b".to_owned(),
            output: Path::new("articles/source.md").to_path_buf(),
        }
    }

    fn mock_ollama_server(
        status: &'static str,
        response: &'static str,
    ) -> (String, std::thread::JoinHandle<(String, serde_json::Value)>) {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;
        use std::thread;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut request_line = String::new();
            reader.read_line(&mut request_line).unwrap();

            let mut content_length = 0;
            loop {
                let mut header = String::new();
                reader.read_line(&mut header).unwrap();
                if header == "\r\n" || header.is_empty() {
                    break;
                }
                if let Some((name, value)) = header.split_once(':')
                    && name.eq_ignore_ascii_case("content-length")
                {
                    content_length = value.trim().parse::<usize>().unwrap();
                }
            }
            let mut body = vec![0; content_length];
            reader.read_exact(&mut body).unwrap();
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}",
                response.len()
            )
            .unwrap();
            (
                request_line,
                serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            )
        });
        (format!("http://{address}"), server)
    }

    fn mock_openai_server(
        status: &'static str,
        response: &'static str,
    ) -> (
        String,
        std::thread::JoinHandle<(String, String, serde_json::Value)>,
    ) {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;
        use std::thread;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut request_line = String::new();
            reader.read_line(&mut request_line).unwrap();

            let mut headers = String::new();
            let mut content_length = 0;
            loop {
                let mut header = String::new();
                reader.read_line(&mut header).unwrap();
                if header == "\r\n" || header.is_empty() {
                    break;
                }
                if let Some((name, value)) = header.split_once(':')
                    && name.eq_ignore_ascii_case("content-length")
                {
                    content_length = value.trim().parse::<usize>().unwrap();
                }
                headers.push_str(&header);
            }
            let mut body = vec![0; content_length];
            reader.read_exact(&mut body).unwrap();
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}",
                response.len()
            )
            .unwrap();
            (
                request_line,
                headers,
                serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            )
        });
        (format!("http://{address}/v1/responses"), server)
    }

    fn mock_gemini_server(
        status: &'static str,
        response: &'static str,
    ) -> (
        String,
        std::thread::JoinHandle<(String, String, serde_json::Value)>,
    ) {
        use std::io::{BufRead, BufReader, Read, Write};
        use std::net::TcpListener;
        use std::thread;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut request_line = String::new();
            reader.read_line(&mut request_line).unwrap();

            let mut headers = String::new();
            let mut content_length = 0;
            loop {
                let mut header = String::new();
                reader.read_line(&mut header).unwrap();
                if header == "\r\n" || header.is_empty() {
                    break;
                }
                if let Some((name, value)) = header.split_once(':')
                    && name.eq_ignore_ascii_case("content-length")
                {
                    content_length = value.trim().parse::<usize>().unwrap();
                }
                headers.push_str(&header);
            }
            let mut body = vec![0; content_length];
            reader.read_exact(&mut body).unwrap();
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}",
                response.len()
            )
            .unwrap();
            (
                request_line,
                headers,
                serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            )
        });
        (format!("http://{address}"), server)
    }

    #[test]
    fn builds_chat_request_with_system_prompt_and_separate_context() {
        let inputs = synthesis_inputs();
        let request = build_ollama_chat_request(&inputs).unwrap();
        let serialized = serde_json::to_value(request).unwrap();

        assert_eq!(serialized["model"], "qwen3:8b");
        assert_eq!(serialized["stream"], false);
        assert_eq!(serialized["messages"][0]["role"], "system");
        assert_eq!(
            serialized["messages"][0]["content"],
            "Follow these synthesis instructions."
        );
        assert_eq!(serialized["messages"][1]["role"], "user");
        let user_message = serialized["messages"][1]["content"].as_str().unwrap();
        assert!(user_message.contains("Source Field: Infer this from the source text"));
        assert!(user_message.contains("Target Domains: Thermodynamics"));
        assert!(user_message.contains("Tone: Explanatory, inspirational, and contemplating."));
        assert!(user_message.contains(r#""A source text.\nWith a second line.""#));
    }

    #[test]
    fn includes_explicit_source_field_in_user_message() {
        let mut inputs = synthesis_inputs();
        inputs.source_field = Some("Jungian psychology".to_owned());

        let request = build_ollama_chat_request(&inputs).unwrap();

        assert!(
            request.messages[1]
                .content
                .contains("Source Field: Jungian psychology")
        );
    }

    #[test]
    fn includes_all_requested_domains_in_order() {
        let mut inputs = synthesis_inputs();
        inputs.domains = vec!["Actuarial Science".to_owned(), "Data Science".to_owned()];

        let request = build_ollama_chat_request(&inputs).unwrap();

        assert!(
            request.messages[1]
                .content
                .contains("Target Domains: Actuarial Science; Data Science")
        );
    }

    #[test]
    fn endpoint_appends_chat_path_and_rejects_non_http_schemes() {
        assert_eq!(
            ollama_chat_endpoint("http://127.0.0.1:11434/")
                .unwrap()
                .as_str(),
            "http://127.0.0.1:11434/api/chat"
        );
        assert!(ollama_chat_endpoint("file:///tmp/ollama").is_err());
    }

    #[test]
    fn sends_chat_request_to_ollama_endpoint() {
        let (ollama_url, server) = mock_ollama_server(
            "200 OK",
            r#"{"message":{"role":"assistant","content":"ok"}}"#,
        );
        let inputs = synthesis_inputs();
        let response = send_synthesis_request(&inputs, &ollama_url).unwrap();
        let (request_line, request_body) = server.join().unwrap();

        assert!(request_line.starts_with("POST /api/chat HTTP/"));
        assert_eq!(request_body["model"], "qwen3:8b");
        assert_eq!(
            request_body["messages"][0]["content"],
            "Follow these synthesis instructions."
        );
        assert_eq!(request_body["stream"], false);
        assert_eq!(response, "ok");
    }

    #[test]
    fn builds_lmstudio_chat_request_with_system_and_user_messages() {
        let inputs = synthesis_inputs();
        let request =
            build_lmstudio_chat_request(&inputs, Some(LmStudioReasoning::Off), 131_072, 131_072)
                .unwrap();
        let serialized = serde_json::to_value(request).unwrap();

        assert_eq!(serialized["model"], "qwen3:8b");
        assert_eq!(serialized["stream"], false);
        assert_eq!(
            serialized["system_prompt"],
            "Follow these synthesis instructions."
        );
        assert_eq!(serialized["store"], false);
        assert_eq!(serialized["max_output_tokens"], 131_072);
        assert_eq!(serialized["context_length"], 131_072);
        assert_eq!(serialized["reasoning"], "off");
        assert!(
            serialized["input"]
                .as_str()
                .unwrap()
                .contains("Target Domains: Thermodynamics")
        );
    }

    #[test]
    fn appends_lmstudio_native_chat_path_and_rejects_invalid_urls() {
        assert_eq!(
            lmstudio_chat_endpoint("http://127.0.0.1:1234/")
                .unwrap()
                .as_str(),
            "http://127.0.0.1:1234/api/v1/chat"
        );
        assert!(lmstudio_chat_endpoint("file:///tmp/lmstudio").is_err());
    }

    #[test]
    fn parses_lmstudio_message_output_and_ignores_reasoning_items() {
        assert_eq!(
            parse_lmstudio_chat_response(
                r##"{"output":[{"type":"reasoning","content":"private reasoning"},{"type":"message","content":"# Article\nGenerated."}]}"##,
                8192
            )
            .unwrap(),
            "# Article\nGenerated."
        );
        assert!(parse_lmstudio_chat_response("not json", 8192).is_err());
        assert!(parse_lmstudio_chat_response(r#"{"output":[]}"#, 8192).is_err());
        assert!(
            parse_lmstudio_chat_response(
                r#"{"output":[{"type":"reasoning","content":"only reasoning"}]}"#,
                8192
            )
            .is_err()
        );
        let error = parse_lmstudio_chat_response(
            r#"{"output":[{"type":"reasoning","content":"hidden"}],"stats":{"total_output_tokens":18,"reasoning_output_tokens":18}}"#,
            8192,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("output item types: reasoning"));
        assert!(error.contains("total output tokens: 18"));
        assert!(error.contains("--lmstudio-reasoning off"));
        let truncated = parse_lmstudio_chat_response(
            r#"{"output":[{"type":"message","content":"partial"}],"stats":{"total_output_tokens":8192}}"#,
            8192,
        )
        .unwrap_err()
        .to_string();
        assert!(truncated.contains("--lmstudio-max-output-tokens"));
    }

    #[test]
    fn sends_lmstudio_native_chat_request_with_optional_auth_and_saves_article() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("articles/source.md");
        let (endpoint, server) = mock_openai_server(
            "200 OK",
            r##"{"output":[{"type":"message","content":"# LM Studio\n\nGenerated article."}],"stats":{"total_output_tokens":18}}"##,
        );
        let base_url = endpoint.strip_suffix("/v1/responses").unwrap();
        let mut inputs = synthesis_inputs();
        inputs.output = output.clone();

        let saved_path = run_lmstudio_synthesis(
            &inputs,
            base_url,
            Some("local-test-token"),
            Some(LmStudioReasoning::Off),
            8192,
            8192,
        )
        .unwrap();
        let (request_line, headers, request_body) = server.join().unwrap();

        assert!(request_line.starts_with("POST /api/v1/chat HTTP/"));
        assert!(
            headers
                .lines()
                .any(|header| header.eq_ignore_ascii_case("authorization: Bearer local-test-token"))
        );
        assert_eq!(request_body["model"], "qwen3:8b");
        assert_eq!(
            request_body["system_prompt"],
            "Follow these synthesis instructions."
        );
        assert!(
            request_body["input"]
                .as_str()
                .unwrap()
                .contains("Target Domains: Thermodynamics")
        );
        assert_eq!(request_body["stream"], false);
        assert_eq!(request_body["store"], false);
        assert_eq!(request_body["max_output_tokens"], 8192);
        assert_eq!(request_body["context_length"], 8192);
        assert_eq!(saved_path, output);
        assert_eq!(
            fs::read_to_string(saved_path).unwrap(),
            "# LM Studio\n\nGenerated article.\n"
        );
    }

    #[test]
    fn does_not_save_lmstudio_output_for_http_or_response_errors() {
        let failures = [
            ("200 OK", "not json", "malformed response"),
            ("200 OK", r#"{"output":[]}"#, "empty response"),
            (
                "500 Internal Server Error",
                r#"{"error":{"message":"unavailable"}}"#,
                "http error",
            ),
        ];

        for (status, response, case) in failures {
            let directory = tempfile::tempdir().unwrap();
            let output = directory.path().join("articles/source.md");
            let (endpoint, server) = mock_openai_server(status, response);
            let base_url = endpoint.strip_suffix("/v1/responses").unwrap();
            let mut inputs = synthesis_inputs();
            inputs.output = output.clone();

            assert!(
                run_lmstudio_synthesis(&inputs, base_url, None, None, 8192, 8192).is_err(),
                "{case}"
            );
            let _ = server.join().unwrap();
            assert!(!output.exists(), "{case}");
        }
    }

    #[test]
    fn builds_responses_request_with_instructions_and_input() {
        let inputs = synthesis_inputs();
        let request = build_openai_responses_request(&inputs).unwrap();
        let serialized = serde_json::to_value(request).unwrap();

        assert_eq!(serialized["model"], "qwen3:8b");
        assert_eq!(
            serialized["instructions"],
            "Follow these synthesis instructions."
        );
        assert!(
            serialized["input"]
                .as_str()
                .unwrap()
                .contains("Target Domains: Thermodynamics")
        );
        assert!(
            serialized["input"]
                .as_str()
                .unwrap()
                .contains(r#""A source text.\nWith a second line.""#)
        );
    }

    #[test]
    fn parses_responses_text_and_rejects_malformed_or_empty_output() {
        let response = parse_openai_responses_response(
            r##"{"output":[{"type":"message","content":[{"type":"output_text","text":"# Article"},{"type":"output_text","text":"\nText."}]}]}"##,
        )
        .unwrap();
        assert_eq!(response, "# Article\nText.");

        assert!(parse_openai_responses_response("not json").is_err());
        assert!(
            parse_openai_responses_response(r#"{"output":[{"type":"message","content":[]}]}"#)
                .is_err()
        );
        assert!(
            parse_openai_responses_response(
                r#"{"output":[{"type":"message","content":[{"type":"refusal","refusal":"No"}]}]}"#
            )
            .is_err()
        );
    }

    #[test]
    fn sends_responses_request_with_bearer_auth_and_saves_generated_article() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("articles/source.md");
        let (endpoint, server) = mock_openai_server(
            "200 OK",
            r##"{"output":[{"type":"message","content":[{"type":"output_text","text":"# Synthesis\n\nGenerated article."}]}]}"##,
        );
        let mut inputs = synthesis_inputs();
        inputs.output = output.clone();

        let saved_path = run_openai_synthesis(&inputs, "local-test-key", &endpoint).unwrap();
        let (request_line, headers, request_body) = server.join().unwrap();

        assert!(request_line.starts_with("POST /v1/responses HTTP/"));
        assert!(
            headers
                .lines()
                .any(|header| header.eq_ignore_ascii_case("authorization: Bearer local-test-key"))
        );
        assert_eq!(request_body["model"], "qwen3:8b");
        assert_eq!(
            request_body["instructions"],
            "Follow these synthesis instructions."
        );
        assert!(!request_body.to_string().contains("local-test-key"));
        assert_eq!(saved_path, output);
        assert_eq!(
            fs::read_to_string(saved_path).unwrap(),
            "# Synthesis\n\nGenerated article.\n"
        );
    }

    #[test]
    fn does_not_save_openai_output_for_http_or_response_errors() {
        let failures = [
            ("200 OK", "not json", "malformed response"),
            (
                "200 OK",
                r#"{"output":[{"type":"message","content":[]}]}"#,
                "empty response",
            ),
            (
                "500 Internal Server Error",
                r#"{"error":{"message":"unavailable"}}"#,
                "http error",
            ),
        ];

        for (status, response, case) in failures {
            let directory = tempfile::tempdir().unwrap();
            let output = directory.path().join("articles/source.md");
            let (endpoint, server) = mock_openai_server(status, response);
            let mut inputs = synthesis_inputs();
            inputs.output = output.clone();

            assert!(
                run_openai_synthesis(&inputs, "local-test-key", &endpoint).is_err(),
                "{case}"
            );
            let _ = server.join().unwrap();
            assert!(!output.exists(), "{case}");
        }
    }

    #[test]
    fn builds_gemini_request_with_system_instruction_and_user_content() {
        let inputs = synthesis_inputs();
        let request = build_gemini_generate_content_request(&inputs).unwrap();
        let serialized = serde_json::to_value(request).unwrap();

        assert_eq!(
            serialized["systemInstruction"]["parts"][0]["text"],
            "Follow these synthesis instructions."
        );
        assert!(
            serialized["contents"][0]["parts"][0]["text"]
                .as_str()
                .unwrap()
                .contains("Target Domains: Thermodynamics")
        );
        assert!(
            serialized["contents"][0]["parts"][0]["text"]
                .as_str()
                .unwrap()
                .contains(r#""A source text.\nWith a second line.""#)
        );
    }

    #[test]
    fn builds_gemini_endpoint_and_rejects_invalid_urls() {
        assert_eq!(
            gemini_generate_content_endpoint("gemini-2.0-flash", "https://example.test/")
                .unwrap()
                .as_str(),
            "https://example.test/v1beta/models/gemini-2.0-flash:generateContent"
        );
        assert!(gemini_generate_content_endpoint("model", "file:///tmp/gemini").is_err());
        assert!(
            gemini_generate_content_endpoint("models/gemini-flash", "https://example.test")
                .unwrap()
                .path()
                .contains("models%2Fgemini-flash")
        );
    }

    #[test]
    fn parses_gemini_text_and_rejects_malformed_empty_or_blocked_responses() {
        let response = parse_gemini_generate_content_response(
            r##"{"candidates":[{"content":{"parts":[{"text":"# Article"},{"text":"\nText."}]}}]}"##,
        )
        .unwrap();
        assert_eq!(response, "# Article\nText.");

        let response = parse_gemini_generate_content_response(
            r#"{"candidates":[{"content":{"parts":[{"text":"internal thought","thought":true},{"text":"visible"}]}}]}"#,
        )
        .unwrap();
        assert_eq!(response, "visible");

        assert!(parse_gemini_generate_content_response("not json").is_err());
        assert!(parse_gemini_generate_content_response(r#"{"candidates":[]}"#).is_err());
        let blocked = parse_gemini_generate_content_response(
            r#"{"candidates":[],"promptFeedback":{"blockReason":"SAFETY"}}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(blocked.contains("SAFETY"));
    }

    #[test]
    fn sends_gemini_request_with_api_key_header_and_saves_generated_article() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("articles/source.md");
        let (base_url, server) = mock_gemini_server(
            "200 OK",
            r##"{"candidates":[{"content":{"parts":[{"text":"# Gemini Synthesis\n\nGenerated article."}]}}]}"##,
        );
        let mut inputs = synthesis_inputs();
        inputs.model = "gemini-2.0-flash".to_owned();
        inputs.output = output.clone();

        let saved_path = run_gemini_synthesis(&inputs, "local-test-key", &base_url).unwrap();
        let (request_line, headers, request_body) = server.join().unwrap();

        assert!(
            request_line.starts_with("POST /v1beta/models/gemini-2.0-flash:generateContent HTTP/")
        );
        assert!(
            headers
                .lines()
                .any(|header| header.eq_ignore_ascii_case("x-goog-api-key: local-test-key"))
        );
        assert!(!request_body.to_string().contains("local-test-key"));
        assert_eq!(
            request_body["systemInstruction"]["parts"][0]["text"],
            "Follow these synthesis instructions."
        );
        assert_eq!(saved_path, output);
        assert_eq!(
            fs::read_to_string(saved_path).unwrap(),
            "# Gemini Synthesis\n\nGenerated article.\n"
        );
    }

    #[test]
    fn does_not_save_gemini_output_for_http_or_response_errors() {
        let failures = [
            ("200 OK", "not json", "malformed response"),
            ("200 OK", r#"{"candidates":[]}"#, "empty response"),
            (
                "403 Forbidden",
                r#"{"error":{"message":"unavailable"}}"#,
                "http error",
            ),
        ];

        for (status, response, case) in failures {
            let directory = tempfile::tempdir().unwrap();
            let output = directory.path().join("articles/source.md");
            let (base_url, server) = mock_gemini_server(status, response);
            let mut inputs = synthesis_inputs();
            inputs.model = "gemini-2.0-flash".to_owned();
            inputs.output = output.clone();

            assert!(
                run_gemini_synthesis(&inputs, "local-test-key", &base_url).is_err(),
                "{case}"
            );
            let _ = server.join().unwrap();
            assert!(!output.exists(), "{case}");
        }
    }

    #[test]
    fn saves_generated_markdown_atomically_after_successful_response() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("articles/source.md");
        let (ollama_url, server) = mock_ollama_server(
            "200 OK",
            r##"{"message":{"role":"assistant","content":"# Synthesis\n\nGenerated article."}}"##,
        );
        let mut inputs = synthesis_inputs();
        inputs.output = output.clone();

        let saved_path = run_synthesis(&inputs, &ollama_url).unwrap();
        let _ = server.join().unwrap();

        assert_eq!(saved_path, output);
        assert_eq!(
            fs::read_to_string(saved_path).unwrap(),
            "# Synthesis\n\nGenerated article.\n"
        );
    }

    #[test]
    fn rejects_invalid_or_empty_chat_response_content() {
        assert!(parse_ollama_chat_response("not json").is_err());
        assert!(parse_ollama_chat_response(r#"{"message":{"content":" \n\t"}}"#).is_err());
        assert!(parse_ollama_chat_response(r#"{"done":true}"#).is_err());
    }

    #[test]
    fn does_not_save_output_for_invalid_content_or_http_errors() {
        let failures = [
            ("200 OK", "not json", "invalid"),
            ("200 OK", r#"{"message":{"content":" "}}"#, "empty"),
            (
                "500 Internal Server Error",
                r#"{"error":"model unavailable"}"#,
                "http error",
            ),
        ];

        for (status, response, case) in failures {
            let directory = tempfile::tempdir().unwrap();
            let output = directory.path().join("articles/source.md");
            let (ollama_url, server) = mock_ollama_server(status, response);
            let mut inputs = synthesis_inputs();
            inputs.output = output.clone();

            assert!(run_synthesis(&inputs, &ollama_url).is_err(), "{case}");
            let _ = server.join().unwrap();
            assert!(!output.exists(), "{case}");
        }
    }

    #[test]
    fn synthesis_cli_accepts_multiple_domains_without_changing_transcription_cli() {
        use clap::Parser;

        let synthesis = super::Args::try_parse_from([
            "video-to-text",
            "synthesize",
            "--transcript",
            "texts/example.txt",
            "--provider",
            "ollama",
            "--domains",
            "Actuarial Science",
            "Data Science",
            "--model",
            "qwen3:8b",
        ])
        .unwrap();
        assert!(matches!(
            synthesis.command,
            Some(super::Commands::Synthesize(_))
        ));

        let openai = super::Args::try_parse_from([
            "video-to-text",
            "synthesize",
            "--transcript",
            "texts/example.txt",
            "--provider",
            "openai",
            "--model",
            "gpt-model",
        ])
        .unwrap();
        let Some(super::Commands::Synthesize(openai)) = openai.command else {
            panic!("expected synthesize subcommand");
        };
        assert_eq!(openai.provider, SynthesisProvider::Openai);
        assert_eq!(openai.model.as_deref(), Some("gpt-model"));

        let gemini = super::Args::try_parse_from([
            "video-to-text",
            "synthesize",
            "--transcript",
            "texts/example.txt",
            "--provider",
            "gemini",
            "--model",
            "gemini-model",
        ])
        .unwrap();
        let Some(super::Commands::Synthesize(gemini)) = gemini.command else {
            panic!("expected synthesize subcommand");
        };
        assert_eq!(gemini.provider, SynthesisProvider::Gemini);
        assert_eq!(gemini.model.as_deref(), Some("gemini-model"));

        let lmstudio = super::Args::try_parse_from([
            "video-to-text",
            "synthesize",
            "--transcript",
            "texts/example.txt",
            "--provider",
            "lmstudio",
            "--model",
            "local-model",
            "--lmstudio-url",
            "http://127.0.0.1:1234",
            "--lmstudio-reasoning",
            "off",
            "--lmstudio-max-output-tokens",
            "12288",
            "--lmstudio-context-length",
            "65536",
        ])
        .unwrap();
        let Some(super::Commands::Synthesize(lmstudio)) = lmstudio.command else {
            panic!("expected synthesize subcommand");
        };
        assert_eq!(lmstudio.provider, SynthesisProvider::Lmstudio);
        assert_eq!(lmstudio.model.as_deref(), Some("local-model"));
        assert_eq!(lmstudio.lmstudio_url, "http://127.0.0.1:1234");
        assert_eq!(
            lmstudio.lmstudio_reasoning,
            Some(super::LmStudioReasoning::Off)
        );
        assert_eq!(lmstudio.lmstudio_max_output_tokens, 12288);
        assert_eq!(lmstudio.lmstudio_context_length, 65536);

        let defaults = super::Args::try_parse_from([
            "video-to-text",
            "synthesize",
            "--transcript",
            "texts/example.txt",
        ])
        .unwrap();
        let Some(super::Commands::Synthesize(defaults)) = defaults.command else {
            panic!("expected synthesize subcommand");
        };
        assert_eq!(defaults.provider, SynthesisProvider::Gemini);
        assert_eq!(defaults.model, None);
        assert_eq!(defaults.lmstudio_reasoning, None);
        assert_eq!(defaults.lmstudio_max_output_tokens, 131_072);
        assert_eq!(defaults.lmstudio_context_length, 131_072);
        assert_eq!(
            defaults.domains,
            vec!["Actuarial Science".to_owned(), "Data Science".to_owned()]
        );

        let comma_separated = super::Args::try_parse_from([
            "video-to-text",
            "synthesize",
            "--transcript",
            "texts/example.txt",
            "--domains",
            "Actuarial Science,Data Science",
        ])
        .unwrap();
        let Some(super::Commands::Synthesize(comma_separated)) = comma_separated.command else {
            panic!("expected synthesize subcommand");
        };
        assert_eq!(
            comma_separated.domains,
            vec!["Actuarial Science", "Data Science"]
        );

        let transcription =
            super::Args::try_parse_from(["video-to-text", "--input", "video.mp4"]).unwrap();
        assert!(transcription.command.is_none());
        assert_eq!(
            transcription.transcription.input.as_deref(),
            Some(std::path::Path::new("video.mp4"))
        );
    }

    #[test]
    fn pipeline_cli_accepts_input_and_separate_asr_and_synthesis_models() {
        use clap::Parser;

        let args = super::Args::try_parse_from([
            "video-to-text",
            "pipeline",
            "--input",
            "https://youtu.be/jHHpEEm4w1M",
            "--asr-model",
            "local-asr",
            "--synthesis-model",
            "gemma4:31b",
            "--provider",
            "openai",
            "--domains",
            "Actuarial Science",
            "Data Science",
        ])
        .unwrap();

        let Some(super::Commands::Pipeline(pipeline)) = args.command else {
            panic!("expected pipeline subcommand");
        };
        assert_eq!(pipeline.input, Path::new("https://youtu.be/jHHpEEm4w1M"));
        assert_eq!(pipeline.asr_model, "local-asr");
        assert_eq!(pipeline.synthesis_model.as_deref(), Some("gemma4:31b"));
        assert_eq!(pipeline.provider, SynthesisProvider::Openai);
        assert_eq!(
            pipeline.domains,
            vec!["Actuarial Science".to_owned(), "Data Science".to_owned()]
        );
        assert_eq!(pipeline.source_field.as_deref(), Some("Psychology"));

        let defaults =
            super::Args::try_parse_from(["video-to-text", "pipeline", "--input", "video.mp4"])
                .unwrap();
        let Some(super::Commands::Pipeline(defaults)) = defaults.command else {
            panic!("expected pipeline subcommand");
        };
        assert_eq!(
            defaults.domains,
            vec!["Actuarial Science".to_owned(), "Data Science".to_owned()]
        );
        assert_eq!(defaults.provider, SynthesisProvider::Gemini);
        assert_eq!(defaults.synthesis_model, None);

        let lmstudio = super::Args::try_parse_from([
            "video-to-text",
            "pipeline",
            "--input",
            "video.mp4",
            "--provider",
            "lmstudio",
            "--synthesis-model",
            "local-model",
            "--lmstudio-url",
            "http://127.0.0.1:1234",
            "--lmstudio-reasoning",
            "off",
            "--lmstudio-max-output-tokens",
            "12288",
            "--lmstudio-context-length",
            "65536",
        ])
        .unwrap();
        let Some(super::Commands::Pipeline(lmstudio)) = lmstudio.command else {
            panic!("expected pipeline subcommand");
        };
        assert_eq!(lmstudio.provider, SynthesisProvider::Lmstudio);
        assert_eq!(lmstudio.synthesis_model.as_deref(), Some("local-model"));
        assert_eq!(lmstudio.lmstudio_url, "http://127.0.0.1:1234");
        assert_eq!(
            lmstudio.lmstudio_reasoning,
            Some(super::LmStudioReasoning::Off)
        );
        assert_eq!(lmstudio.lmstudio_max_output_tokens, 12288);
        assert_eq!(lmstudio.lmstudio_context_length, 65536);

        let gemini = super::Args::try_parse_from([
            "video-to-text",
            "pipeline",
            "--input",
            "video.mp4",
            "--provider",
            "gemini",
            "--synthesis-model",
            "gemini-model",
        ])
        .unwrap();
        let Some(super::Commands::Pipeline(gemini)) = gemini.command else {
            panic!("expected pipeline subcommand");
        };
        assert_eq!(gemini.provider, SynthesisProvider::Gemini);
        assert_eq!(gemini.synthesis_model.as_deref(), Some("gemini-model"));
    }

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
