# video-to-text

A local-first Rust application for extracting audio from media and transcribing
Mandarin speech with Qwen3-ASR, and synthesizing bilingual articles from
transcripts with a locally served Ollama model. Qwen3-ASR runs through the
Python `qwen-asr` package; the Rust CLI orchestrates that Python component.

## Prerequisites

- Rust and Cargo
- Python 3.13 selected by pyenv (see `.python-version`)
- FFmpeg, including `ffprobe`
- An Apple Silicon Mac with PyTorch MPS support (required for transcription)
- Qwen3-ASR model weights in `models/Qwen3-ASR-1.7B/`
- Ollama (required only for local-LLM synthesis; see [Synthesize a transcript
  locally](#synthesize-a-transcript-locally))

Install FFmpeg on macOS:

```bash
brew install ffmpeg
```

## Python environment

From the repository root, install the pyenv-selected Python version if needed,
then create and activate a virtual environment and install the project
dependencies:

```bash
pyenv install 3.13
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Downloaded model weights and media files are not tracked by Git.

## Transcribe an audio file directly with Python

Activate `.venv`, then run:

```bash
python scripts/transcriber.py \
  --audio "ZJ5ENlkrFys" \
  --model "models/Qwen3-ASR-1.7B" \
  --language Chinese
```

The `--audio` value is the WAV filename without its extension; the script reads
`waves/ZJ5ENlkrFys.wav` and saves the JSON result to
`texts/ZJ5ENlkrFys.json`. It also writes the JSON to stdout for the Rust
application. Progress, model-loading messages, and the saved-file path go to
stderr. Use `--language auto` to let Qwen detect the language. Run
`python scripts/transcriber.py --help` to see all options.
The transcriber runs Qwen3-ASR on Apple MPS using `float16`, batch size 1, and
up to 4096 generated tokens per audio chunk. Schema-version-2 JSON includes a
`performance` object with model-load and inference times, audio duration and
real-time factor, runtime device/dtype and versions, and inference settings.
Rust-generated JSON also includes FFmpeg preparation and total pipeline times.

To test Qwen inference on Apple MPS with a short WAV, run:

```bash
python scripts/test_mps.py
```

By default this uses `waves/ZJ5ENlkrFys_120s.wav` and the local 1.7B model.
Override them with `--audio` and `--model`. It runs with `float16` and batch
size 1, then reports load time, transcription time, real-time factor, device,
and transcript.

To compare the local Qwen3-ASR 1.7B and 0.6B models on the same WAV using
MPS/float16:

```bash
python scripts/benchmark_qwen_devices.py
```

This loads and runs one model at a time, reports load and inference times
separately, and compares transcript text. It uses batch size 1 and 4096 max
output tokens for both models. Defaults are under `models/`; use
`--model-1.7b` or `--model-0.6b` if your local model directories differ.

## Run through the Rust CLI

With FFmpeg installed and the Python environment activated, pass a local
audios/video file to Rust:

```bash
cargo run -- --input "audios/ZJ5ENlkrFys.webm"
```

You can also pass an authorized YouTube URL directly:

```bash
cargo run -- --input "https://youtu.be/ZJ5ENlkrFys"
```

The CLI converts the full audio stream to a mono, 16 kHz WAV saved under
`waves/`, invokes Qwen3-ASR, and writes `texts/ZJ5ENlkrFys.json` and
`texts/ZJ5ENlkrFys.txt`. The WAV is retained so you can inspect or reuse it.
YouTube URLs are downloaded as audio-only WebM files under `audios/` before
the shared FFmpeg and transcription pipeline runs. Only download content you
are authorized to access.
The CLI defaults to `python`, the local Qwen3-ASR model, and Chinese. Override
these with `--python`, `--model`, or `--language`; use `--output-dir` to change
the transcript directory. Run `cargo run -- --help` for all options.

## Synthesize a transcript locally

Install Ollama and make sure its local service is running. If it is not already
running through the Ollama app, start it in a terminal:

```bash
ollama serve
```

Pull the default synthesis model, or choose another chat-capable Ollama model
and pull its tag:

```bash
ollama pull gemma4:31b
# To choose a different model:
ollama pull <model>
ollama list
```

To download, transcribe, and synthesize a YouTube video in one command, run
this from the repository root:

```bash
cargo run -- pipeline --input "https://youtu.be/ZJ5ENlkrFys"
```

The pipeline downloads the audio, writes the transcript files under `texts/`,
then sends the generated `.txt` transcript to Ollama and saves the article
under `articles/`. It uses the Qwen3-ASR defaults for transcription and the
synthesis defaults described below. Override the ASR model with
`--asr-model`; override the Ollama model with `--synthesis-model`. You can also
use `--output-dir` for transcript files and `--output` for the article path.

To synthesize an existing transcript directly, run:

```bash
cargo run -- synthesize \
  --transcript texts/ZJ5ENlkrFys.txt \
  --domains "Actuarial Science" "Data Science" \
  --source-field "Psychology" \
  --model gemma4:31b
```

The CLI defaults to the `prompts/synthesis_prompt.md` instructions, the
`articles/<transcript-stem>.md` output path, the `Actuarial Science` and
`Data Science` Target Domains, the `Psychology` Source Field, the `gemma4:31b`
model, and the local Ollama endpoint `http://127.0.0.1:11434`. For example,
the command above saves the article to `articles/ZJ5ENlkrFys.md`. Override
these values with
`--prompt`, `--output`, `--domains`, `--source-field`, `--model`, or
`--ollama-url`. Pass multiple domains as space-separated values or a
comma-separated list, for example `--domains "Actuarial Science" "Data Science"`.
The same `--domains` option is available to the `pipeline` command. Synthesis
does not require the Python ASR environment or FFmpeg.

By default, the transcript and prompt are sent to the Ollama service on the
same machine; no cloud LLM API is used. If you override `--ollama-url`, the
request is sent to that endpoint instead. The `prompts/` and `articles/`
directories are ignored by Git, keeping prompt files and generated articles
local unless you explicitly change that configuration.

## Current status

- `scripts/downloader.py` downloads audio-only WebM from supported YouTube
  URLs using `yt-dlp`.
- The Rust CLI uses FFmpeg to normalize local audios/video inputs.
- `scripts/extracter.sh` remains a prototype for manual extraction.
- `src/transcriber/` defines the shared transcription contract and Qwen
  adapter; `scripts/transcriber.py` runs Qwen3-ASR and emits JSON.
- The Rust CLI accepts local media and supported YouTube URLs and writes JSON
  and plain-text transcripts; its `pipeline` command can continue from the
  transcript to a bilingual Markdown article using a local Ollama model.
