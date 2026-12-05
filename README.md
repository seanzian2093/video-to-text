# video-to-text

A local-first Rust application for extracting audio from media and transcribing
Mandarin speech with Qwen3-ASR. The model currently runs through the Python
`qwen-asr` package; the Rust CLI will orchestrate that Python component.

## Prerequisites

- Rust and Cargo
- Python 3.13 selected by pyenv (see `.python-version`)
- FFmpeg, including `ffprobe`
- Qwen3-ASR model weights in `models/Qwen3-ASR-1.7B/`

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

## Transcribe an audio file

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

## Run through the Rust CLI

With the Python environment activated, run the same transcription through
Rust:

```bash
cargo run -- --audio ZJ5ENlkrFys
```

The CLI defaults to `python`, the local Qwen3-ASR model, and Chinese. Override
them with `--python`, `--model`, or `--language` if needed. The input must
already be a normalized WAV under `waves/`; media decoding and conversion are
planned for a later step.

## Current status

- `scripts/downloader.py` downloads audio-only WebM from supported YouTube
  short URLs using `yt-dlp`.
- `scripts/extracter.sh` is a prototype and needs repair before relying on it;
  use an existing mono, 16 kHz WAV for the transcriber for now.
- `scripts/transcriber.py` runs Qwen3-ASR and emits JSON.
- The Rust CLI can invoke the Python transcriber; media decoding and
  full media-to-transcript orchestration are still in development.
