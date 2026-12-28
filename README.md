# video-to-text

A local-first Rust application for extracting audio from media and transcribing
Mandarin speech with Qwen3-ASR, and synthesizing bilingual articles from
transcripts with locally served Ollama or LM Studio models, the OpenAI API, or
Google Gemini.
Qwen3-ASR runs through the Python `qwen-asr` package; the Rust CLI orchestrates
that Python component. Transcription remains local; Ollama and LM Studio are
local synthesis providers, while OpenAI and Gemini are optional cloud
providers.

## Prerequisites

- Rust and Cargo
- Python 3.13 selected by pyenv (see `.python-version`)
- FFmpeg, including `ffprobe`
- yt-dlp, a Python package/command line tool to download yt audio/video
  - if 403 error happens, update yt-dlp
- An Apple Silicon Mac with PyTorch MPS support (required for transcription)
- Qwen3-ASR model weights in `models/Qwen3-ASR-1.7B/`
- Ollama (only if using local-LLM synthesis; see
  [Synthesize a transcript](#synthesize-a-transcript))
- LM Studio (only if using LM Studio synthesis; see
  [Use LM Studio for synthesis](#use-lm-studio-for-synthesis))
- An OpenAI API key (only if using OpenAI synthesis; see [Use OpenAI for
  synthesis](#use-openai-for-synthesis))
- A Gemini API key (only if using Gemini synthesis; see [Use Gemini for
  synthesis](#use-gemini-for-synthesis))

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

## Local Models

```bash
hf download Qwen/Qwen3-ASR-1.7B --local-dir ./models/Qwen3-ASR-1.7B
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
stderr.

Use `--language auto` to let Qwen detect the language. Run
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

To transcribe an MP3 into a text file with a timestamp at the start of each
minute, run:

```bash
python scripts/transcribe_mp3.py path/to/audio.mp3
```

Pass a folder to transcribe each `.mp3` file in that folder sequentially:

```bash
python scripts/transcribe_mp3.py path/to/audio-folder
```

By default, each transcript is saved alongside its MP3. Use `--output` with a
folder argument to save all transcripts to a different directory.
Progress is printed to stderr with the current file and segment counts.

The script requires `ffmpeg`, uses the local `models/Qwen3-ASR-1.7B` model by
default, and saves `path/to/audio.txt`. Use `--language Chinese` (or another
supported language) to specify the speech language, `--model` to select a
different model, or `--output` to choose another output path. Transcription
runs locally on Apple MPS.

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

## Synthesize a transcript

Both `synthesize` and `pipeline` default to Gemini with the
`gemini-4-hydrogen` model. Set `GEMINI_API_KEY` before running them; see
[Use Gemini for synthesis](#use-gemini-for-synthesis) for setup. OpenAI still
requires an explicit model. To use Ollama instead, install it and make sure
its local service is running. If it is not already running through the Ollama
app, start it in a terminal:

```bash
ollama serve
```

Pull the Ollama model, or choose another chat-capable Ollama model and pull
its tag:

```bash
ollama pull gemma4:31b
# To choose a different model:
ollama pull <model>
ollama list
```

To transcribe and synthesize an existing local audio or video file, run this
from the repository root:

```bash
cargo run -- pipeline --input "audios/ZJ5ENlkrFys.webm"
```

The pipeline also accepts an authorized YouTube URL and downloads its audio
before transcription:

```bash
cargo run -- pipeline --input "https://youtu.be/ZJ5ENlkrFys"
```

For a local file, the pipeline uses it directly; for a YouTube URL, it first
downloads the audio. It then writes the transcript files under `texts/` and
sends the generated `.txt` transcript to the selected synthesis provider
(Gemini by default), saving the article under
`articles/<audio-id>/<audio-id>-<model>.md`. It uses the input audio's ID
(filename stem) for the folder name and the selected synthesis model in the
filename. The pipeline uses the Qwen3-ASR defaults for
transcription and the synthesis defaults described below. Override the ASR
model with `--asr-model`; use `--provider` and `--synthesis-model` to change
the synthesis provider or model. You can also use `--output-dir` for transcript
files and `--output` for the article path.

To synthesize an existing transcript directly, run:

```bash
cargo run -- synthesize \
  --transcript texts/ZJ5ENlkrFys.txt \
  --domains "Actuarial Science" "Data Science" \
  --source-field "Psychology"
```

The synthesis CLI defaults to the `prompts/synthesis_prompt.md` instructions,
the `articles/<transcript-stem>/<transcript-stem>-<model>.md` output path, the
`Actuarial Science` and `Data Science` Target Domains, the `Psychology` Source
Field, and the Gemini `gemini-4-hydrogen` model. For example, the command above
saves the article to
`articles/ZJ5ENlkrFys/ZJ5ENlkrFys-gemini-4-hydrogen.md`. The transcript stem is
used as the audio ID. Model-name path separators are replaced with hyphens in
the filename. Override these values with
`--prompt`, `--output`, `--domains`, `--source-field`, `--model`, or
`--ollama-url` (when using Ollama) or `--lmstudio-url` (when using LM Studio).
Pass multiple domains as space-separated
values or a comma-separated list, for example
`--domains "Actuarial Science" "Data Science"`. The same `--domains` option is
available to the `pipeline` command. Synthesis does not require the Python ASR
environment or FFmpeg.

When using Ollama, the transcript and prompt are sent to the configured Ollama
endpoint (the default is the local machine). Select it with
`--provider ollama --model gemma4:31b`; if you override `--ollama-url`, the
request is sent to that endpoint instead. The `prompts/` and `articles/`
directories are ignored by Git, keeping prompt files and generated articles
local unless you explicitly change that configuration.

### Use LM Studio for synthesis

LM Studio's native REST API is supported (LM Studio 0.4.0 or newer). Start the
local server from LM Studio's Developer tab and load a chat-capable model. The
default server URL is `http://127.0.0.1:1234`; the model name must match an ID
exposed by that server. The app calls `/api/v1/chat` with streaming and response
storage disabled, and does not enable MCP or plugin integrations.
The model's automatic reasoning mode is used unless overridden; if it returns
reasoning without a final message, try `--lmstudio-reasoning off`. To avoid
truncating long articles, the app requests a 131,072-token (128k) output limit
and a 131,072-token context length by default. Override these with
`--lmstudio-max-output-tokens` and `--lmstudio-context-length`. The loaded model
must support the requested context length, and large contexts may require
substantial memory; lower both values if the model or available hardware cannot
accommodate them.

LM Studio does not require authentication by default. If you enable API
authentication in its server settings, set `LM_API_TOKEN` in the environment
before running the CLI. Keep the token in a trusted secret manager or inject it
through your launcher; do not put it in source control or a command-line
argument. The native API sends the transcript and prompt to the configured
server. See the [LM Studio chat API
docs](https://lmstudio.ai/docs/developer/rest/chat) and
[authentication docs](https://lmstudio.ai/docs/developer/core/authentication).

Synthesize a transcript by selecting `lmstudio` and supplying the loaded model
ID:

```bash
cargo run -- synthesize \
  --provider lmstudio \
  --lmstudio-reasoning off \
  --lmstudio-max-output-tokens 131072 \
  --lmstudio-context-length 131072 \
  --model "qwen4-35b-a3b" \
  --transcript texts/dEWi5196FNk.txt
```

Use the same provider in a transcription-and-synthesis pipeline:

```bash
cargo run -- pipeline \
  --input "audios/ZJ5ENlkrFys.webm" \
  --provider lmstudio \
  --synthesis-model "<model-id>"
```

Override the server base URL with `--lmstudio-url` if it is listening on a
different host or port. Use the base, such as `http://127.0.0.1:1234`, not the
`/api/v1/chat` endpoint path.

### Use OpenAI for synthesis

OpenAI is an alternative synthesis provider; it does not replace or participate
in transcription. When selected, the app sends the transcript and synthesis
prompt to the OpenAI Responses API. This uses your OpenAI API account and may
incur usage charges. Do not select this provider for transcripts or prompts
that you are not permitted or comfortable sending to that service. In the
`pipeline` command, media is still transcribed locally with Qwen3-ASR; the
resulting transcript is then sent to OpenAI for synthesis.

Store the API key in an OS secret manager such as macOS Keychain, and use a
trusted secret manager or launcher to inject it into the process environment
as `OPENAI_API_KEY`. The CLI reads the key from that environment variable; it
does not accept an API key argument or write the key to disk. Avoid putting the
key in source control, a command-line argument, or a committed configuration
file.

For an interactive prompt each time you open a terminal, the included helper
script reads the key without echoing it and exports it into the current shell.
From the repository root in macOS Terminal (zsh), source it:

```zsh
source ./scripts/load_openai_key.sh
```

Use `source` rather than running the script as `./scripts/load_openai_key.sh`:
the script must run in the current shell for its exported variable to be
available to `cargo run`. The script contains no key; the key remains in that
terminal session's environment and is removed when you close the terminal.
Source the script again in a new terminal session.

With the key available in the process environment, synthesize an existing
transcript by selecting OpenAI and supplying an OpenAI model:

- GPT-6.2-Astra

Best when translation quality, nuanced summarization, complex synthesis, and accuracy are top priorities.

```bash
cargo run -- synthesize \
  --provider openai \
  --model "gpt-6.2-astra" \
  --transcript texts/ZJ5ENlkrFys.txt
```

- GPT-6.2-Sol

Starting point for production text-generation applications. Good balance of quality and cost.

```bash
cargo run -- synthesize \
  --provider openai \
  --model "gpt-6.2-sol" \
  --transcript texts/ZJ5ENlkrFys.txt
```

To use OpenAI after local transcription in one command, set the synthesis
provider and its model on the pipeline:

```bash
cargo run -- pipeline \
  --input "https://youtu.be/ZJ5ENlkrFys" \
  --provider openai \
  --synthesis-model "your-openai-model"
```

`--ollama-url` and `--lmstudio-url` apply only to their respective local
providers. Gemini remains the default; OpenAI and LM Studio require an explicit
model. Run
`cargo run -- synthesize --help` or `cargo run -- pipeline --help` for the
complete provider-specific options.

### Use Gemini for synthesis

Gemini is another optional synthesis provider; transcription continues to run
locally with Qwen3-ASR. When selected, the app sends the transcript and
synthesis prompt to Google's Gemini API. API access is subject to your Google
AI Studio project's quotas and billing. Do not select Gemini for transcripts
or prompts that you are not permitted or comfortable sending to Google.

Create a Gemini API key in
[Google AI Studio](https://aistudio.google.com/apikey), then enter it at a
hidden prompt in macOS Terminal (zsh) and export it for the current session:

```zsh
read -s "GEMINI_API_KEY?Gemini API key: "
echo
export GEMINI_API_KEY
```

The key is only available in this terminal session and is not written to a
file by these commands. Avoid placing it in source control, command-line
arguments, or committed configuration. The CLI reads it from the environment
and does not log or persist it. Close the terminal or run `unset GEMINI_API_KEY`
when finished.

Gemini provide free API access to some models:

- `gemini-flash-lite-latest` is most accessible but not most powerful
- `gemini-4-hydrogen` is most powerful among free models but busy

Synthesize a transcript directly by selecting Gemini and supplying a model
available to your Google AI Studio project:

```bash
cargo run -- synthesize \
  --provider gemini \
  --model "gemini-4-hydrogen" \
  --transcript texts/xyYYd0RoANI.txt
```

Gemini is the default provider and model for both commands. To use it after
local transcription in one command:

```bash
cargo run -- pipeline \
  --input "https://youtu.be/ZJ5ENlkrFys"
```

The Gemini API key is sent in an HTTP header, not included in the request URL.
Override the default model with `--model` for `synthesize` or
`--synthesis-model` for `pipeline`.

## Current status

- `scripts/downloader.py` downloads audio-only WebM from supported YouTube
  URLs using `yt-dlp`.
- The Rust CLI uses FFmpeg to normalize local audios/video inputs.
- `scripts/extracter.sh` remains a prototype for manual extraction.
- `src/transcriber/` defines the shared transcription contract and Qwen
  adapter; `scripts/transcriber.py` runs Qwen3-ASR and emits JSON.
- The Rust CLI accepts local media and supported YouTube URLs and writes JSON
  and plain-text transcripts; its `pipeline` command can continue from the
  transcript to a bilingual Markdown article using Ollama, LM Studio, OpenAI,
  or Gemini.
