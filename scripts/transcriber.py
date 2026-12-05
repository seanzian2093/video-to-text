import argparse
import json
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "Qwen3-ASR-1.7B"
AUDIO_FOLDER = PROJECT_ROOT / "waves"
OUTPUT_FOLDER = PROJECT_ROOT / "texts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe audio with Qwen3-ASR.")
    audio_group = parser.add_mutually_exclusive_group(required=True)
    audio_group.add_argument(
        "--audio",
        help="WAV filename in waves/ without its .wav extension",
    )
    audio_group.add_argument(
        "--audio-path",
        type=Path,
        help="Path to a WAV file",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save JSON to texts/ (useful when called by Rust)",
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Local model directory or Hugging Face model ID",
    )
    parser.add_argument(
        "--language",
        default="Chinese",
        help='Speech language (default: Chinese; use "auto" for detection)',
    )
    args = parser.parse_args()

    if args.audio is not None:
        if (
            not args.audio
            or Path(args.audio).name != args.audio
            or "/" in args.audio
            or "\\" in args.audio
            or Path(args.audio).suffix
        ):
            parser.error("provide a WAV filename without its extension (for example: ZJ5ENlkrFys)")
        args.audio_path = AUDIO_FOLDER / f"{args.audio}.wav"
        args.audio_stem = args.audio
    else:
        args.audio_path = args.audio_path.expanduser().resolve()
        args.audio_stem = args.audio_path.stem

    if not args.audio_path.is_file():
        parser.error(f"audio file does not exist: {args.audio_path}")

    return args


def show_elapsed_time(stop_timer: threading.Event, started_at: float) -> None:
    while not stop_timer.wait(1):
        elapsed = time.monotonic() - started_at
        print(
            f"\rTranscribing... {elapsed:.0f}s elapsed",
            end="",
            file=sys.stderr,
            flush=True,
        )


def main() -> int:
    args = parse_args()

    import torch
    from qwen_asr import Qwen3ASRModel

    print(f"Loading model: {args.model}", file=sys.stderr, flush=True)
    model = Qwen3ASRModel.from_pretrained(
        args.model,
        dtype=torch.float32,
        device_map="cpu",
    )

    started_at = time.monotonic()
    stop_timer = threading.Event()
    print("Transcribing... 0s elapsed", end="\r", file=sys.stderr, flush=True)
    timer_thread = threading.Thread(
        target=show_elapsed_time,
        args=(stop_timer, started_at),
        daemon=True,
    )
    timer_thread.start()
    try:
        results = model.transcribe(
            audio=str(args.audio_path),
            language=None if args.language.lower() == "auto" else args.language,
        )
    finally:
        stop_timer.set()
        timer_thread.join()
        elapsed = time.monotonic() - started_at
        print(f"\rTranscription call ended after {elapsed:.1f}s", file=sys.stderr)

    if not results:
        raise RuntimeError("Qwen3-ASR returned no transcription results.")

    transcript = results[0]
    output = {
        "schema_version": 1,
        "audio": str(args.audio_path),
        "model": args.model,
        "language": transcript.language,
        "text": transcript.text,
    }
    json_output = json.dumps(output, ensure_ascii=False, indent=2)
    if not args.no_save:
        OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
        output_path = OUTPUT_FOLDER / f"{args.audio_stem}.json"
        output_path.write_text(f"{json_output}\n", encoding="utf-8")
        print(f"Saved transcript to {output_path}", file=sys.stderr, flush=True)
    sys.stdout.write(json_output)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
