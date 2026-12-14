import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "Qwen3-ASR-1.7B"
SEGMENT_SECONDS = 60
SAMPLE_RATE = 16000
MAX_NEW_TOKENS = 4096


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe an MP3 into text with a timestamp for each minute."
    )
    parser.add_argument("audio", type=Path, help="Path to an MP3 file")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output text path (defaults to the MP3 path with a .txt extension)",
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Local model directory or Hugging Face model ID",
    )
    parser.add_argument(
        "--language",
        default="auto",
        help='Speech language (default: auto; e.g. "Chinese" or "English")',
    )
    args = parser.parse_args()
    args.audio = args.audio.expanduser().resolve()
    if not args.audio.is_file():
        parser.error(f"audio file does not exist: {args.audio}")
    if args.audio.suffix.lower() != ".mp3":
        parser.error("audio file must have an .mp3 extension")
    args.output = (
        args.output.expanduser().resolve()
        if args.output
        else args.audio.with_suffix(".txt")
    )
    return args


def format_timestamp(seconds: int) -> str:
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def split_audio(audio_path: Path, output_dir: Path) -> list[Path]:
    segment_pattern = output_dir / "segment-%05d.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            "-f",
            "segment",
            "-segment_time",
            str(SEGMENT_SECONDS),
            "-reset_timestamps",
            "1",
            str(segment_pattern),
        ],
        check=True,
    )
    segments = sorted(output_dir.glob("segment-*.wav"))
    if not segments:
        raise RuntimeError(f"ffmpeg produced no audio segments for {audio_path}")
    return segments


def main() -> int:
    args = parse_args()
    with tempfile.TemporaryDirectory(prefix="mp3-transcription-") as temp_dir:
        segments = split_audio(args.audio, Path(temp_dir))

        import torch
        from qwen_asr import Qwen3ASRModel

        if not torch.backends.mps.is_available():
            raise RuntimeError(
                "Apple MPS is unavailable; this transcriber requires an "
                "MPS-enabled PyTorch environment."
            )

        print(f"Loading model on MPS with float16: {args.model}", file=sys.stderr)
        model = Qwen3ASRModel.from_pretrained(
            args.model,
            dtype=torch.float16,
            device_map="mps",
            max_new_tokens=MAX_NEW_TOKENS,
            max_inference_batch_size=1,
        )

        transcript_lines = []
        language = None if args.language.lower() == "auto" else args.language
        for index, segment in enumerate(segments):
            timestamp = format_timestamp(index * SEGMENT_SECONDS)
            print(f"Transcribing segment {timestamp}", file=sys.stderr)
            results = model.transcribe(audio=str(segment), language=language)
            if not results:
                raise RuntimeError(f"Qwen3-ASR returned no result for {segment.name}")
            transcript_lines.extend((f"[{timestamp}]", results[0].text.strip(), ""))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(transcript_lines).rstrip() + "\n", encoding="utf-8")
    print(f"Saved timestamped transcript to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
