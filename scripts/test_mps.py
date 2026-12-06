import argparse
import time
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO = PROJECT_ROOT / "waves" / "ZJ5ENlkrFys_120s.wav"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "Qwen3-ASR-1.7B"
MAX_NEW_TOKENS = 4096


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Qwen3-ASR inference on Apple's MPS device."
    )
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--language", default="Chinese")
    return parser.parse_args()


def audio_duration_seconds(audio_path: Path) -> float:
    with wave.open(str(audio_path), "rb") as audio_file:
        return audio_file.getnframes() / audio_file.getframerate()


def main() -> int:
    args = parse_args()
    audio_path = args.audio.expanduser().resolve()

    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

    import torch
    from qwen_asr import Qwen3ASRModel

    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "Apple MPS is unavailable in this PyTorch/macOS environment."
        )

    duration = audio_duration_seconds(audio_path)
    print(f"Audio: {audio_path} ({duration:.1f} seconds)")
    print(f"Loading {args.model} on MPS with float16...")

    load_started = time.monotonic()
    model = Qwen3ASRModel.from_pretrained(
        args.model,
        dtype=torch.float16,
        device_map="mps",
        max_new_tokens=MAX_NEW_TOKENS,
        max_inference_batch_size=1,
    )
    torch.mps.synchronize()
    load_seconds = time.monotonic() - load_started

    actual_device = str(model.device)
    if "mps" not in actual_device.lower():
        raise RuntimeError(
            f"Expected the model on MPS, but it reports device {actual_device!r}."
        )

    print(f"Model loaded in {load_seconds:.1f}s (device={actual_device})")
    print("Transcribing...")

    torch.mps.synchronize()
    transcription_started = time.monotonic()
    results = model.transcribe(
        audio=str(audio_path),
        language=None if args.language.lower() == "auto" else args.language,
    )
    torch.mps.synchronize()
    transcription_seconds = time.monotonic() - transcription_started

    if not results:
        raise RuntimeError("Qwen3-ASR returned no transcription results.")

    print(f"Transcription finished in {transcription_seconds:.1f}s")
    print(f"Real-time factor: {transcription_seconds / duration:.2f}x")
    print(f"Language: {results[0].language}")
    print(f"Transcript:\n{results[0].text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
