import argparse
import gc
import time
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO = PROJECT_ROOT / "waves" / "ZJ5ENlkrFys_120s.wav"
DEFAULT_MODEL_1_7B = PROJECT_ROOT / "models" / "Qwen3-ASR-1.7B"
DEFAULT_MODEL_0_6B = PROJECT_ROOT / "models" / "Qwen3-ASR-0.6B"
MAX_NEW_TOKENS = 4096
MAX_INFERENCE_BATCH_SIZE = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Qwen3-ASR 1.7B and 0.6B on Apple MPS."
    )
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument(
        "--model-1.7b",
        dest="model_1_7b",
        default=str(DEFAULT_MODEL_1_7B),
    )
    parser.add_argument(
        "--model-0.6b",
        dest="model_0_6b",
        default=str(DEFAULT_MODEL_0_6B),
    )
    parser.add_argument("--language", default="Chinese")
    return parser.parse_args()


def audio_duration_seconds(audio_path: Path) -> float:
    with wave.open(str(audio_path), "rb") as audio_file:
        return audio_file.getnframes() / audio_file.getframerate()


def run_model(torch, qwen_model_type, name: str, model_path: str, args, audio_path: Path):
    print(f"\n=== {name} ===", flush=True)
    print(f"Loading {model_path} on MPS with float16...", flush=True)

    load_started = time.monotonic()
    model = qwen_model_type.from_pretrained(
        model_path,
        dtype=torch.float16,
        device_map="mps",
        max_new_tokens=MAX_NEW_TOKENS,
        max_inference_batch_size=MAX_INFERENCE_BATCH_SIZE,
    )
    torch.mps.synchronize()
    load_seconds = time.monotonic() - load_started

    actual_device = str(model.device)
    if "mps" not in actual_device.lower():
        raise RuntimeError(
            f"{name} was expected on MPS, but the model reports {actual_device!r}."
        )
    if model.dtype != torch.float16:
        raise RuntimeError(
            f"{name} was expected to use float16, but reports {model.dtype!r}."
        )

    print(
        f"Loaded in {load_seconds:.1f}s "
        f"(device={actual_device}, dtype={model.dtype})",
        flush=True,
    )
    print("Transcribing...", flush=True)
    torch.mps.synchronize()
    inference_started = time.monotonic()
    results = model.transcribe(
        audio=str(audio_path),
        language=None if args.language.lower() == "auto" else args.language,
    )
    torch.mps.synchronize()
    inference_seconds = time.monotonic() - inference_started

    if not results:
        raise RuntimeError(f"{name} returned no transcription results.")

    result = {
        "name": name,
        "model": model_path,
        "device": actual_device,
        "dtype": str(model.dtype),
        "load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "language": results[0].language,
        "text": results[0].text,
    }

    del results
    del model
    gc.collect()
    torch.mps.empty_cache()

    return result


def main() -> int:
    args = parse_args()
    audio_path = args.audio.expanduser().resolve()
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

    import torch
    from qwen_asr import Qwen3ASRModel

    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable; this comparison requires MPS.")

    duration = audio_duration_seconds(audio_path)
    print(f"Audio: {audio_path} ({duration:.1f}s)")
    print(f"PyTorch: {torch.__version__}")
    print(
        f"Shared settings: MPS, float16, max_new_tokens={MAX_NEW_TOKENS}, "
        f"batch_size={MAX_INFERENCE_BATCH_SIZE}, language={args.language}"
    )

    results = [
        run_model(
            torch,
            Qwen3ASRModel,
            "Qwen3-ASR-1.7B",
            args.model_1_7b,
            args,
            audio_path,
        ),
        run_model(
            torch,
            Qwen3ASRModel,
            "Qwen3-ASR-0.6B",
            args.model_0_6b,
            args,
            audio_path,
        ),
    ]

    print("\n=== Results ===")
    for result in results:
        real_time_factor = result["inference_seconds"] / duration
        print(
            f'{result["name"]}: load={result["load_seconds"]:.1f}s, '
            f'inference={result["inference_seconds"]:.1f}s, '
            f'RTF={real_time_factor:.3f}x, '
            f'device={result["device"]}, dtype={result["dtype"]}, '
            f'text_chars={len(result["text"])}'
        )

    large_model_seconds = results[0]["inference_seconds"]
    small_model_seconds = results[1]["inference_seconds"]
    print(
        "\n0.6B inference speedup over 1.7B: "
        f"{large_model_seconds / small_model_seconds:.2f}x"
    )
    print(
        "Transcript comparison: "
        f'{"identical" if results[0]["text"] == results[1]["text"] else "DIFFERS"}'
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
