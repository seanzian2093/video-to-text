import sys
import threading
import time
from pathlib import Path

import torch
from qwen_asr import Qwen3ASRModel

audio_path = Path("./waves/ZJ5ENlkrFys.wav")
model = Qwen3ASRModel.from_pretrained(
    "models/Qwen3-ASR-1.7B",  # Adjust if your downloaded model is elsewhere or is 1.7B
    dtype=torch.float32,
    device_map="cpu",
)

started_at = time.monotonic()
stop_timer = threading.Event()


def show_elapsed_time() -> None:
    while not stop_timer.wait(1):
        elapsed = time.monotonic() - started_at
        print(
            f"\rTranscribing... {elapsed:.0f}s elapsed",
            end="",
            file=sys.stderr,
            flush=True,
        )


print("Transcribing... 0s elapsed", end="\r", file=sys.stderr, flush=True)
timer_thread = threading.Thread(target=show_elapsed_time, daemon=True)
timer_thread.start()
try:
    result = model.transcribe(
        audio=str(audio_path),
        language="Chinese",
    )
finally:
    stop_timer.set()
    timer_thread.join()
    elapsed = time.monotonic() - started_at
    print(f"\rTranscription call ended after {elapsed:.1f}s", file=sys.stderr)

print(result[0].language)
print(result[0].text)

texts_dir = Path(__file__).resolve().parents[1] / "texts"
texts_dir.mkdir(parents=True, exist_ok=True)
transcript_path = texts_dir / f"{audio_path.stem}.txt"
transcript_path.write_text(result[0].text + "\n", encoding="utf-8")
print(f"Saved transcript to {transcript_path}")