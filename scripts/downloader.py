import argparse
import re
from pathlib import Path
from urllib.parse import urlsplit

import yt_dlp


def parse_video_url(original_url: str) -> tuple[str, str]:
    parsed_url = urlsplit(original_url)
    # Example: urlsplit("https://youtu.be/jHHpEEm4w1M?si=abc") returns
    # SplitResult(scheme="https", netloc="youtu.be", path="/jHHpEEm4w1M", query="si=abc", fragment="")
    if parsed_url.scheme not in {"http", "https"} or parsed_url.hostname not in {
        "youtu.be",
        "www.youtu.be",
    }:
        raise ValueError("Expected an http(s) youtu.be URL.")

    video_id = parsed_url.path.strip("/")
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("URL must contain a valid YouTube video ID.")

    effective_url = f"https://youtu.be/{video_id}"
    print(f"Parsed video URL: {effective_url}, Video ID: {video_id}")
    return effective_url, video_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Download a video's audio as WebM.")
    parser.add_argument("url", help="YouTube short URL (youtu.be)")
    args = parser.parse_args()

    try:
        effective_url, video_id = parse_video_url(args.url)
    except ValueError as error:
        parser.error(str(error))

    output_dir = Path(__file__).resolve().parents[1] / "audios"
    output_dir.mkdir(parents=True, exist_ok=True)

    options = {
        "format": "bestaudio[ext=webm]",
        "outtmpl": str(output_dir / f"{video_id}.%(ext)s"),
        "noplaylist": True,
    }

    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            downloader.extract_info(effective_url, download=True)
    except yt_dlp.utils.DownloadError as error:
        parser.exit(1, f"Download failed: {error}\n")

    print(f"Saved audio: {output_dir / f'{video_id}.webm'}")
    print(f"Video URL: {effective_url}")
    return 0


if __name__ == "__main__":
    # zsh treats ? as a filename wildcard, so it errors before Python receives the URL. Quote the URL
    raise SystemExit(main())
