import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import yt_dlp


def parse_video_url(original_url: str, *, json_output: bool = False) -> tuple[str, str]:
    parsed_url = urlsplit(original_url)
    if parsed_url.scheme not in {"http", "https"}:
        raise ValueError("Expected an http(s) YouTube URL.")

    hostname = (parsed_url.hostname or "").lower()
    video_id: str | None = None

    if hostname in {"youtu.be", "www.youtu.be"}:
        video_id = parsed_url.path.strip("/").split("/", 1)[0]
    elif hostname in {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}:
        if parsed_url.path == "/watch":
            video_id = dict(
                pair.split("=", 1)
                for pair in parsed_url.query.split("&")
                if "=" in pair
            ).get("v")
        else:
            parts = parsed_url.path.strip("/").split("/")
            if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live"}:
                video_id = parts[1]

    if not video_id or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("URL must contain a valid YouTube video ID.")

    effective_url = f"https://youtu.be/{video_id}"
    message = f"Parsed video URL: {effective_url}, Video ID: {video_id}"
    if json_output:
        print(message, file=sys.stderr)
    else:
        print(message)
    return effective_url, video_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Download a video's audio as WebM.")
    parser.add_argument("url", help="YouTube URL")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "audios",
        help="Directory for downloaded audio",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable result JSON")
    args = parser.parse_args()

    try:
        effective_url, video_id = parse_video_url(args.url, json_output=args.json)
    except ValueError as error:
        parser.error(str(error))

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    options = {
        "format": "bestaudio[ext=webm]",
        "outtmpl": str(output_dir / f"{video_id}.%(ext)s"),
        "noplaylist": True,
        "quiet": args.json,
        "no_warnings": args.json,
        "noprogress": args.json,
    }

    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            downloader.extract_info(effective_url, download=True)
    except yt_dlp.utils.DownloadError as error:
        parser.exit(1, f"Download failed: {error}\n")

    saved_path = output_dir / f"{video_id}.webm"
    if args.json:
        result = json.dumps({
            "video_id": video_id,
            "url": effective_url,
            "path": str(saved_path),
        })
        print(f"VIDEO_TO_TEXT_RESULT:{result}", flush=True)
    else:
        print(f"Saved audio: {saved_path}")
        print(f"Video URL: {effective_url}")
    return 0


if __name__ == "__main__":
    # zsh treats ? as a filename wildcard, so it errors before Python receives the URL. Quote the URL
    raise SystemExit(main())
