# video-to-text

A repo for extract audio from a video and then transcribe to text

## Prerequisites

### Update `pyenv`

```bash
pyenv update
```

### `ffmpeg` for video processing

```bash
brew install ffmpeg
```

### `lzma` compression

```bash
brew install xz
```

### Rebuild Python with `xz` installed

Check your target Python exact version

```bash
pyenv versions
```

Rebuild

```bash
pyenv install --force 3.13.16
```

### Python Packages

- `yt-dlp` for downloading yt video
- `huggingfac_hub` for downloading speech regconition model from hugging face
- `torch` and `qwen_asr` for **qwen-asr** model reference
