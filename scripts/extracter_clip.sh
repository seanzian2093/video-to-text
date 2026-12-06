VIDEO_ID="ZJ5ENlkrFys"
ffmpeg -ss 0 \
  -t 120 \
  -i "audios/$VIDEO_ID.webm" \
  -vn -ac 1 -ar 16000 -c:a pcm_s16le "waves/${VIDEO_ID}_120s.wav"