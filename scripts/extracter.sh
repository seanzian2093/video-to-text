VIDEO_ID="ZJ5ENlkrFys"
ffmpeg -ss 0 \
  -i "audios/$VIDEO_ID.webm" \
  -vn -ac 1 -ar 16000 -c:a pcm_s16le "waves/$VIDEO_ID.wav"