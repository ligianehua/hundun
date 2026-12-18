#!/usr/bin/env bash
# 一键出片：时间线 → 配乐/音效/混音 → 逐帧合成 → 封装母带
#
#   bash film/render.sh                    # 用 assets/plates 里的画面素材
#   bash film/render.sh /path/to/plates    # 用另一批素材（同名 mp4/mov/jpg 优先，缺的沿用 assets/plates）
#                                          # 例如 Astra 重拍的片子；先自动检查一遍，输出另存为 *_<文件夹名>.mp4，不覆盖原成片
#
# 依赖：python3（numpy scipy soundfile opencv-python-headless pillow pyloudnorm）、ffmpeg
# 字体/采样/ASR 模型：先跑 tools/setup_models.sh（下载到 .cache/）
set -euo pipefail
cd "$(dirname "$0")/.."
PLATES="${1:-}"
export HUNDUN_FONTS="${HUNDUN_FONTS:-$PWD/.cache/fonts}"
mkdir -p build
TAG=""
if [ -n "$PLATES" ]; then
  [ -d "$PLATES" ] || { echo "素材文件夹不存在：$PLATES"; exit 1; }
  PLATES="$(cd "$PLATES" && pwd)"
  TAG="_$(basename "$PLATES")"
  echo "== 0/4 检查素材文件夹 $PLATES"
  python3 film/astra.py --check "$PLATES" --fix || true
fi

echo "== 1/4 时间线自检"
python3 film/timeline.py build/timeline.json

echo "== 2/4 配乐 + 音效 + 旁白混音（约 45 s）"
python3 film/score.py

echo "== 3/4 逐帧合成 2808 帧（4 进程，约 10–15 min）"
if [ -n "$PLATES" ]; then
  python3 film/compose.py --plates "$PLATES" --workers 4
else
  python3 film/compose.py --workers 4
fi

echo "== 4/4 封装"
mkdir -p release
# 高码母带（约 210 MB，留在 build/ 自用）
ffmpeg -loglevel error -y -i build/video.mp4 -i build/audio/mix.wav -map 0:v -map 1:a \
  -c:v libx264 -preset slow -crf 16 -maxrate 14M -bufsize 28M -pix_fmt yuv420p -profile:v high -level 4.1 \
  -tune film -x264-params "aq-mode=3" -c:a aac -b:a 256k -ar 48000 -movflags +faststart -shortest \
  "build/混沌·人类的追问${TAG}_master.mp4"
# 发布版（两遍编码 6 Mbps，约 91 MB，各平台都能直接上传）
OUT="release/混沌·人类的追问_1080p${TAG}.mp4"
ffmpeg -loglevel error -y -i build/video.mp4 -c:v libx264 -preset slow -b:v 6000k -pass 1 -passlogfile build/x264pass \
  -tune film -x264-params "aq-mode=3" -an -f null /dev/null
ffmpeg -loglevel error -y -i build/video.mp4 -i build/audio/mix.wav -map 0:v -map 1:a \
  -c:v libx264 -preset slow -b:v 6000k -maxrate 12M -bufsize 24M -pass 2 -passlogfile build/x264pass \
  -pix_fmt yuv420p -profile:v high -level 4.1 -tune film -x264-params "aq-mode=3" \
  -c:a aac -b:a 192k -ar 48000 -movflags +faststart -shortest "$OUT"
ffmpeg -loglevel error -y -ss 21.42 -i "$OUT" -frames:v 1 -q:v 2 "release/cover${TAG}.jpg"         # 钩子帧
ffmpeg -loglevel error -y -ss 112.6 -i "$OUT" -frames:v 1 -q:v 2 "release/cover_title${TAG}.jpg"   # 片名帧
echo "→ $OUT"
python3 film/qc_audio.py --mix build/audio/mix.wav || true
