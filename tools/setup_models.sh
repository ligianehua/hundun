#!/usr/bin/env bash
# 下载本工程用到的离线模型、字体与乐器采样（全部来自 GitHub，可在受限网络环境中运行）。
# 用法：bash tools/setup_models.sh [目标目录，默认 ./.cache]
set -euo pipefail
DST="${1:-./.cache}"; mkdir -p "$DST"/{models/tts,fonts,samples}
cd "$DST"
pip install -q sherpa-onnx soundfile librosa jiwer
# ASR：SenseVoice（中英日韩粤），用于旁白回读质检
[ -d models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 ] || \
  curl -sSL https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2 | tar xj -C models
# TTS：Kokoro v1.1（含中文音色）/ MeloTTS 中英 / ZipVoice 零样本
for n in kokoro-multi-lang-v1_1 vits-melo-tts-zh_en sherpa-onnx-zipvoice-distill-zh-en-emilia; do
  [ -d models/tts/$n ] || curl -sSL https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/$n.tar.bz2 | tar xj -C models/tts
done
# 字体：思源宋体 / 思源黑体 / 霞鹜文楷
[ -d fonts/serif ] || { curl -sSLo f.zip https://github.com/adobe-fonts/source-han-serif/releases/download/2.003R/09_SourceHanSerifSC.zip && unzip -q f.zip -d fonts/serif && rm f.zip; }
[ -d fonts/sans ]  || { curl -sSLo f.zip https://github.com/adobe-fonts/source-han-sans/releases/download/2.005R/09_SourceHanSansSC.zip && unzip -q f.zip -d fonts/sans && rm f.zip; }
[ -f fonts/LXGWWenKai-Regular.ttf ] || curl -sSLo fonts/LXGWWenKai-Regular.ttf https://github.com/lxgw/LxgwWenKai/releases/download/v1.520/LXGWWenKai-Regular.ttf
# 乐器采样：Salamander 三角钢琴（Tone.js）+ tonejs-instruments 弦乐/竖琴/圆号
mkdir -p samples/piano
for n in A0 C1 Ds1 Fs1 A1 C2 Ds2 Fs2 A2 C3 Ds3 Fs3 A3 C4 Ds4 Fs4 A4 C5 Ds5 Fs5 A5 C6 Ds6 Fs6 A6 C7; do
  [ -f samples/piano/$n.mp3 ] || curl -sSfLo samples/piano/$n.mp3 https://raw.githubusercontent.com/Tonejs/audio/master/salamander/$n.mp3
done
for inst in cello contrabass violin harp french-horn; do mkdir -p samples/$inst
  for o in 1 2 3 4 5 6; do for n in C Cs D Ds E F Fs G Gs A As B; do
    [ -f samples/$inst/$n$o.mp3 ] || curl -sSfLo samples/$inst/$n$o.mp3 https://raw.githubusercontent.com/nbrosowsky/tonejs-instruments/master/samples/$inst/$n$o.mp3 2>/dev/null || rm -f samples/$inst/$n$o.mp3
  done; done
done
echo "OK -> $DST"
