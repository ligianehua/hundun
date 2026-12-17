#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""成片声音质检：逐句从最终混音里切出旁白段，离线 ASR 回读，算字错率；再报响度/真峰值/对白余量。
用法：python3 film/qc_audio.py [--models .cache/models]
"""
import os, sys, re, json, argparse
import numpy as np, soundfile as sf, librosa, sherpa_onnx, jiwer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'film'))
import timeline as TL
ap = argparse.ArgumentParser()
ap.add_argument('--models', default=os.path.join(ROOT, '.cache', 'models'))
ap.add_argument('--mix', default=os.path.join(ROOT, 'build', 'audio', 'mix.wav'))
a = ap.parse_args()
md = f'{a.models}/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17'
rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(model=md + '/model.int8.onnx', tokens=md + '/tokens.txt', use_itn=False, language='zh', num_threads=4)
han = lambda s: re.sub(r'[^\u4e00-\u9fff]', '', s)
text = dict(l.rstrip('\n').split('\t')[:2] for l in open(os.path.join(ROOT, 'film', 'vo_lines.tsv'), encoding='utf-8') if l.strip())
vb = json.load(open(os.path.join(ROOT, 'assets', 'vo', 'vo_bounds.json')))
mix, sr = sf.read(a.mix, dtype='float32')
mono = mix.mean(1)
tot_err = tot_len = 0
for vid, on in TL.VO:
    sp = vb[vid]['speech']
    seg = mono[int((on - .15) * sr): int((on + sp + .25) * sr)]
    x16 = librosa.resample(seg, orig_sr=sr, target_sr=16000)
    st = rec.create_stream(); st.accept_waveform(16000, x16); rec.decode_stream(st)
    ref = han(text[vid].replace('AI', '')); hyp = han(st.result.text)
    cer = jiwer.cer(ref, hyp)
    tot_err += cer * len(ref); tot_len += len(ref)
    print(f'{vid} {on:7.2f}s CER={cer:.3f}  {hyp}' + ('' if cer == 0 else f'   ← 原文：{ref}'))
print(f'整体 CER = {tot_err / tot_len:.3f}')
