"""旁白质检：离线 ASR 回读 + 字错率 + 音高统计。
用法：python tools/asr_check.py "参考文本" "out/vo/*.wav" [--cache .cache]
"""
import sys, glob, re, argparse, numpy as np, soundfile as sf, librosa, sherpa_onnx, jiwer
ap=argparse.ArgumentParser(); ap.add_argument('ref'); ap.add_argument('pattern'); ap.add_argument('--cache',default='.cache')
a=ap.parse_args()
m=f'{a.cache}/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17'
rec=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=m+'/model.int8.onnx',tokens=m+'/tokens.txt',use_itn=False,language='zh',num_threads=4)
han=lambda s:re.sub(r'[^\u4e00-\u9fff]','',s)
ref=han(a.ref)
for f in sorted(glob.glob(a.pattern)):
    x,sr=sf.read(f,dtype='float32'); x=x.mean(1) if x.ndim>1 else x
    x16=librosa.resample(x,orig_sr=sr,target_sr=16000)
    st=rec.create_stream(); st.accept_waveform(16000,x16); rec.decode_stream(st); hyp=han(st.result.text)
    f0,_,_=librosa.pyin(x16,fmin=60,fmax=400,sr=16000,frame_length=1024); f0=f0[~np.isnan(f0)]
    sd=(12*np.log2(f0/np.median(f0))).std() if len(f0) else 0
    print(f'{f}: {len(x)/sr:5.2f}s  {len(ref)/(len(x)/sr):4.2f}字/秒  F0中位={np.median(f0) if len(f0) else 0:5.1f}Hz  音高起伏={sd:4.2f}半音  CER={jiwer.cer(ref,hyp):.3f}  回读={hyp}')
