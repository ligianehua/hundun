#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
《混沌·人类的追问》配乐 + 音效 + 旁白混音 + 母带。全部用代码生成，每次结果一样。

  python3 film/score.py            → build/audio/mix.wav（成片用）+ 三条分轨 stem_*.wav

作曲思路（72 BPM，D 小调 → D 大调）：
  · “追问动机”：钢琴 D–F–G，停在 G 上不解决（问题悬着）。
  · 蝴蝶起飞（105.0 s）时第一次解决成 D–F#–A（找到方向）；
    片尾再回到 D–F–G（新的问题又开始了）。
  · 13.33 s、33.33 s 是两次“全场静默”；50.0 s 破茧是全片最重的一拍。
  · 12 幅画每半小节切一刀，切点全部落在第 1、3 拍，低鼓跟切点走。
  · 79.17 s 属和弦戛然而止 → 80.0 s 落到降 B 大调（阻碍终止：温暖、意外）。

采样：Salamander Grand Piano（CC-BY 3.0, Alexander Holm）
      tonejs-instruments（CC-BY 3.0, Nicholaus Brosowsky）：cello / contrabass / violin / harp / french-horn
"""
import os, re, sys, json, glob, functools
import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'film'))
import timeline as TL

SR = 48000
DUR = TL.DUR
N = int((DUR + 1.0) * SR)
BEAT, BAR = TL.BEAT, TL.BAR
C = TL.CUE
OUT = os.path.join(ROOT, 'build', 'audio')
rng = np.random.default_rng(20270101)


def B(bar, beat=1.0):
    return TL.bar(bar, beat)


def S(t):
    return int(round(t * SR))


NOTE = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def m(name):
    """'D4' / 'F#5' / 'Bb1' → MIDI"""
    mm = re.match(r'([A-G])([#b]?)(-?\d)$', name)
    return 12 * (int(mm.group(3)) + 1) + NOTE[mm.group(1)] + {'#': 1, 'b': -1, '': 0}[mm.group(2)]


def ms(names):
    return [m(x) for x in names.split()]


def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


# ----------------------------------------------------------------------------- 总线
BUSES = ['pno', 'str', 'lo', 'brs', 'hrp', 'syn', 'perc', 'sub', 'glass', 'sfx', 'amb', 'dream']
BUS = {k: np.zeros((N, 2), np.float32) for k in BUSES}
# 混响发送量：(hall, cathedral, room)
SEND = dict(pno=(.28, .10, 0), str=(.30, .12, 0), lo=(.12, .04, 0), brs=(.35, .18, 0), hrp=(.30, .15, 0),
            syn=(.22, .10, 0), perc=(.18, .04, .10), sub=(0, 0, 0), glass=(.20, .45, 0), sfx=(.05, .05, .18),
            amb=(0, 0, 0), dream=(.15, .55, 0))
MUSIC = ['pno', 'str', 'lo', 'brs', 'hrp', 'syn', 'perc', 'sub', 'glass', 'dream']
FX = ['sfx', 'amb']


def pan2(p):
    a = (p + 1) * np.pi / 4
    return np.array([np.cos(a), np.sin(a)], np.float32) * np.sqrt(2)


def place(bus, y, t, pan=0.0, gain=1.0):
    if y.ndim == 1:
        y = y[:, None] * pan2(pan)[None, :]
    elif pan:
        y = y * pan2(pan)[None, :]
    i = S(t)
    if i < 0:
        y = y[-i:]
        i = 0
    if i >= N:
        return
    j = min(N, i + len(y))
    BUS[bus][i:j] += (y[:j - i] * gain).astype(np.float32)


def fade_env(n, att, rel_n, curve=2.0):
    env = np.ones(n, np.float32)
    na = max(1, min(n, int(att * SR)))
    env[:na] = np.sin(np.linspace(0, np.pi / 2, na)) ** curve
    if rel_n > 0:
        env[n - rel_n:] *= np.cos(np.linspace(0, np.pi / 2, rel_n)) ** 2
    return env


def lowpass(y, fc, order=2):
    fc = min(fc, SR * 0.45)
    return signal.sosfilt(signal.butter(order, fc, fs=SR, output='sos'), y, axis=0)


def highpass(y, fc, order=2):
    return signal.sosfilt(signal.butter(order, fc, 'high', fs=SR, output='sos'), y, axis=0)


def _biquad(x, b, a):
    return signal.lfilter(np.array(b) / a[0], np.array(a) / a[0], x, axis=0)


def peq(x, f0, g_db, q=1.0):
    """RBJ 峰值均衡"""
    A = 10 ** (g_db / 40)
    w = 2 * np.pi * f0 / SR
    al = np.sin(w) / (2 * q)
    return _biquad(x, [1 + al * A, -2 * np.cos(w), 1 - al * A], [1 + al / A, -2 * np.cos(w), 1 - al / A])


def shelf(x, f0, g_db, high=True, s=.8):
    """RBJ 搁架均衡"""
    A = 10 ** (g_db / 40)
    w = 2 * np.pi * f0 / SR
    al = np.sin(w) / 2 * np.sqrt((A + 1 / A) * (1 / s - 1) + 2)
    c = np.cos(w)
    k = 2 * np.sqrt(A) * al
    if high:
        b = [A * ((A + 1) + (A - 1) * c + k), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - k)]
        a = [(A + 1) - (A - 1) * c + k, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - k]
    else:
        b = [A * ((A + 1) - (A - 1) * c + k), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - k)]
        a = [(A + 1) + (A - 1) * c + k, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - k]
    return _biquad(x, b, a)


def bandpass(y, lo, hi, order=2):
    return signal.sosfilt(signal.butter(order, [lo, min(hi, SR * 0.45)], 'band', fs=SR, output='sos'), y, axis=0)


# ----------------------------------------------------------------------------- 采样乐器
SDIR = os.path.join(ROOT, 'assets', 'samples')
SNAME = dict(Cs=1, Ds=3, Fs=6, Gs=8, As=10, C=0, D=2, E=4, F=5, G=7, A=9, B=11)


@functools.lru_cache(None)
def lib(inst):
    out = {}
    for f in glob.glob(f'{SDIR}/{inst}/*.mp3'):
        nm = os.path.basename(f)[:-4]
        mm = re.match(r'([A-G]s?)(\d)$', nm)
        midi = 12 * (int(mm.group(2)) + 1) + SNAME[mm.group(1)]
        x, sr = sf.read(f, dtype='float32', always_2d=True)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, 1)
        if sr != SR:
            g = np.gcd(SR, sr)
            x = signal.resample_poly(x, SR // g, sr // g, axis=0).astype(np.float32)
        env = np.abs(x).max(1)
        i0 = int(np.argmax(env > env.max() * 0.03))
        x = x[max(0, i0 - 64):]
        x /= np.abs(x).max() + 1e-9
        out[midi] = x
    return out


def extend(x, need):
    """短采样（大提琴）用等功率交叉淡化循环延长。"""
    L = len(x)
    a, b = int(L * .30), int(L * .80)
    xf = int(min(.25 * SR, (b - a) // 3))
    out = np.zeros((need + L, 2), np.float32)
    wo = np.cos(np.linspace(0, np.pi / 2, xf))[:, None]
    wi = np.sin(np.linspace(0, np.pi / 2, xf))[:, None]
    first = x[:b].copy()
    first[-xf:] *= wo
    out[:b] += first
    p = b - xf
    k = 0
    while p < need:
        a2 = a + int(rng.integers(0, max(1, (b - a) // 6)))
        seg = x[a2:b].copy()
        seg[:xf] *= wi
        seg[-xf:] *= wo
        out[p:p + len(seg)] += seg
        p += len(seg) - xf
        k += 1
    return out[:need]


def note(bus, inst, midi, t, dur, vel=.6, att=.004, rel=.6, pan=0.0, bright=None, cents=0.0, cut=None):
    L = lib(inst)
    keys = np.array(sorted(L))
    k = int(keys[np.argmin(np.abs(keys - midi))])
    x = L[k]
    r = 2 ** ((midi - k + cents / 100) / 12)
    if cut is not None:                       # 硬切：在 cut 时刻前 10 ms 淡出
        dur = min(dur, cut - t - 0.012)
        rel = 0.010
        if dur <= 0:
            return
    n_out = int((dur + rel) * SR)
    need = int(n_out * r) + 4
    if need > len(x):
        x = extend(x, need)
    pos = np.arange(n_out) * r
    idx = np.arange(len(x))
    y = np.stack([np.interp(pos, idx, x[:, c]) for c in range(2)], 1).astype(np.float32)
    env = fade_env(n_out, att, int(rel * SR))
    y *= env[:, None]
    if bright is None:
        bright = 1500 + 14000 * vel ** 2
    if bright < 16000:
        y = lowpass(y, bright)
    place(bus, y, t, pan, vel ** 1.6)


def string_note(midi, t, dur, vel=.4, att=1.5, rel=1.5, pan=0.0, bright=None, ens=True, cut=None, bus='str'):
    inst = 'contrabass' if midi < 40 else ('cello' if midi < 55 else 'violin')
    if ens:   # 合奏：两把错开 7 音分、左右分开
        note(bus, inst, midi, t, dur, vel * .8, att, rel, pan - .25, bright, cents=-7, cut=cut)
        note(bus, inst, midi, t + .018, dur, vel * .8, att, rel, pan + .25, bright, cents=+7, cut=cut)
    else:
        note(bus, inst, midi, t, dur, vel, att, rel, pan, bright, cut=cut)


def chord_strings(names, t, dur, vel=.35, att=1.8, rel=2.0, bright=None, cut=None):
    ns = ms(names)
    for i, mi in enumerate(ns):
        p = -0.6 + 1.2 * i / max(1, len(ns) - 1)
        string_note(mi, t, dur, vel, att, rel, p, bright, cut=cut, bus='lo' if mi < 50 else 'str')


def piano(names, t, dur=2.0, vel=.5, pan=0.0, rel=1.2, cut=None, bus='pno'):
    for i, mi in enumerate(ms(names)):
        note(bus, 'piano', mi, t + i * 0.004, dur, vel, .002, rel, pan + (mi - 62) / 60, cut=cut)


def harp(names, t, vel=.45, step=0.0, dur=3.0, pan=0.0):
    for i, mi in enumerate(ms(names)):
        note('hrp', 'harp', mi, t + i * step, dur, vel, .001, 1.5, pan + (mi - 62) / 50)


def horn(names, t, dur, vel=.5, att=.6, rel=1.5, pan=0.1):
    for mi in ms(names):
        note('brs', 'french-horn', mi, t, dur, vel, att, rel, pan)


# ----------------------------------------------------------------------------- 合成器
def tt(n):
    return np.arange(n) / SR


def pluck(midi, t, vel=.5, dur=.45, nh=10, decay=5.0, bright=1.0, pan=0.0, bus='syn'):
    f = hz(midi)
    n = int((dur + .25) * SR)
    x = tt(n)
    y = np.zeros(n)
    for k in range(1, nh + 1):
        if f * k > 15000:
            break
        y += np.sin(2 * np.pi * f * k * x + rng.uniform(0, 6.28)) * np.exp(-x * decay * (1 + (k - 1) * .5 / bright)) / k ** 1.2
    y *= 1 - np.exp(-x / .0015)
    y *= fade_env(n, .0, int(.2 * SR))
    place(bus, y.astype(np.float32) * .35, t, pan, vel ** 1.4)


def supersaw(midis, t0, t1, fc0, fc1, vel=.2, att=1.5, rel=1.5, bus='syn', detune=12, cut=None):
    if cut is not None:
        t1 = min(t1, cut - .012)
        rel = .01
    n = int((t1 - t0 + rel) * SR)
    x = tt(n)
    out = np.zeros((n, 2))
    for mi in midis:
        for c in range(2):
            for d in (-detune, 0, detune):
                f = hz(mi) * 2 ** ((d + (5 if c else -5)) / 1200)
                ph = (f * x + rng.uniform()) % 1.0
                out[:, c] += 2 * ph - 1
    out /= max(1, len(midis)) * 3
    # 随时间打开的低通：分 64 段做
    fc = np.geomspace(fc0, fc1, n)
    seg = max(1, n // 64)
    y = np.zeros_like(out)
    zi = None
    sos = None
    for i in range(0, n, seg):
        sos = signal.butter(2, min(fc[i], SR * .45), fs=SR, output='sos')
        if zi is None:
            zi = np.zeros((sos.shape[0], 2, 2))
        y[i:i + seg], zi = signal.sosfilt(sos, out[i:i + seg], axis=0, zi=zi)
    y *= fade_env(n, att, int(rel * SR))[:, None]
    place(bus, y.astype(np.float32), t0, 0, vel)


def sine_tone(f, t, dur, vel=.2, att=.01, rel=1.0, trem=0.0, tremf=5.0, pan=0.0, bus='glass', cut=None):
    if cut is not None:
        dur = min(dur, cut - t - .012)
        rel = .01
    n = int((dur + rel) * SR)
    x = tt(n)
    y = np.sin(2 * np.pi * f * x + rng.uniform(0, 6.28))
    if trem:
        y *= 1 - trem * (.5 + .5 * np.sin(2 * np.pi * tremf * x + rng.uniform(0, 6.28)))
    y *= fade_env(n, att, int(rel * SR))
    place(bus, y.astype(np.float32), t, pan, vel)


def boom(t, f0=60, f1=28, dur=3.0, vel=1.0, click=.6):
    n = int(dur * SR)
    x = tt(n)
    f = f1 + (f0 - f1) * np.exp(-x / .15)
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.sin(ph) * np.exp(-x / (dur * .28))
    y += click * lowpass(rng.standard_normal(n), 180) * np.exp(-x / .05)
    y *= 1 - np.exp(-x / .002)
    place('sub', y.astype(np.float32) * .9, t, 0, vel)


def tom(t, vel=.6, f0=95, f1=52, dec=.35, pan=0.0):
    n = int(1.2 * SR)
    x = tt(n)
    f = f1 + (f0 - f1) * np.exp(-x / .05)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x / dec)
    y += .35 * bandpass(rng.standard_normal(n), 150, 2500) * np.exp(-x / .025)
    y *= 1 - np.exp(-x / .001)
    place('perc', y.astype(np.float32) * .8, t, pan, vel)


def tick(t, vel=.2, fc=6000, dec=.012, pan=0.0, bus='perc'):
    n = int(.08 * SR)
    x = tt(n)
    y = bandpass(rng.standard_normal(n), fc * .6, min(fc * 1.6, 20000)) * np.exp(-x / dec)
    place(bus, y.astype(np.float32), t, pan, vel)


def noise_sweep(t0, t1, f0, f1, bw=.6, vel=.3, att=None, rel=None, bus='sfx', pan=0.0, shape=None, stereo=True, color=0.0):
    """STFT 域的滤波噪声扫频：中心频率从 f0 指数滑到 f1；bw 为倍频程宽度。"""
    n = int((t1 - t0) * SR)
    if n <= 0:
        return
    nper, hop = 2048, 512
    chans = []
    for c in range(2 if stereo else 1):
        w = rng.standard_normal(n + nper)
        f, ti, Z = signal.stft(w, SR, nperseg=nper, noverlap=nper - hop)
        fcs = np.geomspace(f0, f1, Z.shape[1])
        ff = np.maximum(f, 1)[:, None]
        mask = np.exp(-.5 * (np.log2(ff / fcs[None, :]) / bw) ** 2)
        if color:
            mask = mask * (ff / 1000) ** (-color)
        _, y = signal.istft(Z * mask, SR, nperseg=nper, noverlap=nper - hop)
        chans.append(y[:n])
    y = np.stack(chans, 1) if stereo else chans[0]
    y = y / (np.abs(y).max() + 1e-9)
    env = np.ones(n)
    if shape is not None:
        env = shape(np.linspace(0, 1, n))
    a = att if att is not None else (t1 - t0) * .5
    r = rel if rel is not None else .05
    env = env * fade_env(n, a, int(r * SR), curve=1.0)
    y = y * (env[:, None] if stereo else env)
    place(bus, y.astype(np.float32), t0, pan, vel)


# ----------------------------------------------------------------------------- 混响
def make_ir(rt, pre=.02, length=None, seed=1, bright=1.0):
    r = np.random.default_rng(seed)
    length = length or rt * 1.1
    n = int(length * SR)
    x = tt(n)
    ir = np.zeros((n, 2))
    for lo, hi, mult in [(30, 250, 1.25), (250, 1000, 1.0), (1000, 4000, .72 * bright), (4000, 15000, .42 * bright)]:
        nz = bandpass(r.standard_normal((n, 2)), lo, hi)
        ir += nz * np.exp(-6.91 * x / (rt * mult))[:, None]
    ir *= (1 - np.exp(-x / .02))[:, None]
    # 早期反射
    for d, g in [(.011, .5), (.017, .4), (.023, .35), (.031, .3), (.043, .25)]:
        i = int(d * SR)
        ir[i, 0] += g * r.choice([-1, 1])
        ir[i + int(.0013 * SR), 1] += g * r.choice([-1, 1])
    ir = np.vstack([np.zeros((int(pre * SR), 2)), ir])
    ir /= np.sqrt((ir ** 2).sum(0)).max()
    return ir.astype(np.float32)


def convolve(x, ir):
    return signal.fftconvolve(x, ir, axes=0)[:len(x)].astype(np.float32)


# ============================================================================= 作曲
CUTS = [C['silence1'], C['silence2']]          # 两次全场静默
SIL = [(C['silence1'], C['phone_on']), (C['silence2'], C['map_in'])]


def sec_dream():
    """第一幕 0–13.33：庄周梦蝶。Dm(add9) → Bbmaj7 → Gm6/D，问题悬着，然后硬切。"""
    cut = C['silence1']
    chord_strings('D2 D3 A3 F4 A4 E5', .6, 6.4, vel=.26, att=3.2, rel=1.6, bright=3500, cut=cut)
    chord_strings('Bb1 D3 F3 F4 A4 D5', 6.67, 3.6, vel=.27, att=1.6, rel=1.6, bright=3500, cut=cut)
    chord_strings('D2 Bb2 G3 E4 G4 D5', 10.0, 3.4, vel=.30, att=1.2, rel=1.0, bright=4000, cut=cut)
    # 钢琴：第一滴墨 + 两次“追问动机”
    piano('D2', C['open_drop'], 5.0, .42, cut=cut, bus='dream')
    for t0, v in [(B(2), .36), (B(4), .44)]:
        piano('D5', t0, 2.6, v, cut=cut, bus='dream')
        piano('F5', t0 + BEAT, 2.0, v * .95, cut=cut, bus='dream')
        piano('G5', t0 + 2 * BEAT, 4.0, v * 1.05, cut=cut, bus='dream')
    piano('A3 D4', B(1, 3), 3.0, .22, cut=cut, bus='dream')
    piano('Bb3 F4', B(3), 3.0, .24, cut=cut, bus='dream')
    piano('A5', B(3, 3), 2.0, .26, cut=cut, bus='dream')
    piano('E4 Bb4', B(4, 3), 2.4, .22, cut=cut, bus='dream')
    harp('D3 A3 D4 E4 A4', .45, .30, step=.21)
    harp('Bb2 F3 D4 A4', B(3), .30, step=.21)
    harp('G2 D3 Bb3 E4', B(4), .32, step=.21)
    # 高处的玻璃泛音（梦的光）
    for f, v in [(hz(m('D6')), .035), (hz(m('A6')), .025), (hz(m('E7')), .012)]:
        sine_tone(f, .8, 12.5, v, att=3.0, trem=.5, tremf=.23, pan=rng.uniform(-.6, .6), bus='dream', cut=cut)


def sec_feed():
    """13.75–33.33：信息流。16 分音符琶音 + 心跳低频 + 冷 pad，一路逼近 33.33 的硬切。"""
    cut = C['silence2']
    chords = {5: 'D4 F4 A4 D5 F5 A5', 6: 'D4 F4 A4 C5 F5 A5', 7: 'Bb3 D4 F4 A4 D5 F5', 8: 'Bb3 D4 F4 A4 C5 F5',
              9: 'G3 Bb3 D4 G4 Bb4 D5', 10: 'A3 C#4 E4 G4 A4 E5'}
    pat = [0, 2, 4, 1, 3, 5, 2, 4]
    t = B(5, 2)
    i = 0
    while t < cut - .05:
        bar_n = int(t // BAR) + 1
        notes = ms(chords[min(10, max(5, bar_n))])
        p = (t - 14.0) / (cut - 14.0)
        mi = notes[pat[i % 8]] + (12 if (i // 16) % 2 and p > .45 else 0)
        acc = 1.0 if i % 4 == 0 else .72
        pluck(mi, t, vel=(.22 + .30 * p) * acc, dur=.3 + .25 * p, nh=6 + int(10 * p), decay=7 - 3.5 * p,
              bright=.6 + 1.2 * p, pan=.45 if i % 2 else -.45)
        t += BEAT / 4
        i += 1
    # 低频心跳
    t = C['phone_on'] + BEAT * .5
    while t < cut - .05:
        heavy = t >= C['cocoon']
        boom(t, f0=70, f1=42, dur=.55, vel=.30 if heavy else .20, click=.2)
        t += BEAT if heavy else BEAT * 2
    # 冷 pad：滤波逐渐打开
    supersaw(ms('D3 A3 D4'), 17.6, 20.0, 300, 600, vel=.09, att=2.0, cut=cut)
    supersaw(ms('Bb2 F3 D4'), 20.0, 26.67, 500, 1400, vel=.11, att=.4, cut=cut)
    supersaw(ms('G2 D3 Bb3'), 26.67, 30.0, 1200, 2600, vel=.13, att=.4, cut=cut)
    supersaw(ms('A2 E3 C#4'), 30.0, cut, 2200, 5200, vel=.15, att=.3, cut=cut)
    # 低音
    string_note(m('D2'), 16.67, 3.3, .32, att=.8, rel=.4, bus='lo', cut=cut)
    string_note(m('Bb1'), 20.0, 6.6, .34, att=.3, rel=.4, bus='lo', cut=cut)
    string_note(m('G1'), 26.67, 3.3, .36, att=.3, rel=.4, bus='lo', cut=cut)
    string_note(m('A1'), 30.0, 3.4, .40, att=.3, rel=.4, bus='lo', cut=cut)
    # 茧合拢：小提琴高音半音摩擦 + 颤音
    for nm, v in [('A5', .30), ('Bb5', .26), ('D6', .22), ('E6', .18)]:
        n0 = 26.67 if nm != 'E6' else 30.0
        mi = m(nm)
        note('str', 'violin', mi, n0, cut - n0, v, att=2.5, rel=.01, pan=rng.uniform(-.7, .7), bright=9000, cut=cut)
    # 上行噪声 + 反向钢琴，冲到硬切
    noise_sweep(28.3, cut, 250, 9000, bw=.5, vel=.22, att=4.8, rel=.012, bus='syn')
    rev_piano('A1 E2 A2 C#3 E3 A3', cut, 2.6, vel=.55, bus='syn')


def rev_piano(names, t_end, length, vel=.5, bus='pno'):
    """把一个钢琴和弦（带大混响）倒着放，正好在 t_end 收住。"""
    n = int((length + .5) * SR)
    tmp = np.zeros((n + SR, 2), np.float32)
    for mi in ms(names):
        L = lib('piano')
        keys = np.array(sorted(L))
        k = int(keys[np.argmin(np.abs(keys - mi))])
        x = L[k]
        r = 2 ** ((mi - k) / 12)
        pos = np.arange(n) * r
        pos = pos[pos < len(x) - 1]
        y = np.stack([np.interp(pos, np.arange(len(x)), x[:, c]) for c in range(2)], 1)
        tmp[:len(y)] += y
    tmp = tmp[:n]
    tmp += .8 * convolve(tmp, IR['cath'][:int(4 * SR)])
    y = tmp[::-1][-int(length * SR):]
    y /= np.abs(y).max() + 1e-9
    y *= np.linspace(0, 1, len(y))[:, None] ** 1.5
    place(bus, y, t_end - length, 0, vel)


def sec_dark():
    """33.9–43.33：没有作业可抄。烛光，低音，远处一支圆号。"""
    string_note(m('D2'), 34.2, 4.0, .22, att=2.0, rel=.8, bus='lo')
    piano('A2', 35.0, 3.5, .30)
    piano('F3', 36.67, 2.5, .22)
    piano('D2', C['candle_out'], 6.0, .38, rel=3.0)
    string_note(m('Bb1'), C['candle_out'] - .1, 5.3, .26, att=1.2, rel=1.5, bus='lo')
    horn('D3', 39.17, 1.6, .34, att=.4, pan=-.3)
    horn('C3', 40.83, .8, .30, att=.2, pan=-.3)
    horn('A2', 41.67, 1.8, .30, att=.3, pan=-.3)
    rev_piano('D4 A4 D5 E5', C['thread'], 1.4, vel=.32, bus='glass')


def sec_thread():
    """43.33–50.0：一根金线。动机清楚地出现一次；大提琴拉紧；吸气；破。"""
    t0 = C['thread']
    for f, v, p in [(hz(m('D6')), .07, -.3), (hz(m('A6')), .05, .3), (hz(m('D7')), .03, 0), (hz(m('D6')) * 1.003, .04, .5)]:
        sine_tone(f, t0, 4.5, v, att=.004, rel=2.5, trem=.25, tremf=3.1, pan=p, bus='glass')
    piano('D5', t0, 3.0, .40)
    piano('F5', B(14, 2.5), 2.5, .36)
    piano('G5', B(14, 4), 4.0, .42)
    piano('D3 A3', t0, 4.0, .22)
    string_note(m('D3'), B(14, 4), 4.2, .38, att=3.2, rel=.2, bus='lo', cut=C['hit'] - .17)
    string_note(m('A3'), B(15), 3.3, .34, att=2.6, rel=.2, bus='lo', cut=C['hit'] - .17)
    string_note(m('D2'), B(15), 3.3, .36, att=2.0, rel=.2, bus='lo', cut=C['hit'] - .17)
    # 拉线时的 8 分音符预备（低音区，给旁白让路）
    t = B(15)
    k = 0
    while t < C['hit'] - .2:
        mi = m('D2') if k % 2 == 0 else m('D3')
        note('lo', 'cello', mi, t, .16, .30 + .25 * k / 8, .002, .10, pan=-.2 if k % 2 else .2, bright=2500)
        t += BEAT / 2
        k += 1
    for nm in ['A4', 'D5', 'E5']:
        note('str', 'violin', m(nm), B(15, 2), C['hit'] - B(15, 2) - .17, .22, att=2.2, rel=.01, pan=rng.uniform(-.6, .6), bright=7000)
    noise_sweep(47.8, C['hit'] - .02, 400, 12000, bw=.45, vel=.25, att=2.1, rel=.01, bus='syn')


def sec_hit():
    """50.0：破茧。全片最重的一拍；然后时间倒流。"""
    h = C['hit']
    boom(h, f0=62, f1=26, dur=4.0, vel=1.0, click=.9)
    piano('D1 A1 D2', h, 4.0, .85, rel=3.0)
    string_note(m('D2'), h, 3.2, .60, att=.01, rel=1.2, bus='lo')
    horn('D3 A3', h, 1.8, .62, att=.05, rel=1.4)
    horn('D4', h + .02, 1.6, .50, att=.05, rel=1.4)
    noise_sweep(h, h + 3.2, 7000, 2500, bw=1.2, vel=.20, att=.004, rel=2.6, bus='perc', color=.3)
    # 竖琴上行刮奏
    scale = ms('D3 E3 F3 G3 A3 Bb3 C4 D4 E4 F4 G4 A4 Bb4 C5 D5 E5 F5 G5 A5 D6')
    for i, mi in enumerate(scale):
        note('hrp', 'harp', mi, h + .03 + i * .034, 2.0, .40, .001, 1.2, pan=-.6 + 1.2 * i / len(scale))
    chord_strings('D3 A3 D4 F4 A4 E5', h + .1, 3.0, vel=.34, att=.6, rel=1.2, bright=6000)
    # 53.33 倒流：反向和弦吸进 56.67
    rev_piano('D2 A2 D3 F3 A3 D4', C['paint0'], 3.2, vel=.55)
    string_note(m('D2'), C['rewind'], 3.3, .30, att=2.0, rel=.1, bus='lo')
    noise_sweep(C['rewind'], C['paint0'] - .02, 150, 5000, bw=.5, vel=.20, att=3.0, rel=.02, bus='syn')


MONTAGE_CHORDS = [  # (小节, 根音, 分解和弦, 弦乐旋律两拍一个音)
    (18, 'D2', 'F3 A3 D4 A3', ('F5', 'E5')),
    (19, 'Bb1', 'F3 Bb3 D4 Bb3', ('D5', 'F5')),
    (20, 'A1', 'F3 A3 C4 A3', ('A5', 'G5')),
    (21, 'C2', 'E3 G3 C4 G3', ('G5', 'E5')),
    (22, 'G1', 'Bb3 D4 G4 D4', ('D5', 'Bb5')),
    (23, 'A1', 'C#4 E4 A4 E4', ('A5', 'C#6')),
]


def sec_montage():
    """56.67–79.17：九百年。12 幅画，每半小节一切；固定音型推着走。"""
    for bar_n, root, arp, mel in MONTAGE_CHORDS:
        t0 = B(bar_n)
        lvl = (bar_n - 18) / 5
        r = m(root)
        if bar_n == 23:
            r_pat = [r, r + 12, r + 7, r + 12]
        else:
            r_pat = [r, r + 12, r + 7, r + 12]
        for k in range(8):                       # 大提琴跳弓 8 分音符
            t = t0 + k * BEAT / 2
            acc = 1.0 if k % 4 == 0 else (.85 if k % 2 == 0 else .7)
            note('lo', 'cello', r_pat[k % 4] + 12, t, .17, (.36 + .18 * lvl) * acc, .002, .10, pan=-.3 if k % 2 else .3, bright=3000 + 3000 * lvl)
        string_note(r, t0, BAR - .05, .42 + .1 * lvl, att=.02, rel=.3, bus='lo')
        a = ms(arp)                              # 钢琴 8 分分解和弦
        for k in range(8):
            note('pno', 'piano', a[k % 4] + 12, t0 + k * BEAT / 2, .5, .30 + .10 * lvl, .002, .5, pan=(a[k % 4] - 60) / 30)
        for j, nm in enumerate(mel):             # 弦乐长音旋律（每幅画一个音）
            string_note(m(nm), t0 + j * 2 * BEAT, 2 * BEAT + .05, .26 + .22 * lvl, att=.35, rel=.5, pan=0)
            if bar_n >= 21:
                string_note(m(nm) - 12, t0 + j * 2 * BEAT, 2 * BEAT + .05, .18 + .14 * lvl, att=.35, rel=.5, pan=.2, bus='str')
        if bar_n >= 22:
            horn({22: 'G3 D4', 23: 'A3 E4'}[bar_n], t0, BAR, .34 + .08 * (bar_n - 22), att=.8, rel=.6)
        # 打击：每个切点一记低鼓
        for j in range(2):
            tom(t0 + j * 2 * BEAT, vel=.55 + .3 * lvl, pan=0)
            if bar_n >= 20:
                tom(t0 + j * 2 * BEAT + 1.5 * BEAT, vel=.25 + .2 * lvl, f0=120, f1=70, dec=.2, pan=.3)
        if bar_n >= 21:
            for k in range(16):
                tick(t0 + k * BEAT / 4, vel=(.05 + .05 * lvl) * (1.4 if k % 4 == 2 else 1.0), pan=.4 if k % 2 else -.4)
        if bar_n == 23:
            for k in range(16):
                note('hrp', 'harp', ms('A4 C#5 E5 A5')[k % 4] + (12 if k >= 8 else 0), t0 + k * BEAT / 4, .6, .30, .001, .6, pan=.5 if k % 2 else -.5)
    # 76.67–79.17：年份冲刺（属音持续，16 分音符，弦乐颤音）
    t0, t_end = C['strobe'], C['y2027']
    k = 0
    t = t0
    while t < t_end - .02:
        p = (t - t0) / (t_end - t0)
        note('lo', 'cello', m('A2') + (12 if k % 2 else 0), t, .10, .36 + .3 * p, .002, .06, pan=.3 if k % 2 else -.3, bright=5000)
        if k % 4 == 0:
            tom(t, vel=.45 + .4 * p, pan=0)
        tick(t, vel=.06 + .10 * p, pan=.4 if k % 2 else -.4)
        t += BEAT / 4
        k += 1
    string_note(m('A1'), t0, t_end - t0 - .05, .55, att=.1, rel=.05, bus='lo')
    for nm in ['E5', 'A5', 'C#6', 'E6']:
        note('str', 'violin', m(nm), t0, t_end - t0 - .03, .30, att=1.8, rel=.03, pan=rng.uniform(-.6, .6), bright=9000)
    horn('A3 E4 A4', t0 + BEAT, t_end - t0 - BEAT - .03, .48, att=1.2, rel=.05)
    noise_sweep(t0, t_end - .01, 300, 11000, bw=.45, vel=.28, att=2.3, rel=.01, bus='syn')
    # 79.17 “2027” 落定：属和弦一记止住
    h = t_end
    boom(h, f0=58, f1=30, dur=2.5, vel=.75, click=.6)
    piano('A1 A2 E3 A3 C#4 E4', h, 1.5, .70, rel=1.8)
    chord_strings('A1 E2 A2 E3 C#4 A4 E5', h, .35, vel=.55, att=.01, rel=1.0, bright=9000)
    horn('A3 C#4 E4', h, .4, .55, att=.02, rel=1.0)


def sec_product():
    """80.0–92.0：降 B 大调。温暖的钢琴脉动，给旁白留出空间。"""
    plan = [(25, 'Bb1', 'D4 F4 Bb4', 'Bb3 D4 F4 Bb4 F4 D4 F4 Bb4'),
            (26, 'A1', 'C4 F4 A4', 'A3 C4 F4 A4 F4 C4 F4 A4'),
            (27, 'G1', 'Bb3 D4 F4', 'G3 Bb3 D4 F4 D4 Bb3 D4 F4'),
            (28, 'Eb2', 'Bb3 D4 G4', 'Eb4 G4 Bb4 D5 Bb4 G4 A4 D5')]
    for bar_n, root, pad, arp in plan:
        t0 = B(bar_n)
        dur = BAR if bar_n < 28 else (C['self_'] - t0)
        string_note(m(root), t0, dur, .36, att=.6, rel=1.4, bus='lo')
        chord_strings(pad, t0, dur, vel=.24, att=1.2, rel=1.6, bright=4000)
        a = ms(arp)
        for k in range(8 if bar_n < 28 else 5):
            note('pno', 'piano', a[k] + 12, t0 + k * BEAT / 2, .9, .26 if k % 2 else .32, .002, .8, pan=(a[k] - 62) / 30)
        tom(t0, vel=.20, f0=80, f1=45, dec=.4)
        for k in range(8 if bar_n < 28 else 5):
            tick(t0 + k * BEAT / 2 + BEAT / 4, vel=.035, fc=7000, pan=.5 if k % 2 else -.5)
    piano('D5', C['product'] + .02, 3.0, .30)
    harp('Bb2 F3 Bb3 D4 F4 A4 D5', C['product'], .30, step=.06)


def sec_self():
    """92.0–105.0：回到你自己。大提琴下行 D–C–Bb–A，最后推到 D 大调。"""
    piano('D4 A4', C['self_'], 3.0, .30)
    cello_line = [('D3', B(29)), ('C3', B(30)), ('Bb2', B(31)), ('A2', B(32))]
    for nm, t0 in cello_line:
        dur = BAR if nm != 'A2' else C['resolve'] - t0
        string_note(m(nm), t0, dur - .05, .40, att=.5, rel=.6, pan=-.1, bus='lo')
    plan = [(29, 'Bb1', 'D4 F4 A4', 'Bb3 F4 A4 D5'), (30, 'A1', 'C4 F4 A4', 'A3 F4 A4 C5'),
            (31, 'G1', 'Bb3 D4 F4', 'G3 D4 F4 Bb4'), (32, 'A1', 'C#4 E4 A4', 'A3 E4 A4 C#5')]
    for bar_n, root, pad, arp in plan:
        t0 = B(bar_n)
        dur = BAR if bar_n < 32 else C['resolve'] - t0
        string_note(m(root), t0, dur, .30, att=.8, rel=.8, bus='lo')
        chord_strings(pad if bar_n < 32 else 'D4 E4 A4', t0, dur, vel=.22 + .04 * (bar_n - 29), att=1.0, rel=1.0, bright=4000)
        a = ms(arp)
        for k in range(8 if bar_n < 32 else 4):
            note('pno', 'piano', a[k % 4] + 12, t0 + k * BEAT / 2, .8, .22 + .03 * (bar_n - 29), .002, .8, pan=(a[k % 4] - 62) / 30)
    # 32 小节：Asus4 → A7，竖琴刮奏 + 反向镲，推到 105.0
    chord_strings('A3 C#4 G4 C#5', B(32, 2), C['resolve'] - B(32, 2), vel=.30, att=.6, rel=.3, bright=6000)
    scale = ms('A3 C#4 D4 E4 G4 A4 C#5 D5 E5 G5 A5')
    for i, mi in enumerate(scale):
        note('hrp', 'harp', mi, C['resolve'] - .62 + i * .055, 1.5, .34, .001, 1.0, pan=-.5 + i / len(scale))
    noise_sweep(C['resolve'] - 2.4, C['resolve'] - .01, 800, 9000, bw=.6, vel=.12, att=2.3, rel=.01, bus='syn')


def sec_resolve():
    """105.0–117：D 大调。动机第一次解决成 D–F#–A；片尾又回到 D–F–G。"""
    r = C['resolve']
    end = C['stinger'] - .27            # 113.33：音乐收住，只留钢琴
    plan = [(r, B(33), 'D2', 'D3 A3 F#4 A4 D5 F#5'), (B(33), B(33, 3), 'B1', 'D3 F#3 B3 D4 F#4 C#5'),
            (B(33, 3), B(34), 'G1', 'D3 G3 B3 D4 A4 B4'), (B(34), B(34, 3), 'D2', 'D3 A3 F#4 A4 D5 F#5 A5'),
            (B(34, 3), B(35), 'B1', 'D3 G3 B3 D4 G4 B4 E5')]
    for t0, t1, root, pad in plan:
        string_note(m(root), t0, t1 - t0 + .1, .46, att=.3, rel=1.2, bus='lo')
        chord_strings(pad, t0, t1 - t0 + .1, vel=.36, att=.5, rel=1.4, bright=7000)
    piano('D5', r, 3.0, .50)
    piano('F#5', r + BEAT, 2.6, .48)
    piano('A5', r + 2 * BEAT, 2.4, .50)
    piano('D6', r + 3 * BEAT, 3.5, .54)
    piano('D2 A2 D3', r, 4.0, .45)
    horn('A3 D4 F#4', r, 3.0, .44, att=1.0, rel=1.5)
    horn('A3 D4 F#4 A4', B(34), 3.0, .52, att=.8, rel=1.6)
    boom(r, f0=55, f1=36, dur=3.0, vel=.35, click=.1)
    boom(C['title'] - .3, f0=55, f1=36, dur=3.5, vel=.40, click=.1)
    # 竖琴 8 分音符流动
    harp_pat = {0: 'D4 F#4 A4 D5', 1: 'B3 D4 F#4 B4', 2: 'G3 B3 D4 G4', 3: 'D4 F#4 A4 D5', 4: 'G3 B3 D4 E4'}
    for seg, (t0, t1, _, _) in enumerate(plan):
        a = ms(harp_pat[seg])
        t = t0
        k = 0
        while t < t1 - .05:
            note('hrp', 'harp', a[k % 4] + 12, t, 1.2, .28, .001, 1.0, pan=.4 if k % 2 else -.4)
            t += BEAT / 2
            k += 1
    for f, v in [(hz(m('A6')), .03), (hz(m('D7')), .02), (hz(m('F#6')), .025)]:
        sine_tone(f, C['title'] - .2, 3.5, v, att=1.2, rel=1.5, trem=.4, tremf=.31, pan=rng.uniform(-.6, .6), bus='glass')
    noise_sweep(C['title'] - 1.5, C['title'] + 3.0, 3000, 7000, bw=1.0, vel=.08, att=1.4, rel=2.8, bus='perc', color=.5)
    # 113.33 起只剩钢琴：追问动机 D–F–G，悬着
    t0 = B(35)
    piano('D4', t0, 4.0, .40, rel=3.0, bus='dream')
    piano('F4', t0 + BEAT, 3.5, .38, rel=3.0, bus='dream')
    piano('G4', t0 + 2 * BEAT, 3.0, .42, rel=3.0, bus='dream')
    piano('D2', t0, 4.0, .26, rel=3.0, bus='dream')


# ============================================================================= 音效
def sfx_all():
    # 0.35 第一滴墨 / 116.0 最后一滴
    for t, v in [(C['open_drop'], .55), (116.0, .40)]:
        drop(t, v)
    # 梦里的风
    noise_sweep(0, C['silence1'] - .01, 350, 500, bw=1.5, vel=.025, att=3.0, rel=.01, bus='amb', color=.6)
    # 13.75 手机震动 + 亮屏
    for k in range(2):
        n = int(.075 * SR)
        x = tt(n)
        y = np.sign(np.sin(2 * np.pi * 172 * x)) * .5 + np.sin(2 * np.pi * 172 * x)
        y = lowpass(y, 900) * fade_env(n, .004, int(.012 * SR))
        place('sfx', y.astype(np.float32), C['phone_on'] + k * .13, 0, .35)
    tick(C['phone_on'] + .32, vel=.10, fc=4500, dec=.02, bus='sfx')
    # 13.9–17.6 刷屏：每个 8 分音符一下轻扫
    t = B(5, 2)
    k = 0
    while t < 17.55:
        if k % 3 != 2:
            noise_sweep(t - .06, t + .12, 1800, 4200, bw=.5, vel=.05, att=.05, rel=.07, pan=rng.uniform(-.3, .3))
            tick(t, vel=.035, fc=7500, dec=.006, bus='sfx')
        t += BEAT / 2
        k += 1
    # 22.0 “猜你喜欢” 气泡一个个弹出（音高落在 D 小调上）
    pops = ms('D6 F6 A6 C7 D7 F6 A6 E7')
    for k, mi in enumerate(pops):
        t = 22.0 + k * BEAT / 2
        n = int(.12 * SR)
        x = tt(n)
        f = hz(mi) * (1 + .5 * np.exp(-x / .01))
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x / .035)
        place('sfx', y.astype(np.float32), t, rng.uniform(-.7, .7), .07)
    # 茧里的数字颗粒
    t = C['cocoon']
    while t < C['silence2'] - .05:
        p = (t - C['cocoon']) / (C['silence2'] - C['cocoon'])
        f = rng.uniform(2500, 9000)
        n = int(.03 * SR)
        y = np.sin(2 * np.pi * f * tt(n)) * np.exp(-tt(n) / .006)
        place('sfx', y.astype(np.float32), t, rng.uniform(-.9, .9), .018 + .03 * p)
        t += rng.exponential(.11 - .07 * p)
    # 33.9 烛火房间：底噪 + 噼啪
    noise_sweep(C['map_in'], C['thread'], 220, 220, bw=1.2, vel=.03, att=.4, rel=1.0, bus='amb', color=.5)
    t = C['map_in'] + .2
    while t < C['candle_out']:
        n = int(.02 * SR)
        y = highpass(rng.standard_normal(n), 2000) * np.exp(-tt(n) / .002)
        place('sfx', y.astype(np.float32), t, rng.uniform(-.5, -.2), rng.uniform(.02, .07))
        t += rng.exponential(.18)
    noise_sweep(C['map_in'] - .02, C['map_in'] + .7, 700, 2500, bw=1.0, vel=.07, att=.15, rel=.4)    # 纸摊开
    # 38.17 吹灭蜡烛
    noise_sweep(C['candle_out'] - .12, C['candle_out'] + .45, 900, 2400, bw=1.1, vel=.22, att=.08, rel=.35, pan=-.4)
    boom(C['candle_out'], f0=75, f1=45, dur=1.2, vel=.20, click=.1)
    noise_sweep(C['candle_out'] + .3, C['candle_out'] + 3.0, 3000, 5000, bw=1.0, vel=.02, att=.4, rel=2.0, pan=-.5)   # 余烟
    # 43.33 金线出现：一声轻响
    noise_sweep(C['thread'] - .4, C['thread'] + .3, 1500, 6000, bw=.6, vel=.06, att=.38, rel=.25)
    # 46.25–49.8 线被拉紧
    noise_sweep(46.3, C['hit'] - .2, 180, 900, bw=.12, vel=.09, att=3.0, rel=.05, bus='sfx')
    t = 48.35
    while t < 49.3:            # 网一根根崩断
        n = int(.04 * SR)
        f = rng.uniform(1800, 5000)
        y = np.sin(2 * np.pi * f * tt(n)) * np.exp(-tt(n) / .004) + .5 * highpass(rng.standard_normal(n), 3000) * np.exp(-tt(n) / .003)
        place('sfx', y.astype(np.float32), t, rng.uniform(-.6, .6), rng.uniform(.04, .10))
        t += rng.exponential(.06)
    # 49.0–50.0 反向吸气，正好收在破茧那一拍
    rev_swell(C['hit'], 1.2, .40)
    # 50.0 破茧：玻璃碎光
    for k in range(70):
        t = C['hit'] + rng.exponential(.35)
        f = rng.uniform(3000, 10000)
        n = int(.25 * SR)
        y = np.sin(2 * np.pi * f * tt(n)) * np.exp(-tt(n) / rng.uniform(.02, .12))
        place('sfx', y.astype(np.float32), t, rng.uniform(-.9, .9), rng.uniform(.01, .045))
    noise_sweep(C['hit'], C['hit'] + 3.0, 400, 200, bw=1.5, vel=.06, att=.01, rel=2.5, bus='amb')
    # 53.33 时间倒流：磁带回卷 + 加速的倒走钟声
    tape_rewind(C['rewind'], C['paint0'] - .03)
    t = C['rewind']
    gap = .42
    while t < C['paint0'] - .05:
        tick(t, vel=.08, fc=3500, dec=.01, bus='sfx', pan=.2)
        t += gap
        gap = max(.045, gap * .86)
    # 12 幅画：每一刀前一口气
    for i in range(12):
        t = C['paint0'] + i * TL.PAINT_LEN
        noise_sweep(t - .28, t + .10, 500, 2600, bw=.7, vel=.05, att=.26, rel=.08, pan=(-1) ** i * .3)
    vit = C['paint0'] + 2 * TL.PAINT_LEN           # 维特鲁威人：金色几何线描的笔触
    for k in range(9):
        noise_sweep(vit + .15 + k * .14, vit + .15 + k * .14 + .1, 3000, 5000, bw=.8, vel=.03, att=.02, rel=.06, pan=.2)
    ice = C['paint0'] + 9 * TL.PAINT_LEN           # 冰海：冰裂
    boom(ice + .05, f0=180, f1=60, dur=.5, vel=.12, click=.3)
    # 76.67–79.17 年份滚动：越来越密的计数声
    t = C['strobe']
    gap = .12
    while t < C['y2027'] - .03:
        p = (t - C['strobe']) / (C['y2027'] - C['strobe'])
        n = int(.01 * SR)
        y = np.sin(2 * np.pi * (2000 + 2500 * p) * tt(n)) * np.exp(-tt(n) / .002)
        place('sfx', y.astype(np.float32), t, rng.uniform(-.4, .4), .05 + .05 * p)
        t += gap
        gap = max(.022, gap * .93)
    # 80.0 封面墙：12 张卡片落下
    for i in range(12):
        t = TL.COVER_T0 + TL.COVER_STEP * i
        paper_tick(t, .08, rng.uniform(-.6, .6))
    # 产品卡片
    for k, t in TL.PRODUCT_BEATS.items():
        noise_sweep(t - .2, t + .15, 800, 3000, bw=.6, vel=.045, att=.18, rel=.12)
        paper_tick(t, .05, 0)
    for j in range(4):                              # 四本书扇形展开
        noise_sweep(TL.PRODUCT_BEATS['books'] + .1 + j * .12, TL.PRODUCT_BEATS['books'] + .3 + j * .12, 1500, 3500, bw=.6, vel=.05, att=.05, rel=.1, pan=-.5 + j * .33)
    # 92.0 之后：暖房间底噪
    noise_sweep(C['self_'], C['resolve'], 300, 300, bw=1.5, vel=.018, att=1.0, rel=1.0, bus='amb', color=.6)
    # 94.3–98.8 穿针、拉线
    for t in [94.55, 95.95, 97.35, 98.45]:
        thk(t)
    for t0, t1 in [(94.85, 95.6), (96.2, 96.9)]:
        noise_sweep(t0, t1, 2500, 4500, bw=.5, vel=.06, att=.15, rel=.2, pan=.3)
    noise_sweep(C['book'] + 4.45, C['book'] + 5.0, 300, 600, bw=1.0, vel=.08, att=.03, rel=.4)    # 书放下
    # 101.0–105.0 和 AI 对话
    ch = TL.CHAT
    n_keys = len(ch['user'])
    for k in range(n_keys):
        t = ch['type0'] + (ch['type1'] - ch['type0']) * k / max(1, n_keys - 1) + rng.uniform(-.02, .02)
        tick(t, vel=.07, fc=4200, dec=.008, bus='sfx', pan=.1)
    n = int(.14 * SR)
    x = tt(n)
    y = np.sin(2 * np.pi * np.cumsum(420 + 600 * x / x[-1]) / SR) * fade_env(n, .01, int(.08 * SR))
    place('sfx', y.astype(np.float32), ch['send'], 0, .08)
    for k in range(3):
        tick(ch['dots0'] + k * .2, vel=.03, fc=3000, dec=.01, bus='sfx')
    n = int(.18 * SR)
    x = tt(n)
    y = np.sin(2 * np.pi * np.cumsum(880 - 220 * x / x[-1]) / SR) * np.exp(-x / .06)
    place('sfx', y.astype(np.float32), ch['reply0'], 0, .08)
    n_r = len(ch['bot'])
    for k in range(n_r):
        tick(ch['reply0'] + .05 + (ch['reply1'] - ch['reply0']) * k / n_r, vel=.02, fc=5000, dec=.005, bus='sfx', pan=-.1)
    # 105 之后：蝴蝶翅膀 + 黎明的风
    for t0 in [106.75, 107.55]:
        n = int(.7 * SR)
        x = tt(n)
        y = bandpass(rng.standard_normal(n), 900, 3500) * (.5 + .5 * np.sin(2 * np.pi * 11 * x)) ** 2 * fade_env(n, .08, int(.4 * SR))
        place('sfx', y.astype(np.float32), t0, .2, .07)
    noise_sweep(C['resolve'], DUR, 250, 700, bw=1.4, vel=.035, att=2.5, rel=2.0, bus='amb', color=.4)


def drop(t, v):
    n = int(.25 * SR)
    x = tt(n)
    f = 520 * np.exp(x / .018)
    f = np.minimum(f, 2600)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x / .035)
    y += .25 * bandpass(rng.standard_normal(n), 2000, 8000) * np.exp(-x / .01)
    place('glass', y.astype(np.float32), t, 0, v * .5)
    place('sfx', y.astype(np.float32), t, 0, v * .4)


def rev_swell(t_end, length, v):
    n = int(.06 * SR)
    burst = np.zeros((int(4 * SR), 2), np.float32)
    burst[:n] = rng.standard_normal((n, 2)) * np.exp(-tt(n) / .02)[:, None]
    wet = convolve(burst, IR['cath'])
    y = wet[:int(length * SR)][::-1]
    y = highpass(y, 300)
    y /= np.abs(y).max() + 1e-9
    place('sfx', y.astype(np.float32), t_end - length, 0, v)


def tape_rewind(t0, t1):
    n = int((t1 - t0) * SR)
    x = tt(n)
    p = x / x[-1]
    rate = 8 + 40 * p ** 2
    am = (.55 + .45 * np.sign(np.sin(2 * np.pi * np.cumsum(rate) / SR))) * (.3 + .7 * p)
    w = rng.standard_normal(n)
    y = np.zeros(n)
    seg = n // 48
    for i in range(0, n, seg):
        fc = 200 * (15 ** p[i])
        y[i:i + seg] = bandpass(w[i:i + seg + 1][:len(y[i:i + seg])], fc * .7, fc * 1.6)
    y = y * am * fade_env(n, .3, int(.02 * SR))
    place('sfx', (y / (np.abs(y).max() + 1e-9)).astype(np.float32), t0, 0, .10)


def paper_tick(t, v, pan):
    n = int(.06 * SR)
    x = tt(n)
    y = bandpass(rng.standard_normal(n), 1500, 6000) * np.exp(-x / .006) + .6 * np.sin(2 * np.pi * 260 * x) * np.exp(-x / .012)
    place('sfx', y.astype(np.float32), t, pan, v)


def thk(t):
    n = int(.08 * SR)
    x = tt(n)
    y = np.sin(2 * np.pi * 620 * x) * np.exp(-x / .01) + .6 * bandpass(rng.standard_normal(n), 2000, 7000) * np.exp(-x / .004)
    place('sfx', y.astype(np.float32), t, .25, .07)


# ============================================================================= 旁白
def vo_track():
    vb = json.load(open(os.path.join(ROOT, 'assets', 'vo', 'vo_bounds.json')))
    out = np.zeros(N, np.float32)
    dream = np.zeros(N, np.float32)
    for vid, on in TL.VO:
        x, sr = sf.read(os.path.join(ROOT, 'assets', 'vo', f'{vid}.flac'), dtype='float32')
        if x.ndim > 1:
            x = x.mean(1)
        assert sr == SR, sr
        i = S(on - vb[vid]['on'])
        out[i:i + len(x)] += x
        if vid in ('V01', 'V02', 'V20'):
            dream[i:i + len(x)] += x
    # 声音处理：高通、轻微温暖、存在感、压缩
    y = highpass(out, 75)
    y = peq(y, 300, -2.5, 1.0)          # 去浑
    y = peq(y, 3800, +2.5, .9)          # 咬字
    y = shelf(y, 10000, +2.0, True)     # 空气感
    y = compress(y, thr_db=-22, ratio=2.5, att=.005, rel=.12)
    return y.astype(np.float32), highpass(dream, 120).astype(np.float32)


def compress(x, thr_db=-20, ratio=3.0, att=.005, rel=.1, makeup=True):
    mono = np.abs(x) if x.ndim == 1 else np.abs(x).max(1)
    hop = 48
    env = maximum_filter1d(mono, hop)[::hop]
    lvl = np.zeros_like(env)
    a = np.exp(-hop / (att * SR))
    r = np.exp(-hop / (rel * SR))
    s = 0.0
    for i, v in enumerate(env):
        s = a * s + (1 - a) * v if v > s else r * s + (1 - r) * v
        lvl[i] = s
    db = 20 * np.log10(lvl + 1e-9)
    gr = np.minimum(0, (thr_db - db) * (1 - 1 / ratio))
    g = 10 ** (np.repeat(gr, hop)[:len(mono)] / 20)
    if makeup:
        g *= 10 ** (-thr_db * (1 - 1 / ratio) * .25 / 20)
    return x * (g if x.ndim == 1 else g[:, None])


def duck_curve(vo, depth_db=7.0):
    """旁白在说话时，音乐自动让位（侧链压缩，起 60 ms、释 450 ms）。"""
    hop = 240
    rms = np.sqrt(np.maximum(uniform_filter1d(vo.astype(np.float64) ** 2, int(.04 * SR))[::hop], 0))
    db = 20 * np.log10(rms + 1e-9)
    tgt = -depth_db * np.clip((db + 48) / 18, 0, 1)
    a = np.exp(-hop / (.06 * SR))
    r = np.exp(-hop / (.45 * SR))
    g = np.zeros_like(tgt)
    s = 0.0
    for i, v in enumerate(tgt):
        s = a * s + (1 - a) * v if v < s else r * s + (1 - r) * v
        g[i] = s
    return 10 ** (np.repeat(g, hop)[:len(vo)] / 20)


def dialogue_leveler(vo, bed, margin=11.0, max_cut=10.0, ramp=.25):
    vb = json.load(open(os.path.join(ROOT, 'assets', 'vo', 'vo_bounds.json')))
    g_db = np.zeros(len(vo))

    def rms_db(x):
        return 10 * np.log10(np.mean(x ** 2) + 1e-12)
    for vid, on in TL.VO:
        sp = vb[vid]['speech']
        i, j = S(on), S(on + sp)
        need = (rms_db(vo[i:j]) - rms_db(bed[i:j])) - margin
        if need >= 0:
            continue
        cut = max(need, -max_cut)
        a, b = S(on - .2 - ramp), S(on + sp + .25 + ramp)
        env = np.zeros(b - a)
        r = S(ramp)
        env[:r] = np.linspace(0, 1, r)
        env[r:-r] = 1
        env[-r:] = np.linspace(1, 0, r)
        g_db[a:b] = np.minimum(g_db[a:b], cut * env)
        print(f'  leveler {vid}: bed −{-cut:.1f} dB')
    return 10 ** (g_db / 20)


# ============================================================================= 母带
def true_peak(x):
    return np.abs(signal.resample_poly(x, 4, 1, axis=0)).max()


def limiter(x, ceiling_db=-1.3, look=.004, rel=.08):
    os_ = 4
    up = signal.resample_poly(x, os_, 1, axis=0)
    c = 10 ** (ceiling_db / 20)
    pk = np.abs(up).max(1)
    L = int(look * SR * os_)
    need = np.minimum(1.0, c / (maximum_filter1d(pk, 2 * L + 1) + 1e-12))
    g = minimum_filter1d(need, 2 * L + 1)
    g = uniform_filter1d(g, L + 1)
    # 释放：一阶平滑（只在上升时）
    hop = 64
    gd = g[::hop]
    rr = np.exp(-hop / (rel * SR * os_))
    out = np.empty_like(gd)
    s = 1.0
    for i, v in enumerate(gd):
        s = v if v < s else rr * s + (1 - rr) * v
        out[i] = s
    g = np.minimum(g, np.repeat(out, hop)[:len(g)])
    y = up * g[:, None]
    return signal.resample_poly(y, 1, os_, axis=0)


def lufs(x):
    import pyloudnorm as pyln
    return pyln.Meter(SR).integrated_loudness(x)


def gate_silences(x):
    g = np.ones(len(x), np.float32)
    for a, b in SIL:
        i, j = S(a), S(b)
        g[i - int(.008 * SR):i] = np.linspace(1, 0, int(.008 * SR))
        g[i:j] = 0
        g[j:j + int(.02 * SR)] = np.linspace(0, 1, int(.02 * SR))
    return x * (g[:, None] if x.ndim > 1 else g)


# ============================================================================= 主流程
IR = {}


def main():
    os.makedirs(OUT, exist_ok=True)
    IR['hall'] = make_ir(2.6, pre=.025, seed=11)
    IR['cath'] = make_ir(6.5, pre=.045, seed=12, bright=.8)
    IR['room'] = make_ir(.55, pre=.006, seed=13)
    print('compose …')
    sec_dream(); sec_feed(); sec_dark(); sec_thread(); sec_hit(); sec_montage(); sec_product(); sec_self(); sec_resolve()
    print('sfx …')
    sfx_all()
    # 'syn' 总线加乒乓延迟（附点 8 分音符）
    d = S(BEAT * .75)
    syn = BUS['syn']
    echo = np.zeros_like(syn)
    echo[d:, 0] = syn[:-d, 1] * .28
    echo[d:, 1] = syn[:-d, 0] * .28
    echo[2 * d:, 0] += syn[:-2 * d, 0] * .10
    echo[2 * d:, 1] += syn[:-2 * d, 1] * .10
    BUS['syn'] = syn + lowpass(echo, 5000).astype(np.float32)

    vo, vo_dream = vo_track()
    print('reverb …')
    sends = {k: np.zeros((N, 2), np.float32) for k in ('hall', 'cath', 'room')}
    for k in BUSES:
        h, c, r = SEND[k]
        if h: sends['hall'] += BUS[k] * h
        if c: sends['cath'] += BUS[k] * c
        if r: sends['room'] += BUS[k] * r
    wet = {k: convolve(v, IR[k]) for k, v in sends.items()}
    vo2 = np.repeat(vo[:, None], 2, 1)
    vo_wet = convolve(vo2, IR['room']) * .09 + convolve(vo2, IR['hall']) * .03 + convolve(np.repeat(vo_dream[:, None], 2, 1), IR['cath']) * .10

    lvl = dict(pno=1.0, str=1.0, lo=1.1, brs=.9, hrp=.8, syn=.9, perc=.9, sub=1.0, glass=1.0, dream=1.0)
    music = sum(BUS[k] * lvl[k] for k in MUSIC) + wet['hall'] * .55 + wet['cath'] * .45
    music = shelf(peq(music, 260, -2.5, .8), 9000, +3.5, True).astype(np.float32)   # 低中频减浑，高频加空气
    fx = sum(BUS[k] for k in FX) + wet['room'] * .35
    # 两次静默：连混响尾巴一起切掉
    music = gate_silences(music)
    fx = gate_silences(fx)

    duck = duck_curve(vo, 7.5)
    music_d = music * duck[:, None]
    fx_d = fx * (1 - .4 * (1 - duck))[:, None]

    # 电平：先把三条轨各自定好位置，再做母带
    def norm_to(x, target):
        l = lufs(x)
        return x * 10 ** ((target - l) / 20), l
    vo_st, _ = norm_to(vo2 + vo_wet, -17.0)
    music_d, lm = norm_to(music_d, -19.5)
    fx_d = fx_d * 10 ** ((-19.5 - lm) / 20)       # 音效跟音乐同一增益
    vo_st = gate_silences(vo_st)
    # 对白优先：每句旁白下面，音乐+音效至少比人声低 MARGIN dB，不够就再压（带 0.25 s 斜坡）
    bed_gain = dialogue_leveler(vo_st, music_d + fx_d, margin=11.0)
    music_d = music_d * bed_gain[:, None]
    fx_d = fx_d * bed_gain[:, None]
    mix = vo_st + music_d + fx_d
    mix = compress(mix, thr_db=-14, ratio=1.6, att=.02, rel=.25, makeup=False)
    # 响度到 −14 LUFS，真峰值 ≤ −1 dBTP
    for it in range(3):
        l = lufs(mix)
        mix = mix * 10 ** ((-14.0 - l) / 20)
        mix = limiter(mix, -1.3)
    fade = np.ones(len(mix))
    fade[S(C['fade']):S(DUR)] = np.cos(np.linspace(0, np.pi / 2, S(DUR) - S(C['fade']))) ** 2
    fade[S(DUR):] = 0
    mix = (mix * fade[:, None])[:S(DUR)]
    tp = 20 * np.log10(true_peak(mix) + 1e-12)
    l = lufs(mix)
    print(f'master: {l:.2f} LUFS, true peak {tp:.2f} dBTP, {len(mix) / SR:.2f} s')
    sf.write(os.path.join(OUT, 'mix.wav'), mix.astype(np.float32), SR, subtype='PCM_24')
    g = 10 ** ((-14.0 - l) / 20)
    for name, x in [('stem_vo', vo_st), ('stem_music', music_d), ('stem_sfx', fx_d)]:
        sf.write(os.path.join(OUT, f'{name}.wav'), (x[:S(DUR)] * fade[:S(DUR), None]).astype(np.float32), SR, subtype='PCM_24')
    json.dump(dict(lufs=l, true_peak=tp, hits=dict(C)), open(os.path.join(OUT, 'master.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
