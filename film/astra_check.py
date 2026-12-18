#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
回收检查：Astra（或任何工具）重拍的片子放进一个文件夹后，出片前先过一遍。

  python3 film/astra.py --check astra_plates           # 只看报告
  python3 film/astra.py --check astra_plates --fix     # 同时把补救参数写进 astra_plates/timing.json
  python3 film/astra.py --check astra_plates --cue S08=4.2   # 手动指定卡点（素材里事件发生的秒数）

逐镜检查：文件名对不对、时长够不够、帧率、画幅、分辨率、自带黑边、第 1 帧和首帧图是否一致。
两处卡点会自动对齐：S08 烛火熄灭（成片 38.17 s）、S11 金线炸开（成片 50.00 s）。做法是拿原素材卡点前后
那一段的亮度曲线当模板，在新片子里找最像的位置；相关系数不够高就不动，留给人工确认。
补救只改 timing.json 里的 src_in（从第几秒起用）和 speed（倍速），成片时间码、配乐、旁白都不动。
另出一张 _检查/总览.jpg：每镜一行，首帧图 | 新片第 1 帧 | 成片用到的起点、中点、终点。
"""
import os, json, glob
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import timeline as TL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'storyboard', 'astra')
REF = os.path.join(ROOT, 'assets', 'plates')
FONT_DIR = os.environ.get('HUNDUN_FONTS', os.path.join(ROOT, '.cache', 'fonts'))
EXTS = ('.mp4', '.mov', '.jpg', '.png')

# 卡点：原素材里事件发生的秒数（和 timeline.py 现在的 src_in / speed 对应），用哪条亮度曲线找
CUES = {
    'S08': dict(t_ref=5.10, feat='hi', what='烛火熄灭', film=38.17),
    'S11': dict(t_ref=1.25, feat='mean', what='金线炸开', film=50.00),
}
MIN_R = 0.80          # 亮度曲线相关系数低于这个就不自动对齐
SLOW = 0.70           # 倍速低于这个，动作会明显发黏


def find(d, name):
    for e in EXTS:
        p = os.path.join(d, name + e)
        if os.path.exists(p):
            return p
    return None


def probe(path):
    c = cv2.VideoCapture(path)
    fps = c.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and 1 <= fps <= 240 else 24.0
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(c.get(3)), int(c.get(4))
    c.release()
    return fps, n, w, h


def frame(path, sec, fps):
    c = cv2.VideoCapture(path)
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    c.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(n - 1, int(round(sec * fps)))))
    ok, f = c.read()
    c.release()
    return f if ok else None


def curve(path, feat):
    """逐帧亮度曲线：mean = 全画面平均亮度；hi = 最亮 0.3% 像素的亮度（烛火、光点这种小光源）。"""
    c = cv2.VideoCapture(path)
    fps = c.get(cv2.CAP_PROP_FPS) or 24.0
    v = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        v.append(g.mean() if feat == 'mean' else np.percentile(g, 99.7))
    c.release()
    v = np.array(v, np.float32)
    return np.arange(len(v)) / fps, v


def align(ref_path, new_path, cue, win=1.5, step=1 / 96):
    """在新片子里找和原素材卡点前后最像的位置，返回 (新片里的卡点秒数, 相关系数)。"""
    rt, rv = curve(ref_path, cue['feat'])
    nt, nv = curve(new_path, cue['feat'])
    c0 = cue['t_ref']
    a, b = max(0.0, c0 - win), min(rt[-1], c0 + win)
    g = np.arange(a, b, step)
    tpl = np.interp(g, rt, rv)
    tpl = (tpl - tpl.mean()) / (tpl.std() + 1e-6)
    best = (None, -1.0)
    for c in np.arange(0.0, nt[-1] + 1e-9, step):
        tt = g - c0 + c
        m = (tt >= 0) & (tt <= nt[-1])          # 新片子开头/结尾可能比原素材短：只比重叠的部分
        if m.mean() < 0.6 or m.sum() * step < 1.0:
            continue
        x, y = tpl[m], np.interp(tt[m], nt, nv)
        if x.std() < 1e-3 or y.std() < 1e-3:
            continue
        r = float(np.mean((x - x.mean()) * (y - y.mean())) / (x.std() * y.std()))
        if r > best[1]:
            best = (float(c), r)
    return best


def ncc(a, b):
    a = cv2.cvtColor(cv2.resize(a, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
    b = cv2.cvtColor(cv2.resize(b, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


def baked_bars(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h = g.shape[0]
    k = max(1, int(h * .06))
    return g[:k].mean() < 4 and g[-k:].mean() < 4 and g[k:-k].mean() > 12


def plan(sh, D, fps, cue_t=None, cue=None):
    """按新片子的长度 D 算 src_in / speed；有卡点时让卡点落在原来的成片时间上。"""
    dur = sh['t1'] - sh['t0']
    si, sp = sh.get('src_in', 0.0), sh.get('speed', 1.0)
    Dm = D - 1.0 / fps
    if cue_t is not None:
        o = (cue['t_ref'] - si) / sp          # 卡点在这一镜里的成片偏移（秒）
        lim = [(Dm - cue_t) / (dur - o)]
        if o > 0:
            lim.append(cue_t / o)
        sp = min(sp, *lim)
        si = cue_t - o * sp
    elif si + dur * sp > Dm:
        si = max(0.0, min(si, Dm - dur * sp))
        if si + dur * sp > Dm:
            sp = (Dm - si) / dur
    return round(si, 3), round(sp, 3)


def font(sz):
    try:
        return ImageFont.truetype(f'{FONT_DIR}/sans/OTF/SimplifiedChinese/SourceHanSansSC-Medium.otf', sz)
    except OSError:
        return ImageFont.load_default()


def thumb(img, tw, th):
    if img is None:
        return Image.new('RGB', (tw, th), (40, 20, 20))
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).resize((tw, th), Image.LANCZOS)


def run(d, fix=False, manual=None):
    d = os.path.abspath(d)
    manual = manual or {}
    items = json.load(open(os.path.join(OUT, 'prompts.json'), encoding='utf-8'))['shots']
    shots = {s['id']: s for s in TL.SHOTS}
    known = {it['src'] for it in items}
    stray = sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, '*'))
                   if os.path.isfile(p) and os.path.splitext(p)[1].lower() in EXTS + ('.webm', '.avi', '.mkv')
                   and os.path.splitext(os.path.basename(p))[0] not in known)
    over, rows, sheet = {}, [], []
    n_ok = n_warn = n_bad = 0
    for it in items:
        sid, src = it['shot'], it['src']
        sh = shots[sid]
        p = find(d, src)
        if not p:
            rows.append((sid, src, '—', '没有，沿用原素材'))
            continue
        if p.endswith(('.jpg', '.png')):
            rows.append((sid, src, '静帧', '图片，按静帧推镜处理'))
            n_ok += 1
            continue
        fps, n, w, h = probe(p)
        D = n / fps
        warn, bad = [], []
        if n < 2:
            rows.append((sid, src, '读不出', '文件打不开或只有 1 帧'))
            n_bad += 1
            continue
        ar = w / h
        if ar < 1.2:
            bad.append(f'{w}×{h} 是竖屏/方形，裁成 16:9 会丢掉大半画面，重生成横屏')
        elif abs(ar - 16 / 9) > 0.03:
            warn.append(f'{w}×{h} 不是 16:9，会被裁满')
        if h < 1000:
            warn.append(f'{h}p 偏低，会被放大')
        f0 = frame(p, 0, fps)
        firstimg = cv2.imread(os.path.join(OUT, it['first']))
        sim = ncc(f0, firstimg) if f0 is not None and firstimg is not None else 0.0
        if sim < 0.5:
            warn.append(f'第 1 帧和首帧图不像（相关 {sim:.2f}），文件名放错了？')
        mid = frame(p, D / 2, fps)
        if mid is not None and baked_bars(mid):
            warn.append('画面自带上下黑边，会叠在遮幅上')
        cue_t, cue_note = None, ''
        if sid in CUES:
            cue = CUES[sid]
            if sid in manual:
                cue_t = manual[sid]
                cue_note = f"{cue['what']}：手动指定在第 {cue_t:.2f} 秒"
            else:
                ref = find(REF, src)
                c, r = align(ref, p, cue)
                if c is not None and r >= MIN_R:
                    cue_t = c
                    cue_note = f"{cue['what']}：自动找到第 {c:.2f} 秒（相关 {r:.2f}），对齐成片 {cue['film']:.2f} s"
                else:
                    cue_note = (f"{cue['what']}：没找到可靠位置（最像的是第 {c or 0:.2f} 秒，相关 {r:.2f}），"
                                f"看 _检查/总览.jpg 确认后用 --cue {sid}=秒数 指定")
                    warn.append(cue_note)
                    cue_note = ''
        si0, sp0 = sh.get('src_in', 0.0), sh.get('speed', 1.0)
        need = si0 + (sh['t1'] - sh['t0']) * sp0
        si, sp = plan(sh, D, fps, cue_t, CUES.get(sid))
        info = [f'{D:.2f} s', f'{fps:g} fps', f'{w}×{h}']
        if (si, sp) != (round(si0, 3), round(sp0, 3)):
            over[sid] = dict(src_in=si, speed=sp, why=cue_note or f'片长 {D:.2f} s，原设定要 {need:.2f} s')
            msg = f'src_in {si0:g}→{si:g}，speed {sp0:g}→{sp:g}'
            (warn if sp >= SLOW else bad).append(msg + ('' if sp >= SLOW else '：放得太慢，动作会发黏，建议重生成更长的'))
        status = '；'.join(bad + warn) if bad or warn else '可以用'
        if cue_note:
            status = (cue_note + '；' + status) if sid in over else (status + '（' + cue_note + '）')
        n_bad += bool(bad)
        n_warn += bool(warn) and not bad
        n_ok += not bad and not warn
        rows.append((sid, src, ' · '.join(info), status))
        dur = sh['t1'] - sh['t0']
        ts = [si, cue_t if cue_t is not None else si + .5 * dur * sp, si + dur * sp]
        sheet.append((sid, src, firstimg, f0, [frame(p, t, fps) for t in ts], ts))

    print(f'\n检查 {d}')
    print(f"{'镜号':<5}{'文件':<11}{'规格':<28}结论")
    for r in rows:
        print(f'{r[0]:<6}{r[1]:<12}{r[2]:<30}{r[3]}')
    if stray:
        print('\n不认识的文件（不会被用到，检查文件名）：' + '、'.join(stray))
    print(f'\n可以用 {n_ok} · 有提醒 {n_warn} · 有问题 {n_bad} · 没放 {sum(r[3].startswith("没有") for r in rows)}')

    tj = os.path.join(d, 'timing.json')
    if over:
        old = json.load(open(tj, encoding='utf-8')) if os.path.exists(tj) else None
        if fix and old is not None and not old.get('_auto'):
            print(f'\n{tj} 是手改过的（没有 "_auto": true），不覆盖。建议的改法：')
            print(json.dumps(over, ensure_ascii=False, indent=1))
        elif fix:
            json.dump(dict(_auto=True, _note='film/astra.py --check --fix 生成；手改后删掉 _auto 这一行，就不会再被覆盖', **over),
                      open(tj, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            print(f'\n已写入 {tj}（{len(over)} 镜），出片时自动生效')
        else:
            print('\n建议的补救（加 --fix 写进 timing.json）：')
            for k, v in over.items():
                print(f"  {k}: src_in={v['src_in']} speed={v['speed']}  ← {v['why']}")
    elif fix and os.path.exists(tj):
        old = json.load(open(tj, encoding='utf-8'))
        if old.get('_auto'):
            os.remove(tj)
            print(f'\n不需要补救，删掉了旧的 {tj}')

    if sheet:
        write_sheet(d, sheet)
    return n_bad


def write_sheet(d, sheet):
    tw, th, lab, gap = 288, 162, 150, 8
    cols = ['首帧图', '新片第 1 帧', '成片起点', '中点（S08/S11 为卡点）', '终点']
    W = lab + len(cols) * (tw + gap) + gap
    H = 50 + len(sheet) * (th + gap) + gap
    im = Image.new('RGB', (W, H), (14, 13, 12))
    dr = ImageDraw.Draw(im)
    fL, fS = font(22), font(16)
    for k, c in enumerate(cols):
        dr.text((lab + gap + k * (tw + gap), 18), c, font=fS, fill=(170, 165, 155))
    for i, (sid, src, first, f0, fr, ts) in enumerate(sheet):
        y = 50 + gap + i * (th + gap)
        dr.text((10, y + 4), sid, font=fL, fill=(236, 202, 135))
        dr.text((10, y + 36), src, font=fS, fill=(220, 216, 208))
        for k, (img, t) in enumerate(zip([first, f0] + fr, [None, 0.0] + ts)):
            x = lab + gap + k * (tw + gap)
            im.paste(thumb(img, tw, th), (x, y))
            if t is not None:
                dr.text((x + 6, y + th - 24), f'{t:.2f} s', font=fS, fill=(255, 255, 255))
    os.makedirs(os.path.join(d, '_检查'), exist_ok=True)
    out = os.path.join(d, '_检查', '总览.jpg')
    im.save(out, quality=85)
    print('总览图：' + out)
