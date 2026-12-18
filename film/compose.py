#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
《混沌·人类的追问》合成器：读 film/timeline.py，逐帧合成 1920×1080 / 24 fps。

  python3 film/compose.py                       # 全片 → build/video.mp4（无声，母带见 render.sh）
  python3 film/compose.py --from 50 --to 57     # 只渲一段预览
  python3 film/compose.py --stills 18.5,62,110  # 只导出几张静帧（检查版式）

画面素材目录：--plates（Kling 原始下载，最高画质）→ 找不到再用 assets/plates。
字体目录：环境变量 HUNDUN_FONTS（默认 .cache/fonts，由 tools/setup_models.sh 下载）。
"""
import os, sys, json, math, argparse, subprocess, functools
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'film'))
import timeline as TL

W, H, FPS = TL.W, TL.H, TL.FPS
NF = int(round(TL.DUR * FPS))
C = TL.CUE
SRC = os.path.join(ROOT, 'assets', 'source')
PLATE_DIRS = [os.path.join(ROOT, 'assets', 'plates')]
FONT_DIR = os.environ.get('HUNDUN_FONTS', os.path.join(ROOT, '.cache', 'fonts'))
GOLD = np.array([0.93, 0.79, 0.53], np.float32)
WHITE = np.array([1, 1, 1], np.float32)
cv2.setNumThreads(1)


# ----------------------------------------------------------------------------- 小工具
def clamp01(x):
    return 0.0 if x < 0 else (1.0 if x > 1 else x)


def lin(t, a, b):
    return clamp01((t - a) / (b - a)) if b > a else float(t >= a)


def eo(u):          # ease-out cubic
    return 1 - (1 - u) ** 3


def eio(u):         # ease-in-out sine
    return 0.5 - 0.5 * math.cos(math.pi * u)


def vis(t, a, b, fi=.15, fo=.15):
    if t < a or t > b:
        return 0.0
    return min(lin(t, a, a + fi), 1 - lin(t, b - fo, b))


# ----------------------------------------------------------------------------- 字体与文字精灵
@functools.lru_cache(None)
def font(face, weight, size):
    if face == 'serif':
        p = f'{FONT_DIR}/serif/OTF/SimplifiedChinese/SourceHanSerifSC-{weight}.otf'
    else:
        p = f'{FONT_DIR}/sans/OTF/SimplifiedChinese/SourceHanSansSC-{weight}.otf'
    return ImageFont.truetype(p, size)


def _premul(alpha, color):
    a = alpha[..., None]
    return np.concatenate([a * np.asarray(color, np.float32)[None, None, :], a], 2).astype(np.float32)


@functools.lru_cache(maxsize=1024)
def text_sprite(text, face='serif', weight='SemiBold', size=48, color=(1, 1, 1), track=0, glow=0.0,
                glow_color=(0.93, 0.79, 0.53), glow_amt=.55, shadow=.55, vertical=False, line_h=1.35):
    """返回 dict(rgba=预乘 RGBA float32, w, h, edges=每个字右边缘 x, pad)。"""
    f = font(face, weight, size)
    pad = int(size * .6 + glow * 3)
    asc, desc = f.getmetrics()
    lines = text.split('\n')
    if vertical:
        step = int(size * 1.18) + track
        w = size + 2 * pad
        h = step * len(text) + 2 * pad
        img = Image.new('L', (w, h), 0)
        d = ImageDraw.Draw(img)
        edges = []
        for i, ch in enumerate(text):
            cw = f.getlength(ch)
            d.text((pad + (size - cw) / 2, pad + i * step), ch, font=f, fill=255)
            edges.append((i + 1) * step)
    else:
        widths = [sum(f.getlength(ch) + track for ch in ln) - track for ln in lines]
        lh = int(size * line_h)
        w = int(max(widths) + 2 * pad + 2)
        h = int(lh * (len(lines) - 1) + asc + desc + 2 * pad)
        img = Image.new('L', (w, h), 0)
        d = ImageDraw.Draw(img)
        edges = []
        for li, ln in enumerate(lines):
            x = pad
            for ch in ln:
                d.text((x, pad + li * lh), ch, font=f, fill=255)
                x += f.getlength(ch) + track
                edges.append(x - pad)
    a = np.asarray(img, np.float32) / 255.0
    rgba = _premul(a, color)
    if shadow:
        sa = cv2.GaussianBlur(a, (0, 0), max(1.5, size / 14)) * shadow
        sh = _premul(sa, (0, 0, 0))
        sh = np.roll(sh, (int(size / 22) + 1, 0), (0, 1))
        rgba = rgba + sh * (1 - rgba[..., 3:4])
    if glow:
        ga = cv2.GaussianBlur(a, (0, 0), glow) * glow_amt
        gl = _premul(np.clip(ga * 2.2, 0, 1), glow_color)
        rgba = rgba + gl * (1 - rgba[..., 3:4])
    return dict(rgba=rgba.astype(np.float32), w=w, h=h, edges=edges, pad=pad, n=len(edges))


def over(frame, spr, x, y, alpha=1.0, anchor='lt', reveal=None, soft=24.0, scale=1.0, vertical=False):
    """把精灵合到画面上。anchor: l/c/r + t/m/b；reveal=已显示的字数（可带小数，逐字淡入）。"""
    if alpha <= 0.002:
        return
    rgba = spr['rgba']
    if reveal is not None:
        n = spr['n']
        if reveal <= 0:
            return
        if reveal < n:
            k = int(reveal)
            e0 = 0 if k == 0 else spr['edges'][k - 1]
            e1 = spr['edges'][min(k, n - 1)]
            cut = spr['pad'] + e0 + (e1 - e0) * (reveal - k)
            L = rgba.shape[0] if vertical else rgba.shape[1]
            xs = np.arange(L, dtype=np.float32)
            m = np.clip((cut - xs) / soft + .5, 0, 1)
            rgba = rgba * (m[:, None, None] if vertical else m[None, :, None])
    if scale != 1.0:
        rgba = cv2.resize(rgba, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    h, w = rgba.shape[:2]
    if anchor[0] == 'c':
        x -= w / 2
    elif anchor[0] == 'r':
        x -= w
    if anchor[1] == 'm':
        y -= h / 2
    elif anchor[1] == 'b':
        y -= h
    x0, y0 = int(round(x)), int(round(y))
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1, fy1 = min(W, x0 + w), min(H, y0 + h)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    s = rgba[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0] * alpha
    dst = frame[fy0:fy1, fx0:fx1]
    dst *= 1 - s[..., 3:4]
    dst += s[..., :3]


def place_text(frame, text, x, y, anchor='lt', alpha=1.0, reveal=None, soft=24.0, **kw):
    spr = text_sprite(text, **kw)
    over(frame, spr, x, y, alpha, anchor, reveal, soft=soft, vertical=kw.get('vertical', False))
    return spr


@functools.lru_cache(maxsize=64)
def image_sprite(path, height=None, width=None, radius=0, shadow=0.0, crop=None):
    im = Image.open(path).convert('RGBA')
    if crop:
        im = im.crop(crop)
    if height and not width:
        width = int(round(im.width * height / im.height))
    if width and not height:
        height = int(round(im.height * width / im.width))
    if width:
        im = im.resize((width, height), Image.LANCZOS)
    a = np.asarray(im, np.float32) / 255.0
    if radius:
        m = Image.new('L', im.size, 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, im.width - 1, im.height - 1], radius, fill=255)
        a[..., 3] *= np.asarray(m, np.float32) / 255.0
    rgba = np.concatenate([a[..., :3] * a[..., 3:4], a[..., 3:4]], 2)
    pad = 0
    if shadow:
        pad = int(shadow * 2.5)
        big = np.zeros((rgba.shape[0] + 2 * pad, rgba.shape[1] + 2 * pad, 4), np.float32)
        sa = np.zeros(big.shape[:2], np.float32)
        sa[pad:-pad, pad:-pad] = a[..., 3]
        sa = cv2.GaussianBlur(sa, (0, 0), shadow) * .65
        big[..., 3] = sa
        big = np.roll(big, int(shadow * .4), 0)
        big[pad:-pad, pad:-pad] = rgba + big[pad:-pad, pad:-pad] * (1 - rgba[..., 3:4])
        rgba = big
    return dict(rgba=rgba.astype(np.float32), w=rgba.shape[1], h=rgba.shape[0], pad=pad, edges=[], n=0)


@functools.lru_cache(maxsize=64)
def rect_sprite(w, h, radius, fill=(1, 1, 1, .08), stroke=None, stroke_w=2, accent=None):
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    f = tuple(int(c * 255) for c in fill)
    s = tuple(int(c * 255) for c in stroke) if stroke else None
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius, fill=f, outline=s, width=stroke_w if s else 0)
    if accent:
        d.rounded_rectangle([0, 0, 7, h - 1], 3, fill=tuple(int(c * 255) for c in accent))
    a = np.asarray(im, np.float32) / 255.0
    rgba = np.concatenate([a[..., :3] * a[..., 3:4], a[..., 3:4]], 2)
    return dict(rgba=rgba.astype(np.float32), w=w, h=h, pad=0, edges=[], n=0)


def rotate_sprite(spr, deg):
    rgba = spr['rgba']
    h, w = rgba.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(rgba, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    return dict(rgba=out, w=nw, h=nh, pad=0, edges=[], n=0)


# ----------------------------------------------------------------------------- 素材读取
def find_plate(name):
    for d in PLATE_DIRS:
        for ext in ('.mp4', '.mov', '.jpg', '.png'):
            p = os.path.join(d, name + ext)
            if os.path.exists(p):
                return p
    raise FileNotFoundError(name)


class Reader:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        # 素材自己的帧率：可灵出的是 24 fps，别的工具可能是 25 / 30 fps，按秒取帧才不会让卡点漂
        self.fps = fps if fps and 1 <= fps <= 240 else FPS
        self.pos = -1
        self.cache = {}

    def frame(self, i):
        i = max(0, min(self.n - 1, int(i)))
        if i in self.cache:
            return self.cache[i]
        if i <= self.pos or i > self.pos + 40:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            self.pos = i - 1
        last = None
        while self.pos < i:
            ok, f = self.cap.read()
            if not ok:
                break
            self.pos += 1
            self.cache[self.pos] = f
            last = f
            for k in [k for k in self.cache if k < self.pos - 3]:
                del self.cache[k]
        return self.cache.get(i, last if last is not None else self.cache[max(self.cache)])


READERS = {}
STILLS = {}


def src_image(name, s=0.0):
    """返回 BGR uint8 / float 图像。视频按时间取帧（非整数帧做帧混合）。"""
    p = find_plate(name)
    if p.endswith(('.jpg', '.png')):
        if name not in STILLS:
            STILLS[name] = cv2.imread(p, cv2.IMREAD_COLOR)
        return STILLS[name]
    if name not in READERS:
        READERS[name] = Reader(p)
    r = READERS[name]
    fi = s * r.fps
    i0 = int(math.floor(fi))
    w = fi - i0
    a = r.frame(i0)
    if w < .05 or i0 + 1 >= r.n:
        return a
    b = r.frame(i0 + 1)
    return cv2.addWeighted(a, 1 - w, b, w, 0)


def fit(img, z=1.0, cx=.5, cy=.5, dx=0.0, dy=0.0):
    sh, sw = img.shape[:2]
    s = max(W / sw, H / sh) * z
    M = np.float32([[s, 0, W / 2 - s * cx * sw + dx], [0, s, H / 2 - s * cy * sh + dy]])
    out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out, M


def to_f(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


# ----------------------------------------------------------------------------- 调色
GRADES = {
    #          gain RGB             lift RGB                 gamma sat  contrast  shadow tint            highlight tint
    'ink':    ((.98, 1.0, 1.03),  (.004, .008, .016),     1.0, .86, 1.08, (-.01, .004, .02), (.0, .0, .0)),
    'screen': ((.94, 1.0, 1.08),  (0, .006, .018),        .97, .92, 1.12, (-.01, .006, .025), (.0, .01, .02)),
    'cocoon': ((1.0, .98, 1.04),  (.004, 0, .014),        .98, 1.02, 1.10, (.0, .0, .02), (.01, .0, .02)),
    'map':    ((1.06, 1.0, .88),  (.006, .003, 0),        .96, .94, 1.12, (.0, .0, .0), (.03, .015, -.02)),
    'thread': ((1.02, 1.0, .98),  (0, .006, .014),        1.0, 1.0, 1.08, (-.015, .008, .03), (.035, .018, -.02)),
    'paint':  ((1.02, 1.0, .97),  (.0, .0, .0),           1.0, 1.0, 1.04, (.0, .0, .0), (.012, .006, -.01)),
    'warm':   ((1.05, 1.0, .92),  (.008, .004, 0),        1.0, .96, 1.05, (.0, .0, .0), (.02, .01, -.015)),
    'dawn':   ((1.04, 1.0, .95),  (.01, .006, .004),      1.02, 1.04, 1.03, (.0, .0, .01), (.02, .012, -.01)),
}


def grade(img, name):
    if not name:
        return img
    gain, lift, gamma, sat, con, sht, hit = GRADES[name]
    x = img * np.asarray(gain, np.float32) + np.asarray(lift, np.float32) * (1 - img)
    if gamma != 1.0:
        x = np.power(np.clip(x, 0, None), 1 / gamma)
    y = x @ np.array([.2126, .7152, .0722], np.float32)
    y3 = y[..., None]
    if sat != 1.0:
        x = y3 + (x - y3) * sat
    x = x + np.asarray(sht, np.float32) * (1 - y3) ** 2 + np.asarray(hit, np.float32) * y3 ** 2
    if con != 1.0:
        x = .5 + (x - .5) * con
    return np.clip(x, 0, 1.2).astype(np.float32)


# ----------------------------------------------------------------------------- 字幕
PUNCT = set('，。、：；？！—…「」“”')


def vo_char_clock(vid):
    """把一句旁白的每个字映射到成片时间：发声区间（扣掉停顿）按字数均分。"""
    vb = json.load(open(os.path.join(ROOT, 'assets', 'vo', 'vo_bounds.json')))[vid]
    vp = json.load(open(os.path.join(ROOT, 'assets', 'vo', 'vo_phr.json')))[vid]
    f0 = dict(TL.VO)[vid] - vb['on']
    gaps = [g for g in vp.get('gaps', []) if vp['on'] < g[0] < vp['off']]
    segs, t = [], vp['on']
    for g0, g1 in gaps:
        segs.append((t, g0))
        t = g1
    segs.append((t, vp['off']))
    total = sum(b - a for a, b in segs)
    chars = [c for c in vp['text'] if c not in PUNCT]
    n = len(chars)

    def at(u):               # 发声时间 u∈[0,total] → 成片时间
        for a, b in segs:
            if u <= b - a + 1e-6:
                return f0 + a + u
            u -= b - a
        return f0 + segs[-1][1]
    return vp, n, total, at, [(f0 + a, f0 + b) for a, b in segs]


def build_subs():
    subs = []
    for vid, on in TL.VO:
        if vid in TL.VO_NO_SUB:
            continue
        vp, n, total, at, segs = vo_char_clock(vid)
        parts = []
        for p in vp['parts']:
            p = p.replace('—', '')
            if parts and not p.strip('，。'):
                continue
            parts.append(p)
        groups, cur = [], ''
        for p in parts:
            plen = len([c for c in p if c not in PUNCT])
            clen = len([c for c in cur if c not in PUNCT])
            if cur and (clen + plen > 13 or cur.endswith(('。', '？'))):
                groups.append(cur)
                cur = ''
            cur += p
        groups.append(cur)
        k = 0
        spans = []
        for g in groups:
            m = len([c for c in g if c not in PUNCT])
            a = at(k * total / n)
            b = at((k + m) * total / n - 1e-3)
            for s0, s1 in segs:      # 吸附到真实的停顿边界
                if abs(a - s0) < .35:
                    a = s0
                if abs(b - s1) < .35:
                    b = s1
            spans.append([a, b, g])
            k += m
        for i, (a, b, g) in enumerate(spans):
            nxt = spans[i + 1][0] if i + 1 < len(spans) else b + .5
            txt = g.rstrip('，。、').replace('，', '  ').replace('：', '  ').replace('。', '  ').strip()
            txt = txt.replace('二零二七', '2027')
            e = min(nxt - .05, b + .45)
            if a < C['paint0'] < e:      # 画作段有自己的字，不压字幕
                e = C['paint0'] - .02
            subs.append((a - .06, e, txt))
    subs.sort()
    for i in range(len(subs) - 1):       # 相邻两句不重叠
        a, b, txt = subs[i]
        subs[i] = (a, min(b, subs[i + 1][0] - .04), txt)
    return subs


SUBS = None


def draw_subs(frame, t):
    for a, b, txt in SUBS:
        if a <= t <= b:
            al = vis(t, a, b, .10, .12)
            if t < C['hit']:
                y = H - letterbox_bar(t) / 2
            else:
                y = 978
            place_text(frame, txt, W / 2, y, 'cm', al, face='serif', weight='Medium', size=40, track=3, shadow=.8)


# ----------------------------------------------------------------------------- 画幅
def aspect_at(t):
    pts = TL.ASPECT
    for (t0, a0), (t1, a1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            u = eio(lin(t, t0, t1)) if a0 != a1 else 0
            return a0 + (a1 - a0) * u
    return pts[-1][1]


def letterbox_bar(t):
    a = aspect_at(t)
    return max(0.0, (H - W / a) / 2)


# ----------------------------------------------------------------------------- 程序生成镜头
RNG = np.random.default_rng(7)
PART = RNG.uniform(-1, 1, (1400, 2)).astype(np.float32) * np.array([2.2, 1.3], np.float32)
PARZ = RNG.uniform(0, 1, 1400).astype(np.float32)


def proc_rewind(t, shot, ctx):
    t0, t1 = shot['t0'], shot['t1']
    u = lin(t, t0, t1)
    hw, hh = W // 2, H // 2
    canvas = np.zeros((hh, hw, 3), np.float32)
    yy, xx = np.mgrid[0:hh, 0:hw].astype(np.float32)
    r = np.sqrt(((xx - hw / 2) / hw) ** 2 + ((yy - hh / 2) / hh) ** 2)
    canvas += (np.exp(-r * 3.2)[..., None] * np.array([.10, .07, .03], np.float32))
    prog = eo(lin(t, t0 + .05, t1 - .25))
    offset = prog * 9.0
    depth = 1.0
    z = (PARZ + offset) % depth
    zz = .06 + z * 2.0
    z2 = zz + .05 + .25 * (1 - prog)
    f = hw * .35
    x1 = hw / 2 + PART[:, 0] / zz * f * .5
    y1 = hh / 2 + PART[:, 1] / zz * f * .5
    x2 = hw / 2 + PART[:, 0] / z2 * f * .5
    y2 = hh / 2 + PART[:, 1] / z2 * f * .5
    bright = np.clip(.9 - z * .8, 0, 1) * (.35 + .65 * (1 - prog))
    for i in range(len(PART)):
        if bright[i] < .03:
            continue
        b = float(bright[i])
        col = (b * .95, b * .78, b * .45) if i % 3 else (b * .7, b * .75, b * .8)
        cv2.line(canvas, (int(x1[i]), int(y1[i])), (int(x2[i]), int(y2[i])), col, 1, cv2.LINE_AA)
    # 金色螺旋线：时间的线
    zs = np.linspace(.12, 3.0, 220)
    ph = 6.0 * zs + 7.0 * prog + 1.0
    R = .35
    px = hw / 2 + R * np.cos(ph) / zs * f * .5
    py = hh / 2 + R * np.sin(ph) / zs * f * .5
    pts = np.stack([px, py], 1).astype(np.int32)
    th = np.zeros_like(canvas)
    cv2.polylines(th, [pts], False, (1.0, .82, .5), 2, cv2.LINE_AA)
    glow = cv2.GaussianBlur(th, (0, 0), 6)
    # 年份所在的中心区域把螺旋线压暗，让数字读得清
    m = CACHE.get('rw_mask')
    if m is None:
        e = ((xx - hw / 2) / 250.0) ** 2 + ((yy - (hh / 2 - 8)) / 82.0) ** 2
        m = CACHE['rw_mask'] = (.18 + .82 * np.clip((e - .6) / .8, 0, 1))[..., None].astype(np.float32)
    canvas += (th * .9 + glow * 1.6) * m
    canvas += cv2.GaussianBlur(canvas, (0, 0), 3) * .5
    img = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_LINEAR)
    # 从爆闪中出来
    img += (1 - img) * (1 - lin(t, t0, t0 + .45)) ** 2
    yr = int(round(2026 - (2026 - 1112) * eo(lin(t, t0 + .15, t1 - .3))))
    al = lin(t, t0 + .1, t0 + .4)
    halo = text_sprite(f'{yr}', face='serif', weight='Light', size=210, track=18, color=(0, 0, 0), glow=26,
                       glow_color=(0, 0, 0), glow_amt=1.0, shadow=0)
    over(img, halo, W / 2, H / 2 - 30, al * .85, 'cm')
    place_text(img, f'{yr}', W / 2, H / 2 - 30, 'cm', al, face='serif', weight='Light', size=210, track=18,
               glow=18, glow_amt=.45, shadow=0)
    if t > t1 - .3:
        img += (1 - img) * lin(t, t1 - .3, t1) ** 3 * .8
    return img


STROBE_SEQ = [6, 2, 9, 0, 11, 4, 7, 1, 10, 3, 8, 5]


def strobe_switches():
    ts = [C['strobe']]
    g = 3 / FPS
    while ts[-1] < C['y2027']:
        ts.append(ts[-1] + g)
        g = max(1 / FPS, g * .9)
    return ts


SW = None


def proc_strobe(t, shot, ctx):
    if t < C['y2027']:
        k = max(0, np.searchsorted(SW, t, 'right') - 1)
        j = STROBE_SEQ[k % 12]
        src, year, credit, q, theme = TL.PAINTINGS[j]
        u = lin(t, C['strobe'], C['y2027'])
        img = src_image(src, .6 + (k % 7) * .3)
        jx, jy = RNG.uniform(-40, 40, 2) * u
        f, _ = fit(img, 1.12 + .25 * u, .5, .5, jx, jy)
        img = grade(to_f(f), 'paint') * (.62 - .2 * u)
        if u > .3:          # 色散
            s = int(6 * u)
            img[..., 0] = np.roll(img[..., 0], s, 1)
            img[..., 2] = np.roll(img[..., 2], -s, 1)
        yr = int(round(1889 + (2027 - 1889) * (lin(t, C['strobe'], C['y2027'] - .05) ** 2.2)))
        place_text(img, f'{yr}', W / 2, H / 2 - 20, 'cm', 1.0, face='serif', weight='ExtraLight', size=230, track=20,
                   glow=20, glow_amt=.45, shadow=.4)
        return img
    img = np.zeros((H, W, 3), np.float32)
    u = lin(t, C['y2027'], C['product'])
    img += (1 - lin(t, C['y2027'], C['y2027'] + .25)) ** 2 * .9
    sc = 1.0 + .035 * eo(u)
    spr = text_sprite('2027', face='serif', weight='ExtraLight', size=230, color=tuple(GOLD), track=20, glow=26, glow_amt=.7, shadow=0)
    over(img, spr, W / 2, H / 2 - 20, 1.0, 'cm', scale=sc)
    place_text(img, '年 度 追 问', W / 2, H / 2 + 158, 'cm', lin(t, C['y2027'] + .25, C['y2027'] + .6),
               face='sans', weight='Light', size=30, track=14, color=(.85, .82, .76), shadow=0)
    return img


def cover_path(i):
    names = sorted(os.listdir(os.path.join(SRC, 'covers')))
    return os.path.join(SRC, 'covers', names[i])


COVER_CROP = (14, 200, 806, 1395)


def proc_covers(t, shot, ctx):
    t0, t1 = shot['t0'], shot['t1']
    u = lin(t, t0, t1)
    img = np.zeros((H, W, 3), np.float32) + np.array([.035, .03, .026], np.float32)
    cw = 236
    ch = int(round(cw * (COVER_CROP[3] - COVER_CROP[1]) / (COVER_CROP[2] - COVER_CROP[0])))
    gx, gy = 30, 34
    tw = 6 * cw + 5 * gx
    ox = (W - tw) / 2
    oy = (H - (2 * ch + gy)) / 2 - 8
    zoom = 1.0 + .04 * u
    q = eio(lin(t, t1 - 1.0, t1))          # 一月封面放大、移到右侧
    for i in list(range(1, 12)) + [0]:      # 一月那张最后画，放大时压在最上面
        land = TL.COVER_T0 + TL.COVER_STEP * i
        p = eo(lin(t, land, land + .38))
        if p <= 0:
            continue
        r, c = divmod(i, 6)
        x = ox + c * (cw + gx) + cw / 2
        y = oy + r * (ch + gy) + ch / 2 - 40 * (1 - p)
        x = W / 2 + (x - W / 2) * zoom
        y = H / 2 + (y - H / 2) * zoom
        sc = (1.12 - .12 * p) * zoom
        al = p
        if i == 0 and q > 0:
            tx, ty, ts = 1390, 540, 760 / ch
            x, y, sc = x + (tx - x) * q, y + (ty - y) * q, sc + (ts - sc) * q
        elif q > 0:
            al *= 1 - .85 * q
        if i == 0 and q > 0:
            spr = image_sprite(cover_path(0), height=760, radius=12, shadow=18, crop=COVER_CROP)
            s2 = sc * ch / 760
        else:
            spr = image_sprite(cover_path(i), height=ch, radius=8, shadow=12, crop=COVER_CROP)
            s2 = sc
        over(img, spr, x, y, al, 'cm', scale=s2)
    place_text(img, '2027  ·  年度追问  ·  12 期', W / 2, 92, 'cm', lin(t, t0 + .3, t0 + .8) * (1 - q),
               face='sans', weight='Light', size=26, track=8, color=tuple(GOLD), shadow=0)
    return img


def jan_cover_sprite():
    names = sorted(os.listdir(os.path.join(SRC, 'covers')))
    return image_sprite(os.path.join(SRC, 'covers', names[0]), height=760, radius=12, shadow=18, crop=COVER_CROP)


def proc_product(t, shot, ctx):
    t0, t1 = shot['t0'], shot['t1']
    pb = TL.PRODUCT_BEATS
    bg = src_image('p01', .6 + (t - t0) * .25)
    f, _ = fit(bg, 1.15, .5, .5)
    small = cv2.resize(f, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 4)
    img = to_f(cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)) * .30
    img = grade(img, 'warm')
    # 右侧：一月封面 → 四本书
    jc = jan_cover_sprite()
    ca = 1 - lin(t, pb['books'] - .05, pb['books'] + .25)
    over(img, jc, 1390, 540, ca, 'cm')
    for j, (name, fn) in enumerate(TL.JAN_BOOKS):
        land = pb['books'] + j * .12
        p = eo(lin(t, land, land + .45))
        if p <= 0:
            continue
        b = image_sprite(os.path.join(SRC, 'books', fn + '.jpg'), height=450, radius=4, shadow=14)
        ang = (-10, -3.5, 3.5, 10)[j]
        rb = rotate_sprite(b, ang * p)
        x = 1390 + (-330, -110, 110, 330)[j] * p
        y = 560 + 90 * (1 - p) + abs(ang) * 3
        over(img, rb, x, y, p, 'cm')
    # 左侧文字
    X = 150
    place_text(img, 'No.01  ·  经济与周期', X, 196, 'lb', vis(t, t0, t1 + 1, .3), face='sans', weight='Regular', size=26,
               track=6, color=tuple(GOLD), shadow=0)
    s1 = text_sprite('一个月', face='serif', weight='SemiBold', size=76, track=6)
    over(img, s1, X - s1['pad'], 214, lin(t, pb['month'], pb['month'] + .2))
    s2 = text_sprite('·  一个问题', face='serif', weight='SemiBold', size=76, track=6)
    over(img, s2, X - s1['pad'] + s1['edges'][-1] + 18, 214, lin(t, pb['question'], pb['question'] + .2))
    qtxt = TL.JAN_QUESTION
    qs = text_sprite(qtxt, face='serif', weight='Regular', size=40, track=3, color=(.92, .9, .86), line_h=1.5)
    qa = lin(t, pb['question'] + .25, pb['question'] + .7)
    over(img, qs, X - qs['pad'], 340, qa)
    cards = [('学者  ·  讲规律', pb['scholar']), ('创业者  ·  讲实践', pb['founder']), ('四本书  ·  读透', pb['books'])]
    for k, (txt, ts) in enumerate(cards):
        p = eo(lin(t, ts, ts + .35))
        if p <= 0:
            continue
        y = 520 + k * 118
        rs = rect_sprite(600, 94, 14, fill=(1, 1, 1, .07), stroke=(1, 1, 1, .18), stroke_w=1, accent=(.93, .79, .53, 1))
        over(img, rs, X - 30 * (1 - p), y, p)
        place_text(img, txt, X + 40 - 30 * (1 - p), y + 47, 'lm', p, face='serif', weight='Medium', size=40, track=4, shadow=0)
    return img


def proc_chat(t, shot, ctx):
    """片头是拇指在刷信息流；这里是同一块屏幕，换成了一次提问。"""
    t0, t1 = shot['t0'], shot['t1']
    ch = TL.CHAT
    INK, MUTE, AMBER = (.13, .12, .11), (.55, .53, .49), (.93, .70, .24)
    bg = cv2.imread(os.path.join(SRC, 'key', '追问之书_四卷.jpg'))
    f, _ = fit(bg, 1.2 + .03 * lin(t, t0, t1), .5, .5)
    small = cv2.GaussianBlur(cv2.resize(f, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 6)
    img = grade(to_f(cv2.resize(small, (W, H))), 'warm') * .30
    p = eo(lin(t, t0, t0 + .45))
    PW, PH = 680, 830
    px, py = (W - PW) / 2, 92 + 36 * (1 - p)
    over(img, rect_sprite(PW + 24, PH + 24, 62, fill=(.08, .07, .06, 1)), px - 12, py - 12, p)     # 机身
    over(img, rect_sprite(PW, PH, 52, fill=(.975, .962, .935, 1)), px, py, p)                    # 屏幕
    # 头部
    over(img, image_sprite(os.path.join(SRC, 'key', '小馄饨.png'), height=76, radius=38), px + 38, py + 40, p)
    place_text(img, '小馄饨', px + 132, py + 44, 'lt', p, face='sans', weight='Medium', size=36, color=INK, shadow=0)
    place_text(img, '陪你继续追问', px + 132, py + 90, 'lt', p, face='sans', weight='Regular', size=24, color=MUTE, shadow=0)
    over(img, rect_sprite(PW - 76, 2, 1, fill=(0, 0, 0, .08)), px + 38, py + 148, p)
    # 输入框
    IH = 88
    iy = py + PH - 36 - IH
    over(img, rect_sprite(PW - 76, IH, 44, fill=(1, 1, 1, 1), stroke=(0, 0, 0, .10), stroke_w=2), px + 38, iy, p)
    typed = ch['user']
    n = len(typed)
    k = n * lin(t, ch['type0'], ch['type1'])
    if t < ch['type0']:
        place_text(img, '说说你正在纠结的事…', px + 76, iy + IH / 2, 'lm', p * .9, face='sans', weight='Regular', size=32,
                   color=(.68, .66, .62), shadow=0)
    elif t < ch['send']:
        spr = place_text(img, typed, px + 76, iy + IH / 2, 'lm', 1.0, reveal=k, soft=10, face='sans', weight='Regular', size=36,
                         color=INK, shadow=0)
        kk = max(0, min(n, int(math.ceil(k))))
        cx = px + 76 + (spr['edges'][kk - 1] if kk > 0 else 0) + 3
        if t < ch['type1'] or int(t * 3) % 2 == 0:
            over(img, rect_sprite(3, 40, 1, fill=AMBER + (1,)), cx, iy + IH / 2 - 20, 1.0)
    over(img, rect_sprite(64, 64, 32, fill=AMBER + (1,)), px + PW - 38 - 76, iy + 12, p)
    place_text(img, '↑', px + PW - 38 - 44, iy + IH / 2, 'cm', p, face='sans', weight='Bold', size=34, color=(1, 1, 1), shadow=0)
    # 用户气泡
    if t >= ch['send']:
        q = eo(lin(t, ch['send'], ch['send'] + .25))
        us = text_sprite(typed, face='sans', weight='Medium', size=38, color=(1, 1, 1), shadow=0)
        bw = int(us['edges'][-1] + 68)
        by = py + 196 + 30 * (1 - q)
        over(img, rect_sprite(bw, 86, 30, fill=(.17, .16, .15, 1)), px + PW - 38 - bw, by, q)
        over(img, us, px + PW - 38 - bw + 34 - us['pad'], by + 43, q, 'lm')
    # 小馄饨：输入中… → 逐字回复
    ay = py + 330
    BX = px + 124
    if t >= ch['dots0']:
        q = eo(lin(t, ch['dots0'], ch['dots0'] + .2))
        over(img, image_sprite(os.path.join(SRC, 'key', '小馄饨.png'), height=64, radius=32), px + 38, ay, q)
        if t < ch['reply0']:
            over(img, rect_sprite(140, 76, 30, fill=(.98, .92, .74, 1)), BX, ay, q)
            for d in range(3):
                ph = (t * 3.0 - d * .25) % 1.0
                yy = ay + 38 - 8 * max(0, math.sin(ph * math.pi * 2))
                over(img, rect_sprite(14, 14, 7, fill=(.58, .47, .26, 1)), BX + 36 + d * 26, yy - 7, q)
        else:
            lines = ['先别急着选。', '这件事里，', '你真正害怕失去的是什么？']
            weights = ['Regular', 'Regular', 'Medium']
            LH = 56
            bw = int(max(text_sprite(l, face='sans', weight=w, size=36, shadow=0)['edges'][-1] for l, w in zip(lines, weights)) + 64)
            bh = LH * len(lines) + 40
            over(img, rect_sprite(bw, bh, 30, fill=(.98, .92, .74, 1)), BX, ay, 1.0)
            k2 = sum(len(l) for l in lines) * lin(t, ch['reply0'], ch['reply1'])
            shown = 0
            for li, (l, w) in enumerate(zip(lines, weights)):
                kk = min(len(l), max(0.0, k2 - shown))
                ls = text_sprite(l, face='sans', weight=w, size=36, color=INK, shadow=0)
                over(img, ls, BX + 32 - ls['pad'], ay + 20 + li * LH + 28, 1.0, 'lm', reveal=kk, soft=10)
                shown += len(l)
    return img


PROC = dict(rewind=proc_rewind, strobe=proc_strobe, covers=proc_covers, product=proc_product, chat=proc_chat,
            book=lambda t, shot, ctx: proc_book(t, shot))


# ----------------------------------------------------------------------------- 镜头渲染
FOCUS = dict(p04=(.505, .47), p03=(.47, .6))
STILL_Z = dict(p04=(1.28, 1.42), p03=(1.04, 1.14))


def shot_at(t):
    for s in TL.SHOTS:
        if s['t0'] <= t < s['t1']:
            return s
    return TL.SHOTS[-1]


def render_plate(shot, t, ctx):
    kind = shot['kind']
    if kind == 'black':
        return np.zeros((H, W, 3), np.float32)
    if kind == 'proc':
        return PROC[shot['proc']](t, shot, ctx)
    u = lin(t, shot['t0'], shot['t1'])
    src = shot['src']
    z0, z1 = STILL_Z.get(src, shot.get('zoom', (1, 1)))
    z = z0 + (z1 - z0) * u
    cx, cy = FOCUS.get(src, (.5, .5))
    s = shot.get('src_in', 0) + (t - shot['t0']) * shot.get('speed', 1.0)
    img = src_image(src, s)
    f, M = fit(img, z, cx, cy)
    ctx['M'] = M
    ctx['src_wh'] = (img.shape[1], img.shape[0])
    out = grade(to_f(f), shot.get('grade'))
    if shot.get('fade_in'):
        out *= eio(lin(t, shot['t0'], shot['t0'] + shot['fade_in']))
    return out


XFADE = {'S19': .35, 'S21': .6}


def render_base(t, ctx):
    shot = shot_at(t)
    ctx['shot'] = shot
    img = render_plate(shot, t, ctx)
    xf = XFADE.get(shot['id'])
    if xf and t < shot['t0'] + xf:
        i = TL.SHOTS.index(shot)
        prev = render_plate(TL.SHOTS[i - 1], t, {})
        a = eio(lin(t, shot['t0'], shot['t0'] + xf))
        img = prev * (1 - a) + img * a
    return img


# ----------------------------------------------------------------------------- 叠加层
def ov_hook(img, t):
    ev = TL.TITLES[0]
    if not (ev['t0'] <= t <= ev['t1'] + .1):
        return
    if 'V04P' not in CACHE:
        vp = json.load(open(os.path.join(ROOT, 'assets', 'vo', 'vo_phr.json')))['V04']
        vb = json.load(open(os.path.join(ROOT, 'assets', 'vo', 'vo_bounds.json')))['V04']
        f0 = dict(TL.VO)['V04'] - vb['on']
        st = [f0 + vp['on']] + [f0 + g[1] for g in vp['gaps']]
        en = [f0 + g[0] for g in vp['gaps']] + [f0 + vp['off']]
        CACHE['V04P'] = list(zip(st, en, vp['parts']))
    P = CACHE['V04P']
    img *= 1 - .38 * vis(t, ev['t0'] - .2, ev['t1'] + .1, .3, .2)
    l1, l2 = ev['lines']
    off = ev['t1'] + .1
    a = 1 - lin(t, ev['t1'] - .05, off)
    # 每个分句在自己的发声区间里逐字出现（字随声走）
    k1 = len(l1) * lin(t, P[0][0], P[0][1])
    n2a = len(P[1][2])
    k2 = n2a * lin(t, P[1][0], P[1][1]) + (len(l2) - n2a) * lin(t, P[2][0], P[2][1])
    place_text(img, l1, W / 2, 470, 'cm', a, reveal=k1, soft=30, face='serif', weight='Heavy', size=88, track=6, shadow=.7)
    spr = text_sprite(l2, face='serif', weight='Heavy', size=88, track=6, shadow=.7)
    if t > P[2][0] + .25:   # “刷我” 的色散抖动
        g = lin(t, P[2][0] + .25, P[2][0] + .55)
        dx = int(5 * g + 3 * math.sin(t * 90))
        red = dict(spr)
        red['rgba'] = spr['rgba'] * np.array([1, 0, 0, .6], np.float32)
        cyn = dict(spr)
        cyn['rgba'] = spr['rgba'] * np.array([0, 1, 1, .6], np.float32)
        over(img, red, W / 2 - dx, 600, a * .8, 'cm', reveal=k2, soft=30)
        over(img, cyn, W / 2 + dx, 600, a * .8, 'cm', reveal=k2, soft=30)
    over(img, spr, W / 2, 600, a, 'cm', reveal=k2, soft=30)


CACHE = {}
CHIPS = ['猜你喜欢', '为你推荐', '大家都在看', '相似内容', '你可能也喜欢', '热门', '根据你的浏览', '再看一个']


def ov_chips(img, t):
    if not (22.0 <= t < C['cocoon'] + 5.0):
        return
    cx, cy = W / 2, H / 2 - 10
    for k, label in enumerate(CHIPS):
        ta = 22.0 + k * TL.BEAT / 2
        if t < ta:
            continue
        age = t - ta
        p = eo(lin(t, ta, ta + .22))
        ang = (k * 2.39996 + .6) % (2 * math.pi)
        r0 = 470 + 60 * (k % 3)
        r = r0 * (1 - .55 * eio(min(1, age / 4.2)))
        x = cx + r * math.cos(ang) * 1.35
        y = cy + r * math.sin(ang) * .8
        a = p * (1 - lin(t, 25.6 + k * .06, 26.55))
        f = font('sans', 'Medium', 30)
        tw = int(f.getlength(label) + 2 * 2)
        chip = rect_sprite(tw + 76, 58, 29, fill=(1, 1, 1, .12), stroke=(1, 1, 1, .45), stroke_w=2)
        sc = .7 + .3 * p + .06 * math.sin(age * 3 + k)
        over(img, chip, x, y, a, 'cm', scale=sc)
        dot = rect_sprite(10, 10, 5, fill=(1, .45, .55, 1))
        over(img, dot, x - (tw + 76) * sc / 2 + 24 * sc, y - 5 * sc, a, 'lt', scale=sc)
        s = text_sprite(label, face='sans', weight='Medium', size=30, track=2, shadow=0)
        over(img, s, x + 8 * sc, y, a, 'cm', scale=sc)


def ov_vertical(img, t):
    ev = TL.TITLES[2]
    if not (ev['t0'] <= t <= ev['t1']):
        return
    times = [43.80, 44.02, 44.65, 44.86, 45.07]
    k = sum(eo(lin(t, a, a + .3)) for a in times)
    a = 1 - lin(t, ev['t1'] - .2, ev['t1'])
    place_text(img, ev['text'], 1560, 176, 'ct', a, reveal=k, soft=60, face='serif', weight='SemiBold', size=88,
               color=tuple(GOLD), glow=14, glow_amt=.55, shadow=.5, vertical=True)


def ov_center(img, t):
    ev = TL.TITLES[3]
    if ev['t0'] <= t <= ev['t1']:
        a = lin(t, ev['t0'], ev['t0'] + .25)
        sc = 1.0 + .03 * lin(t, ev['t0'], ev['t1'])
        spr = text_sprite(ev['text'], face='serif', weight='SemiBold', size=66, track=8, shadow=.8)
        over(img, spr, W / 2, 372, a, 'cm', scale=sc)


def ov_flash(img, t):
    h = C['hit']
    if h - 1 / FPS <= t < h + .6:
        f = 1.0 if t < h + 1.5 / FPS else math.exp(-(t - h) / .16)
        img += (1 - img) * f


def ov_painting(img, t, ctx):
    sh = ctx['shot']
    if not sh['id'].startswith('P'):
        return
    t0, t1 = sh['t0'], sh['t1']
    # 底部渐暗，托住文字
    g = CACHE.get('grad')
    if g is None:
        yy = np.linspace(0, 1, H, dtype=np.float32)
        g = np.clip((yy - .62) / .38, 0, 1) ** 1.6 * .62
        CACHE['grad'] = g[:, None, None]
        g = CACHE['grad']
    img *= 1 - g
    src = sh['src']
    if 'M' in ctx:
        # 下面的坐标量在原始定帧（2720×1536）上；换成别的尺寸的素材（比如 Astra 出的 1080p 视频）时按比例换算
        sw, shh = ctx.get('src_wh', (2720, 1536))
        Mr = ctx['M'].copy()
        Mr[:, 0] *= sw / 2720.0
        Mr[:, 1] *= shh / 1536.0
    if src == 'p04' and 'M' in ctx:          # 维特鲁威人：金色几何线描
        M = Mr
        pr = eio(lin(t, t0 + .1, t1 - .25))
        layer = np.zeros((H, W, 3), np.float32)
        cx, cy, r = 1375, 649, 464
        n = 180
        th = np.linspace(-math.pi / 2, -math.pi / 2 + 2 * math.pi * pr, max(2, int(n * pr)))
        pts = np.stack([cx + r * np.cos(th), cy + r * np.sin(th), np.ones_like(th)], 1) @ M.T
        cv2.polylines(layer, [pts.astype(np.int32)], False, (1.0, .8, .45), 2, cv2.LINE_AA)
        sq = np.array([[985, 1112], [985, 340], [1775, 340], [1775, 1112], [985, 1112]], np.float32)
        seg = pr * 4
        pts2 = [sq[0]]
        for i in range(4):
            if seg <= i:
                break
            a = min(1.0, seg - i)
            pts2.append(sq[i] + (sq[i + 1] - sq[i]) * a)
        pts2 = np.hstack([np.array(pts2), np.ones((len(pts2), 1))]) @ M.T
        cv2.polylines(layer, [pts2.astype(np.int32)], False, (1.0, .8, .45), 2, cv2.LINE_AA)
        img += layer * .85 + cv2.GaussianBlur(layer, (0, 0), 5) * 1.2
    if src == 'p03' and 'M' in ctx:          # 气泵实验：烛光摇曳
        M = Mr
        x, y = (np.array([1397, 1060, 1.0]) @ M.T)
        fl = .75 + .25 * math.sin(t * 23) * math.sin(t * 7.3 + 1) + .08 * math.sin(t * 41)
        yy, xx = np.ogrid[0:H, 0:W]
        d2 = ((xx - x) ** 2 + (yy - y) ** 2) / (420.0 ** 2)
        img += (np.exp(-d2)[..., None] * np.array([.10, .06, .02], np.float32) * fl).astype(np.float32)
        img *= .97 + .03 * fl
    i = int(sh['id'][1:]) - 1
    year, credit, q, theme = sh['year'], sh['credit'], sh['question'], sh['theme']
    a = vis(t, t0, t1 + .01, .12, .0)
    rule_y = 985
    rp = eo(lin(t, t0 + .02, t0 + .5))
    rl = rect_sprite(max(2, int(1700 * rp)), 2, 1, fill=(.93, .79, .53, .8))
    over(img, rl, 110, rule_y, a)
    ys = text_sprite(year, face='serif', weight='ExtraLight', size=118, track=10, color=tuple(GOLD), glow=10, glow_amt=.35, shadow=.5)
    over(img, ys, 110 - ys['pad'], rule_y - 12 + 8 * (1 - rp), a, 'lb')
    place_text(img, credit, 112, rule_y + 20, 'lt', a * .8, face='sans', weight='Light', size=24, track=3, shadow=.6)
    place_text(img, theme, 1810, rule_y + 20, 'rt', a * .9, face='sans', weight='Regular', size=24, track=8,
               color=tuple(GOLD), shadow=.6)
    k = len(q) * lin(t, t0 + .08, t0 + .5)
    place_text(img, q, 1810, rule_y - 24, 'rb', a, reveal=k, soft=34, face='serif', weight='SemiBold', size=54, track=4, shadow=.85)


def ov_book(img, t, ctx):
    sh = ctx['shot']
    if sh['id'] != 'S18':
        return


def ov_titles(img, t):
    ti = TL.TITLES[4]
    st = TL.TITLES[5]
    cr = TL.TITLES[6]
    if ti['t0'] <= t <= ti['t1']:
        a = eio(lin(t, ti['t0'], ti['t0'] + .9)) * (1 - eio(lin(t, C['stinger'] - .45, C['stinger'])))
        if a > 0:
            img *= 1 - .25 * a
            spr = text_sprite(ti['text'], face='serif', weight='Bold', size=96, track=16, glow=22, glow_color=(1, .86, .62), glow_amt=.5, shadow=.6)
            sc = 1.0 + .02 * lin(t, ti['t0'], C['stinger'])
            blur = 1 - lin(t, ti['t0'], ti['t0'] + .7)
            if blur > .02:
                b = dict(spr)
                k = int(1 + blur * 14) * 2 + 1
                b['rgba'] = cv2.GaussianBlur(spr['rgba'], (k, k), 0)
                over(img, b, W / 2, 500, a, 'cm', scale=sc)
            else:
                over(img, spr, W / 2, 500, a, 'cm', scale=sc)
            place_text(img, ti['sub'], W / 2, 610, 'cm', a * lin(t, ti['t0'] + .5, ti['t0'] + 1.2), face='sans', weight='Light',
                       size=28, track=12, color=(.96, .92, .84), shadow=.5)
    if st['t0'] <= t <= st['t1'] + .7:
        a = eio(lin(t, st['t0'], st['t0'] + .6))
        img *= 1 - .3 * a
        spr = text_sprite(st['text'], face='serif', weight='SemiBold', size=70, track=10, glow=16, glow_color=(1, .86, .62), glow_amt=.35, shadow=.7)
        over(img, spr, W / 2, 520, a, 'cm', reveal=len(st['text']) * lin(t, st['t0'], st['t0'] + .9), soft=40)
    if cr['t0'] <= t <= cr['t1'] + .6:
        a = lin(t, cr['t0'], cr['t0'] + .5)
        head, tail = cr['text'].split('：', 1)
        place_text(img, head, W / 2, 948, 'cm', a * .92, face='sans', weight='Medium', size=30, track=6, color=tuple(GOLD), shadow=.6)
        place_text(img, tail, W / 2, 996, 'cm', a * .78, face='sans', weight='Light', size=24, track=2, shadow=.6)


def ov_book_caption(img, t):
    sh_t0, sh_t1 = 98.8, 101.0
    if sh_t0 <= t < sh_t1:
        a = vis(t, sh_t0 + .3, sh_t1, .4, .2)
        place_text(img, '年  终  ·  你  的  追  问  之  书', W / 2, 86, 'cm', a * .8, face='sans', weight='Light', size=24,
                   track=4, color=tuple(GOLD), shadow=.6)


def proc_book(t, shot):
    """追问之书实物图（950×1005，竖幅）：模糊放大做底 + 清晰图居中推近。"""
    bgp = os.path.join(SRC, 'key', '追问之书_四卷.jpg')
    im = cv2.imread(bgp)
    u = lin(t, shot['t0'], shot['t1'])
    f, _ = fit(im, 1.3, .5, .5)
    small = cv2.GaussianBlur(cv2.resize(f, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 7)
    img = grade(to_f(cv2.resize(small, (W, H))), 'warm') * .45
    spr = image_sprite(bgp, height=760, radius=8, shadow=22)
    over(img, spr, W / 2, 506, eo(lin(t, shot['t0'], shot['t0'] + .3)), 'cm', scale=1.0 + .06 * u)
    return img


# ----------------------------------------------------------------------------- 后期：光晕 / 暗角 / 颗粒 / 画幅
VIG = None
GRAIN = None


def finishing(img, t):
    global VIG, GRAIN
    if VIG is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / math.sqrt(2)
        VIG = (1 - .38 * r ** 2.4)[..., None].astype(np.float32)
        g = np.random.default_rng(3).standard_normal((4, H // 2, W // 2)).astype(np.float32)
        GRAIN = [cv2.resize(cv2.GaussianBlur(x, (0, 0), .7), (W, H), interpolation=cv2.INTER_LINEAR) for x in g]
    small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    br = np.clip(small - .72, 0, None)
    bl = cv2.GaussianBlur(br, (0, 0), 7)
    img = img + cv2.resize(bl, (W, H), interpolation=cv2.INTER_LINEAR) * np.array([.9, .8, .65], np.float32) * .8
    img = img * VIG
    fi = int(t * FPS)
    gr = GRAIN[fi % 4]
    gr = np.roll(gr, ((fi * 37) % 200, (fi * 91) % 300), (0, 1))
    lum = img.mean(2, keepdims=True)
    img = img + gr[..., None] * .022 * (1.0 - .6 * np.abs(lum - .45))
    return img


def apply_letterbox(img, t):
    b = letterbox_bar(t)
    if b > .5:
        bi = int(b)
        img[:bi] = 0
        img[H - bi:] = 0
        fr = b - bi
        if bi < H:
            img[bi] *= 1 - fr
            img[H - bi - 1] *= 1 - fr


def render_frame(t):
    ctx = {}
    img = render_base(t, ctx)
    ov_hook(img, t)
    ov_chips(img, t)
    ov_vertical(img, t)
    ov_center(img, t)
    ov_painting(img, t, ctx)
    ov_book_caption(img, t)
    ov_titles(img, t)
    ov_flash(img, t)
    img = finishing(img, t)
    apply_letterbox(img, t)
    draw_subs(img, t)
    fade = 1 - eio(lin(t, C['fade'], TL.DUR))
    img *= fade
    return (np.clip(img, 0, 1) * 255 + .5).astype(np.uint8)


# ----------------------------------------------------------------------------- 渲染调度
def apply_timing(plates, verbose=False):
    """素材文件夹里的 timing.json 覆盖时间线上这几镜的 src_in / speed（film/astra.py --check --fix 生成）。
    只改从素材第几秒起用、按什么倍速，不动成片时间码，所以配乐、旁白、卡点不受影响。"""
    p = os.path.join(plates, 'timing.json')
    if not os.path.exists(p):
        return {}
    ov = json.load(open(p, encoding='utf-8'))
    by_id = {s['id']: s for s in TL.SHOTS}
    for sid, o in ov.items():
        if sid.startswith('_') or sid not in by_id:
            continue
        for k in ('src_in', 'speed'):
            if k in o:
                by_id[sid][k] = float(o[k])
        if verbose:
            print(f"  timing.json: {sid} src_in={by_id[sid].get('src_in', 0):.3f} speed={by_id[sid].get('speed', 1.0):.3f}")
    return ov


def init_worker(plates):
    global SUBS, SW
    if plates and plates not in PLATE_DIRS:
        PLATE_DIRS.insert(0, plates)
        apply_timing(plates)
    SUBS = build_subs()
    SW = strobe_switches()


def render_range(args):
    k, f0, f1, plates, out = args
    init_worker(plates)
    cmd = ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
           '-c:v', 'libx264', '-preset', 'medium', '-crf', '10', '-pix_fmt', 'yuv420p', '-g', '24', '-bf', '2', out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(f0, f1):
        fr = render_frame(fi / FPS)
        p.stdin.write(fr.tobytes())
        if (fi - f0) % 96 == 0:
            print(f'  [w{k}] {fi / FPS:6.2f}s', flush=True)
    p.stdin.close()
    p.wait()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plates', default=None)
    ap.add_argument('--from', dest='t0', type=float, default=0.0)
    ap.add_argument('--to', dest='t1', type=float, default=TL.DUR)
    ap.add_argument('--stills', default=None)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(ROOT, 'build', 'video.mp4'))
    ap.add_argument('--segdir', default=os.path.join(ROOT, 'build', 'seg'))
    a = ap.parse_args()
    if a.plates:
        a.plates = os.path.abspath(a.plates)
        apply_timing(a.plates, verbose=True)
    os.makedirs(os.path.join(ROOT, 'build', 'frames'), exist_ok=True)
    if a.stills:
        init_worker(a.plates)
        for s in a.stills.split(','):
            t = float(s)
            fr = render_frame(t)
            p = os.path.join(ROOT, 'build', 'frames', f'f_{t:07.2f}.jpg')
            Image.fromarray(fr).save(p, quality=92)
            print(p)
        return
    f0, f1 = int(round(a.t0 * FPS)), int(round(a.t1 * FPS))
    n = a.workers
    bounds = [f0 + (f1 - f0) * i // n for i in range(n + 1)]
    segdir = os.path.abspath(a.segdir)
    os.makedirs(segdir, exist_ok=True)
    jobs = [(i, bounds[i], bounds[i + 1], a.plates, os.path.join(segdir, f'seg{i}.mp4')) for i in range(n)]
    from multiprocessing import Pool
    with Pool(n) as pool:
        outs = pool.map(render_range, jobs)
    lst = os.path.join(segdir, 'list.txt')
    open(lst, 'w').write(''.join(f"file '{o}'\n" for o in outs))
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', a.out], check=True)
    print('→', a.out)


if __name__ == '__main__':
    main()
