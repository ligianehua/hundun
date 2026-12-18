#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
关键帧导出：从成片同一套合成器里按时间码取帧，每帧两版。

  text/   带字版：与成片逐帧一致（旁白字幕 + 屏幕大字 + 画作题签都在）
  clean/  干净版：画面里零文字像素，当画面参考；已调色（前两幕带画幅黑边），不能当 Astra 首帧
          （重拍用的首帧是原素材第 0 帧，见 film/astra.py → storyboard/astra/首帧/）
          · 不画旁白字幕、不画任何大字/题签/片尾署名、不画 50.00 s 的白闪
          · 程序生成的界面镜头（产品页、对话框、封面墙、年份倒带）只保留版面，文字层清空
          · 画面特效（维特鲁威人金线、气泵实验烛光、调色、光晕、暗角、颗粒、画幅黑边、片尾淡出）保留

  python3 film/keyframes.py                 # 全部关键帧 → storyboard/
  python3 film/keyframes.py --verify        # 另外把带字版和 release 成片同帧比 PSNR
  python3 film/keyframes.py --only K07,K30  # 只导几张
  python3 film/keyframes.py --docs          # 不重新取帧，只用 keyframes.json 重出联系表和 README

同时输出：storyboard/keyframes.json、每幕联系表 sheets/、字幕 subs/（旁白 SRT + 屏幕文字 SRT）。
"""
import os, sys, json, argparse, subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'film'))
import timeline as TL
import compose as CP

OUT = os.path.join(ROOT, 'storyboard')
MP4 = os.path.join(ROOT, 'release', '混沌·人类的追问_1080p.mp4')
FPS = TL.FPS

ACTS = [('一', '梦 → 茧', 0.0, 33.90), ('二', '暗图 → 丝 → 破茧', 33.90, 53.33),
        ('三', '九百年', 53.33, 80.00), ('四', '书 → 蝶', 80.00, 117.00)]

# 每个镜头取 起 / 动作 / 落 中有意义的几帧；纯黑镜头（S02、S07）不取。
# (编号, 镜号, 时间码秒, 角色)
KEYS = [
    ('K01', 'S01', 1.50, '起'), ('K02', 'S01', 7.20, '动作'), ('K03', 'S01', 12.50, '落'),
    ('K04', 'S03', 14.20, '起'), ('K05', 'S03', 17.20, '落'),
    ('K06', 'S04', 19.35, '动作'), ('K07', 'S04', 21.42, '落'),
    ('K08', 'S05', 23.50, '动作'), ('K09', 'S05', 26.00, '落'),
    ('K10', 'S06', 28.00, '起'), ('K11', 'S06', 32.50, '落'),
    ('K12', 'S08', 35.50, '起'), ('K13', 'S08', 38.60, '动作'), ('K14', 'S08', 42.00, '落'),
    ('K15', 'S09', 43.60, '起'), ('K16', 'S09', 45.60, '落'),
    ('K17', 'S10', 47.50, '起'), ('K18', 'S10', 49.50, '落'),
    ('K19', 'S11', 50.30, '起'), ('K20', 'S11', 51.60, '动作'), ('K21', 'S11', 53.00, '落'),
    ('K22', 'S12', 54.20, '起'), ('K23', 'S12', 56.20, '落'),
] + [(f'K{24 + i}', f'P{i + 1:02d}', round(TL.CUE['paint0'] + i * TL.PAINT_LEN + 1.20, 2), '题签打全')
     for i in range(12)] + [
    ('K36', 'S13', 77.80, '动作'), ('K37', 'S13', 79.85, '落'),
    ('K38', 'S14', 82.20, '动作'), ('K39', 'S14', 84.20, '落'),
    ('K40', 'S15', 86.50, '起'), ('K41', 'S15', 91.50, '落'),
    ('K42', 'S16', 92.30, '起'), ('K43', 'S16', 94.00, '落'),
    ('K44', 'S17', 95.00, '起'), ('K45', 'S17', 98.30, '落'),
    ('K46', 'S18', 100.00, '定格'),
    ('K47', 'S19', 101.80, '动作'), ('K48', 'S19', 104.40, '落'),
    ('K49', 'S20', 105.80, '起'), ('K50', 'S20', 109.00, '落'),
    ('K51', 'S21', 110.21, '起'), ('K52', 'S21', 112.00, '片名'), ('K53', 'S21', 115.20, '落版'),
]

# 每帧：画面（这一帧里有什么） / 运动（从这一帧往后发生什么，可直接当 Astra 图生视频的动作描述）
DESC = {
    'K01': ('宣纸底上，一只水墨蝴蝶正在成形：翅脉由墨丝勾出，四周墨烟缓慢晕开。冷灰褐调，2.39:1 画幅。',
            '极慢推近（1.00→1.06），墨丝继续生长，蝴蝶微微扇翅。'),
    'K02': ('蝴蝶完整展开、居中，翅缘的墨滴往下坠。',
            '双翅缓慢开合一次，墨滴沿纸面下淌。'),
    'K03': ('蝴蝶溶回墨烟，右下一团浓墨吞没画面中心。',
            '墨烟向上翻涌、整体压暗，13.33 切黑场。'),
    'K04': ('黑暗里手机屏大特写，拇指压在屏上，信息流被拉成纵向的蓝色光条。冷蓝调。',
            '拇指快速上滑，光条纵向拖影；镜头轻推（1.04→1.10）。'),
    'K05': ('拇指指腹被屏幕光照亮，信息流仍在高速滚动。',
            '连续上滑，节奏越来越快。'),
    'K06': ('眼部大特写，瞳孔里倒映着手机信息流。带字版整体压暗 38% 给大字让位。',
            '极慢推近（1.02→1.08），瞳孔里的倒影在滚动，几乎不眨眼。'),
    'K07': ('同一只眼睛，推得更近。带字版两行大字已完整，“刷我”带红青色散抖动。',
            '定住；大字 21.50–21.65 淡出后硬切。'),
    'K08': ('穿连帽衫的年轻人坐在黑暗地面低头看手机，粉紫色信息流光带从四面涌来，开始缠成茧。带字版有“猜你喜欢”等推荐标签向中心收拢。',
            '光带绕人物旋转、收紧；镜头几乎不动（1.00→1.03）。'),
    'K09': ('光带已在人物身后交织成拱形，人仍低头。',
            '光带继续收紧、合拢。'),
    'K10': ('光带合拢成一枚发光的茧，人坐在茧里低头看手机；星点地面，深蓝夜色。',
            '茧缓慢收缩变细（0.9 倍速），镜头慢推（1.00→1.05）。'),
    'K11': ('茧收成一枚细长的发光水滴，里面的人已看不清。',
            '茧顶拉成一线，33.33 切黑。'),
    'K12': ('烛光下摊开一张羊皮纸古地图，左上角一支蜡烛，暖琥珀色。',
            '慢推（1.00→1.08），烛火轻摇；38.17 烛灭。'),
    'K13': ('蜡烛刚灭，地图失去光源，只剩余温。',
            '画面持续变暗，一缕青烟上飘。'),
    'K14': ('地图几乎全暗，只辨得出海岸线和罗盘的轮廓。',
            '继续慢推进黑暗，43.33 硬切。'),
    'K15': ('年轻人侧脸望向右上，身后是蓝色发光的信息网络；右上垂下一根金色细丝，金光映在眼角。',
            '金丝轻轻摆动，人物视线跟随；慢推（1.02→1.07）。43.80 起右侧竖排金字“反者道之动”逐字出现。'),
    'K16': ('同一构图，带字版竖排五字已完整。',
            '保持；大字 45.90 起淡出。'),
    'K17': ('手指特写，捏住一根金色光丝向右拉；光丝从左侧蓝色网络深处被抽出，接触点迸出火花。',
            '手指持续向右后方拉，网络被拉变形；慢推（1.00→1.06）。'),
    'K18': ('金丝绷直，网络开始松散。带字版中上方“是一个好问题。”。',
            '最后一拉，50.00 卡点破茧。'),
    'K19': ('金丝尽头炸开一个金色光环，蓝色网壳被冲碎；画幅正从 2.39:1 打开到 16:9。带字版残留 50.00 白闪的余光。',
            '冲击波向外扩散，镜头向光源推进（1.00→1.12，1.125 倍速）。'),
    'K20': ('网壳碎片向四周飞散，光源居中，画幅已全开。',
            '碎片持续外飞，推进。'),
    'K21': ('金色星芒填满画面，左右有光束掠过，像在穿越隧道。',
            '向光源猛推，53.33 白闪接倒带。'),
    'K22': ('程序生成：黑底上上千条金银速度线向中心汇聚，一条金色螺旋线（时间之线）盘旋。带字版中央大号年份从 2026 往回倒数。',
            '向画面深处穿行，螺旋旋转。'),
    'K23': ('速度线变稀，螺旋收成一道弧。带字版年份接近 1112。',
            '减速，56.67 白闪切进第一幅画。'),
    'K24': ('宋·赵佶《瑞鹤图》：青天下群鹤盘旋于宫殿屋脊之上。',
            '鹤群缓慢盘旋，慢推（1.03→1.09）。每幅画 1.67 秒。'),
    'K25': ('宋·王希孟《千里江山图》：青绿山水，群峰叠嶂，江上小舟。',
            '云雾在山间流动，慢推。'),
    'K26': ('达·芬奇《维特鲁威人》手稿；合成的金色圆与正方形线描正在一笔画完。',
            '金线描完一圈，慢推（1.28→1.42）。'),
    'K27': ('拉斐尔《雅典学院》：拱廊下众哲人辩论。',
            '人群微动，慢推。'),
    'K28': ('提香《审慎的寓言》：老、中、青三张面孔。',
            '目光微动，慢推。'),
    'K29': ('老彼得·勃鲁盖尔《巴别塔》：未完工的高塔与港口城市。',
            '云影掠过塔身，慢推。'),
    'K30': ('老彼得·勃鲁盖尔《雪中猎人》：猎人与猎犬走下雪坡，远处冰面上有人滑冰。',
            '猎人前行，鸦群飞过，慢推。'),
    'K31': ('提埃波罗·维尔茨堡天顶画：云与众神，中心一团金光。',
            '云层缓缓旋转，慢推。'),
    'K32': ('德比的约瑟夫·赖特《气泵里的鸟实验》：烛光下众人围看玻璃罩里的白鸟；合成的烛光在摇。',
            '烛火跳动，慢推（1.04→1.14）。'),
    'K33': ('弗里德里希《冰海》：冰板挤压隆起，残骸半埋其中。',
            '冰面微光流动，慢推。'),
    'K34': ('莫奈《撑阳伞的女人》：草坡上撑绿伞的白衣女子，天上云在走。',
            '风吹裙摆与草，慢推。'),
    'K35': ('梵高《星月夜》：漩涡星空与柏树。',
            '星空漩涡转动，慢推；76.67 进频闪。'),
    'K36': ('12 幅画乱序加速频闪（这一帧是《审慎的寓言》），压暗并带色散抖动。带字版中央年份从 1889 加速冲向 2027。',
            '切换间隔从 3 帧缩到 1 帧，抖动越来越大。'),
    'K37': ('黑底，中央金色细体“2027”，下方“年 度 追 问”。纯字镜头：干净版是全黑，这一镜不用 Astra，直接排字。',
            '“2027”缓慢放大 3.5%。'),
    'K38': ('深色底上，12 期《年度追问》封面排成 2×6 的墙，每期封面用对应的名画。带字版顶部金字“2027 · 年度追问 · 12 期”。',
            '封面逐张落下就位（每张间隔 0.11 s），整墙缓慢放大 4%。'),
    'K39': ('其余封面淡出，1 月《经济周期》封面放大、移向右侧。',
            '封面滑到右侧定位，接产品页。'),
    'K40': ('模糊的暖色雪景底（取自《雪中猎人》），右侧是 1 月封面。带字版左侧“No.01 · 经济与周期 / 一个月 · 一个问题”和本月追问。',
            '背景缓慢漂移；左侧文字按旁白分句逐条出现。'),
    'K41': ('1 月封面换成扇形展开的四本书（大转型、置身事内、债务危机、周期）；左侧三张卡片。干净版保留卡片底板、去掉卡片上的字。',
            '四本书依次旋转展开，卡片依次滑入。'),
    'K42': ('年轻人仰脸望向右上方，手里握着手机，一根金丝从画面上方垂到他身侧；背景蓝色光点虚化，暖调。',
            '慢推（1.02→1.08），神情从凝视转为舒展。'),
    'K43': ('同一人物，嘴角微微上扬，金丝贴着脸侧。',
            '轻推，94.30 切缝书。'),
    'K44': ('木桌上一叠毛边纸，双手用发光的金线穿过书脊的装订孔，晨光斜照。',
            '拉线、收紧、再穿下一个孔，光里有浮尘；慢推（1.00→1.05）。'),
    'K45': ('金线已穿过多个孔，书脊成形。',
            '最后一针拉紧。'),
    'K46': ('模糊暖色底，居中是《追问之书》四卷实物图（卷一认知 / 卷二文明 / 卷三未来 / 卷四自我）。带字版顶部“年终 · 你的追问之书”。',
            '实物图缓慢推近 6%。'),
    'K47': ('程序生成的对话界面：奶白色手机屏，顶部小馄饨头像。带字版输入框里正在打“我该怎么选？”；干净版是空界面。',
            '逐字输入 → 发送 → 气泡上滑。'),
    'K48': ('用户气泡（深色）在右，小馄饨的回复气泡（浅黄）在左。带字版回复：先别急着选。这件事里，你真正害怕失去的是什么？',
            '回复逐字打完后停 1.25 s，再切蝴蝶。'),
    'K49': ('窗边木桌上一本摊开的书，左页《星月夜》、右页青绿山水与鹤，一只纸蝴蝶停在书页上；窗外云海日出。',
            '纸蝴蝶开合双翅两次后起飞，穿过窗飞向云海和太阳；慢推（1.00→1.05）。'),
    'K50': ('书上的蝴蝶已飞出窗，在日光里只剩一片半透明的白翅。',
            '蝴蝶飞向太阳，109.50 溶到下一镜。'),
    'K51': ('云海日出大全景，山峦从云里露出，左上天空里蝴蝶只剩一个小点；天空从暖橙过渡到青蓝。',
            '极慢推（1.00→1.06），云海流动，蝴蝶飞远。'),
    'K52': ('同一大全景。带字版画面压暗 25%，中央“混沌，为追问而生 / HUNDUN · 2027 年度追问”。',
            '片名缓慢放大 2%，113.15 起淡出，113.60 换成结尾问句。'),
    'K53': ('同一大全景。带字版片名已退，中央“那么，你的问题是什么？”，底部金字署名。',
            '116.00 起淡出到黑。'),
}


def act_of(t):
    for n, name, a, b in ACTS:
        if a <= t < b:
            return n, name
    return ACTS[-1][:2]


# ----------------------------------------------------------------------------- 干净版
_text_sprite = CP.text_sprite


def _blank_text_sprite(*a, **kw):
    """版面尺寸照旧（逐字出现、气泡宽度要用），像素全透明。"""
    s = dict(_text_sprite(*a, **kw))
    s['rgba'] = np.zeros_like(s['rgba'])
    return s


def _blank_rect(w, h, *a, **kw):
    return dict(rgba=np.zeros((h, w, 4), np.float32), w=w, h=h)


def render_clean(t):
    CP.text_sprite = _blank_text_sprite
    try:
        ctx = {}
        img = CP.render_base(t, ctx)
        if ctx['shot']['id'].startswith('P'):
            # 只要画作上的视觉特效：托字的底部压暗和题签横线一起去掉
            grad, rect = CP.CACHE.get('grad'), CP.rect_sprite
            CP.CACHE['grad'] = np.zeros((CP.H, 1, 1), np.float32)
            CP.rect_sprite = _blank_rect
            try:
                CP.ov_painting(img, t, ctx)
            finally:
                CP.CACHE['grad'] = grad
                if grad is None:
                    CP.CACHE.pop('grad')
                CP.rect_sprite = rect
        img = CP.finishing(img, t)
        CP.apply_letterbox(img, t)
        img *= 1 - CP.eio(CP.lin(t, TL.CUE['fade'], TL.DUR))
        return (np.clip(img, 0, 1) * 255 + .5).astype(np.uint8)
    finally:
        CP.text_sprite = _text_sprite


# ----------------------------------------------------------------------------- 字幕
def srt_time(s):
    ms = int(round(s * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    sec, ms = divmod(ms, 1000)
    return f'{h:02d}:{m:02d}:{sec:02d},{ms:03d}'


def write_srt(path, items):
    with open(path, 'w', encoding='utf-8') as f:
        for i, (a, b, txt) in enumerate(items, 1):
            f.write(f'{i}\n{srt_time(a)} --> {srt_time(b)}\n{txt}\n\n')


def screen_text_events():
    """屏幕大字（非字幕）：与 compose.py 里各叠加层的出现时间一致。"""
    T = TL.TITLES
    ev = []
    hook = T[0]
    ev.append((hook['t0'], hook['t1'] + .1, '\n'.join(hook['lines'])))
    ev.append((22.0, 26.55, '猜你喜欢 · 为你推荐 · 大家都在看 · 相似内容 · 你可能也喜欢 · 热门 · 根据你的浏览 · 再看一个'))
    ev.append((T[2]['t0'], T[2]['t1'], T[2]['text'] + '（竖排）'))
    ev.append((T[3]['t0'], T[3]['t1'], T[3]['text']))
    sh12 = next(s for s in TL.SHOTS if s['id'] == 'S12')
    ev.append((sh12['t0'] + .1, sh12['t1'], '2026 → 1112（年份倒数）'))
    for s in TL.SHOTS:
        if s['id'].startswith('P'):
            ev.append((s['t0'], s['t1'], f"{s['year']}  {s['question']}\n{s['credit']}  ·  {s['theme']}"))
    ev.append((TL.CUE['strobe'], TL.CUE['y2027'], '1889 → 2027（年份加速）'))
    ev.append((TL.CUE['y2027'], TL.CUE['product'], '2027\n年 度 追 问'))
    ev.append((80.30, 84.60, '2027  ·  年度追问  ·  12 期'))
    pb = TL.PRODUCT_BEATS
    ev.append((pb['month'], 92.0, 'No.01  ·  经济与周期\n一个月'))
    ev.append((pb['question'], 92.0, '·  一个问题'))
    ev.append((pb['question'] + .25, 92.0, TL.JAN_QUESTION))
    ev.append((pb['scholar'], 92.0, '学者  ·  讲规律'))
    ev.append((pb['founder'], 92.0, '创业者  ·  讲实践'))
    ev.append((pb['books'], 92.0, '四本书  ·  读透（大转型 / 置身事内 / 债务危机 / 周期）'))
    ev.append((99.1, 101.0, '年  终  ·  你  的  追  问  之  书'))
    ch = TL.CHAT
    ev.append((101.0, 105.0, '小馄饨 · 陪你继续追问（对话界面）'))
    ev.append((ch['type0'], 105.0, '我：' + ch['user']))
    ev.append((ch['reply0'], 105.0, '小馄饨：' + ch['bot']))
    ev.append((T[4]['t0'], TL.CUE['stinger'], T[4]['text'] + '\n' + T[4]['sub']))
    ev.append((T[5]['t0'], TL.DUR, T[5]['text']))
    ev.append((T[6]['t0'], TL.DUR, T[6]['text']))
    return sorted(ev)


def subs_at(t):
    return [txt for a, b, txt in CP.SUBS if a <= t <= b]


# ----------------------------------------------------------------------------- 联系表
def contact_sheet(rows, path, title):
    """每行一个关键帧：干净版 | 带字版，左侧标号与时间码。"""
    tw, th = 640, 360
    lab = 210
    gap = 14
    head = 128
    Wd = lab + 2 * tw + 3 * gap
    Hd = head + len(rows) * (th + gap) + gap
    sheet = Image.new('RGB', (Wd, Hd), (14, 13, 12))
    d = ImageDraw.Draw(sheet)
    fT = CP.font('serif', 'SemiBold', 34)
    fL = CP.font('sans', 'Medium', 26)
    fS = CP.font('sans', 'Regular', 20)
    d.text((gap + 4, 22), title, font=fT, fill=(236, 202, 135))
    d.text((lab + gap, head - 38), '干净版（无字参考）', font=fS, fill=(170, 165, 155))
    d.text((lab + tw + 2 * gap, head - 38), '带字版（= 成片）', font=fS, fill=(170, 165, 155))
    for i, r in enumerate(rows):
        y = head + gap + i * (th + gap)
        d.text((gap + 4, y + 6), r['id'], font=fL, fill=(236, 202, 135))
        d.text((gap + 4, y + 44), r['shot'], font=fL, fill=(230, 226, 218))
        d.text((gap + 4, y + 82), f"{r['t']:.3f} s", font=fS, fill=(190, 186, 178))
        d.text((gap + 4, y + 110), f"帧 {r['frame']}", font=fS, fill=(150, 146, 140))
        d.text((gap + 4, y + 138), r['role'], font=fS, fill=(150, 146, 140))
        for k, sub in enumerate(('clean', 'text')):
            im = Image.open(os.path.join(OUT, r[sub])).resize((tw, th), Image.LANCZOS)
            sheet.paste(im, (lab + gap + k * (tw + gap), y))
    sheet.save(path, quality=88)


def write_readme(rows):
    ps = [r['psnr_vs_release'] for r in rows if 'psnr_vs_release' in r]
    chk = (f'（与 release 成片同帧比对 PSNR {min(ps):.1f}–{max(ps):.1f} dB，差异只是 h264 压缩）' if ps else '')
    L = ['# 关键帧 · 横屏 16:9（53 帧）', '',
         '由 `film/keyframes.py` 从成片同一套合成器里按时间码导出：`python3 film/keyframes.py --verify`。', '',
         '- `clean/` **干净版**：画面里零文字像素，当画面参考。它已经调过色（前两幕还带 2.39:1 黑边），**不要当 Astra 首帧**，'
         '否则重出片时会再调一次色；重拍用的首帧在 [`astra/首帧/`](astra/提示词.md)（原素材第 0 帧，未调色、无黑边）。',
         f'- `text/` **带字版**：和成片逐帧一致{chk}。',
         '- `sheets/` 每幕一张联系表（左干净、右带字）。',
         '- `subs/旁白字幕.srt`：成片烧录的旁白字幕，时间码一致，可直接导入剪映 / Premiere。',
         '- `subs/屏幕文字.srt`：屏幕大字、画作题签、界面文字的出现区间（不是字幕，是排版提示）。',
         '- `keyframes.json`：同一份数据的机器可读版。', '',
         '时间码按 24 fps 取整到帧；“运动”一列是从这一帧往后发生的动作，可直接当图生视频的动作描述。纯黑镜头 S02、S07 不取帧。', '']
    for n, name, t0, t1 in ACTS:
        rs = [r for r in rows if r['act'] == n]
        L += [f'## 第{n}幕 · {name}（{t0:.2f}–{t1:.2f} s，{len(rs)} 帧）', '',
              '| 帧 | 干净版 | 镜号 · 时间码 | 画面 | 运动 | 字幕 | 屏幕文字 |', '|---|---|---|---|---|---|---|']
        for r in rs:
            img = f'<img src="{r["clean"]}" width="240">'
            L.append(f"| {r['id']}<br>{r['role']} | {img} | {r['shot']}（{r['shot_t0']:.2f}–{r['shot_t1']:.2f}）<br>"
                     f"**{r['t']:.3f} s** · 帧 {r['frame']} | {r['picture']} | {r['motion']} | {r['subtitle'] or '—'} | "
                     f"{r['screen_text'] or '—'} |")
        L.append('')
    open(os.path.join(OUT, 'README.md'), 'w', encoding='utf-8').write('\n'.join(L))


def grab_release(fi):
    t = fi / FPS
    pre = min(2.0, t)
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-ss', f'{t - pre:.4f}', '-i', MP4, '-ss', f'{pre:.4f}', '-frames:v', '1',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(CP.H, CP.W, 3)


def sync_rng(fi, workers=4):
    """频闪镜头的抖动用全局随机数，每渲一帧频闪就往前走一步。
    成片是 4 进程分段渲的：把随机数拨到“该进程渲到这一帧之前”的状态，取出来的帧才和成片一致。"""
    CP.RNG = np.random.default_rng(7)
    CP.RNG.uniform(-1, 1, (1400, 2))
    CP.RNG.uniform(0, 1, 1400)
    nf = CP.NF
    start = max(nf * i // workers for i in range(workers) if nf * i // workers <= fi)
    s13 = next(s for s in TL.SHOTS if s['id'] == 'S13')
    for f in range(start, fi):
        t = f / FPS
        if s13['t0'] <= t < s13['t1'] and t < TL.CUE['y2027']:
            CP.RNG.uniform(-40, 40, 2)


def psnr(a, b):
    m = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean()
    return 99.0 if m == 0 else 10 * np.log10(255 ** 2 / m)


def write_docs(rows):
    for n, name, t0, t1 in ACTS:
        rs = [r for r in rows if r['act'] == n]
        contact_sheet(rs, os.path.join(OUT, 'sheets', f'第{n}幕_{name.replace(" → ", "-")}.jpg'),
                      f'第{n}幕 · {name}    {t0:.2f}–{t1:.2f} s    {len(rs)} 帧')
    write_readme(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--only', default=None)
    ap.add_argument('--docs', action='store_true', help='只用 keyframes.json 重出联系表和 README')
    a = ap.parse_args()
    if a.docs:
        rows = json.load(open(os.path.join(OUT, 'keyframes.json'), encoding='utf-8'))['keyframes']
        write_docs(rows)
        return
    CP.init_worker(None)
    for d in ('clean', 'text', 'sheets', 'subs'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    only = set(a.only.split(',')) if a.only else None
    shots = {s['id']: s for s in TL.SHOTS}
    rows = []
    for kid, sid, t, role in KEYS:
        fi = int(round(t * FPS))
        tt = fi / FPS
        sh = shots[sid]
        assert sh['t0'] <= tt < sh['t1'], (kid, sid, tt)
        n, name = act_of(tt)
        base = f'{kid}_{sid}_{tt:07.3f}s'
        r = dict(id=kid, shot=sid, act=n, act_name=name, t=round(tt, 3), frame=fi, role=role,
                 shot_t0=sh['t0'], shot_t1=sh['t1'], src=sh.get('src') or sh.get('proc'),
                 subtitle=' / '.join(subs_at(tt)),
                 screen_text=' / '.join(x.replace('\n', ' ') for a0, b0, x in screen_text_events() if a0 <= tt <= b0),
                 clean=f'clean/{base}.jpg', text=f'text/{base}.jpg', picture=DESC[kid][0], motion=DESC[kid][1])
        if only is None or kid in only:
            sync_rng(fi)
            txt = CP.render_frame(tt)
            sync_rng(fi)
            cln = render_clean(tt)
            Image.fromarray(txt).save(os.path.join(OUT, r['text']), quality=95, subsampling=0)
            Image.fromarray(cln).save(os.path.join(OUT, r['clean']), quality=95, subsampling=0)
            if a.verify:
                r['psnr_vs_release'] = round(float(psnr(txt, grab_release(fi))), 2)
            print(f"{kid} {sid} {tt:7.3f}s  帧{fi:4d}  {r.get('psnr_vs_release', '')}", flush=True)
        rows.append(r)
    if only is None:
        json.dump(dict(fps=FPS, size=[CP.W, CP.H], keyframes=rows), open(os.path.join(OUT, 'keyframes.json'), 'w'),
                  ensure_ascii=False, indent=1)
        write_docs(rows)
        write_srt(os.path.join(OUT, 'subs', '旁白字幕.srt'), CP.SUBS)
        write_srt(os.path.join(OUT, 'subs', '屏幕文字.srt'), screen_text_events())
        print('→', OUT)


if __name__ == '__main__':
    main()
