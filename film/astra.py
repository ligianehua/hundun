#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Astra 重拍包：25 个需要生成的镜头（13 个主镜头 + 12 幅名画），每镜给首帧、可选尾帧、中文提示词、时长要求。

  python3 film/astra.py                          # → storyboard/astra/（首帧/ 尾帧/ 提示词.md 批量.csv prompts.json 首帧总览.jpg）
  python3 film/astra.py --check 文件夹 [--fix]     # 回收检查，见 film/astra_check.py
  python3 film/astra.py --pack astra_pack.zip     # 打成交给 Astra 的压缩包（包内全英文文件名，Windows 解压不乱码）

首帧 = 原素材第 0 帧（未调色、无黑边、无字），也就是当初图生视频用的那张定帧。
Astra 出的片子按“文件名”一栏命名、放进同一个文件夹，`bash film/render.sh 那个文件夹` 即可重出整片：
调色、遮幅、字幕、大字、程序生成镜头、配乐、音效、卡点全部自动套上；没换的镜头沿用 assets/plates。
"""
import os, sys, json, math, csv, argparse, zipfile
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'film'))
import timeline as TL

OUT = os.path.join(ROOT, 'storyboard', 'astra')
PLATES = os.path.join(ROOT, 'assets', 'plates')
FONT_DIR = os.environ.get('HUNDUN_FONTS', os.path.join(ROOT, '.cache', 'fonts'))

KEEP = '以首帧为准，保持首帧的构图、人物和画风。'
PAINT_KEEP = '严格保持原作的画风、笔触、颜色与构图，不要写实化、不要 3D 化，人物面部不要变形，无文字。'

NEG = ('文字、字幕、字母、数字、水印、logo、签名、界面元素、畸形或多余的手指、多余的肢体、面部扭曲、五官漂移、'
       '画面闪烁、风格漂移、突然切镜、镜头剧烈晃动、过度锐化')

# 镜号: (中文提示词, 卡点要求或风险提示, 是否给尾帧)
MAIN = {
    'S01': ('微距镜头，纯黑背景里，一团黑色中国墨汁在清水中缓慢晕开，自然形成一只展翅的墨蝴蝶，侧面一缕暖色轮廓光。'
            '机位几乎锁定，极慢地推近。前三分之二：墨蝶像活物一样缓慢呼吸，双翅轻轻扇动一两次，细细的墨丝向下垂落、卷曲，'
            '烟一样的墨缕慢动作舒展。最后三分之一：蝴蝶逐渐溶解，化回柔软翻涌的墨云，墨云扩散、吞没整个画面，归于黑暗。'
            '诗意、梦幻、缓慢、优雅，胶片颗粒。一镜到底，不切镜，无文字。',
            '旁白第 2 句（7.00 s）时蝴蝶要完整；12.5 s 前后已溶成墨云。', True),
    'S03': ('黑暗房间里的微距特写：一只男性拇指在手机屏幕上一次次向上快速滑动，节奏强迫、停不下来；'
            '屏幕上是模糊的彩色短视频缩略图信息流，每划一次就高速向上滚动，带运动模糊；冷蓝色的屏幕光在手指和指节上明暗闪烁。'
            '镜头极慢地向前靠近。浅景深，宽银幕质感，胶片颗粒。催眠、焦躁。屏幕上不能出现任何可读文字。',
            '', False),
    'S04': ('三十岁出头的东亚男性眼部极致特写，深夜黑暗卧室，手机的冷白蓝光打在脸上。机位锁定，几乎察觉不到地缓慢推近。'
            '瞳孔和湿润的角膜里倒映着竖向滚动的彩色信息流缩略图，倒影持续向上滚动、闪烁；屏幕冷光在皮肤上明暗起伏。'
            '眼睛一直睁着、发直、几乎不眨，临近结尾慢慢疲惫地眨一次。真实的皮肤毛孔和睫毛，青色与深影的色调，胶片颗粒，无文字。',
            '这一镜要压大字“是我在刷手机，还是手机，在刷我？”，画面中央不要有太亮的东西。', False),
    'S05': ('超现实而壮美的电影大全景：穿深色连帽衫的三十岁男子抱膝坐在黑暗虚空里，低头盯着手里发光的手机，'
            '四周是由成千上万根发光细丝织成的半透明巨茧；每根光丝都是一条由微小发光矩形卡片组成的信息流，青色与柔和的品红。'
            '动作：卡片的河流沿着光丝从黑暗里源源不断涌来，绕着他一圈圈缠绕，光丝闪烁；他始终弓着背看手机，一动不动；'
            '光粒与薄雾漂浮。镜头非常缓慢地推近。体积光，宽银幕，浅景深，胶片颗粒。孤独、宏大、催眠。无文字、无字母、无 logo。',
            '这一镜要叠“猜你喜欢”等标签，四周留出暗部。', False),
    'S06': ('同一场景：男子坐在发光的茧里。镜头缓慢、电影感地向后拉远。构成茧的千万根光丝是活的：微小的发光卡片像光的河流，'
            '沿着每一根丝持续流动、不停缠绕，茧壁慢慢变厚、收拢；他一直低头看手机，只有拇指在滑，其余纹丝不动。'
            '漂浮的光粒，薄雾。美丽而幽闭，催眠感。无文字。',
            '结尾茧要收成画面中央一枚细长的发光水滴（33.33 s 切黑）。', True),
    'S08': ('俯拍：深色桌面上摊开一张手绘古地图，泛黄带污渍的羊皮纸，墨线画的山脉、蜿蜒的河流、海岸线、罗盘玫瑰、淡淡的虚线航路；'
            '纯图画，没有任何文字、字母或标注。一侧低处有烛光，暖色，边缘是深影。镜头极缓慢地在羊皮纸上方漂移。'
            '动作：烛火摇曳；约第 5 秒，一阵轻风让烛火晃动、熄灭，升起一缕细细的青烟；随后黑暗从地图边缘慢慢向中间侵入，'
            '最后只剩墨线山河的微弱痕迹若隐若现。安静、不祥、电影感，胶片颗粒，无文字。',
            '卡点：素材第 5.1 秒熄灭，对应成片 38.17 s。AI 生成的地图很容易冒出假文字，要逐帧看。', True),
    'S09': ('冷蓝色发光细丝织成的茧内部，三十岁出头、穿深色连帽衫的男子侧脸近景。他慢慢放下手机，目光转向面前垂下的一根暖金色丝线；'
            '金线逐渐变亮、轻轻摆动，暖光在他的脸和眼睛上越来越亮，周围的蓝色光丝微微变暗。安静、细微的觉醒时刻。'
            '极慢推近，浅景深，宽银幕虚化，体积薄雾，胶片颗粒，无文字。',
            '画面右侧要给竖排大字“反者道之动”留位置。', False),
    'S10': ('极致微距：一只男性的拇指和食指捏住一根发光的金色丝线，缓慢、稳定地朝镜头方向拉出。金线是从成千上万根冷蓝色发光细丝织成的墙里'
            '抽出来的；随着拉动，拉点周围的蓝色丝网散开、松脱，蓝丝一根根绷断、飘散，一阵暖金色火星飘起，金线越来越亮。'
            '深色背景，金线是画面里唯一的暖色。皮肤纹理清晰，微距镜头，极浅景深，宽银幕虚化，胶片颗粒。缓慢、有触感、笃定。无文字。',
            '手指最容易变形，挑片时先看手。', True),
    'S11': ('极致微距，同一双手指和同一根金线。约第 1 秒，手指猛地一拉：中心点炸开一团暖金色强光，整张冷蓝色光丝网被撕开、'
            '向四面八方坍塌飞散，金色火星迎着镜头飞来；随后镜头沿着发光的金线快速向前冲，冲进明亮的光口。'
            '有冲击力、宣泄感、电影感，无文字。',
            '卡点：素材第 1.25 秒炸开，对应成片 50.00 s 的白闪和画幅打开。', True),
    'S16': ('同一男子抬头望向上方垂下的暖金色丝线；慢慢地，一个平静、浅浅的微笑浮现，眼神变柔，暖金色的光逐渐铺满他的脸，'
            '身后的冷蓝光丝淡化成柔和的虚化光斑。极慢推近。温柔、有希望，自然的微表情，真实质感，无文字。',
            '成片从素材第 1.6 秒起用，微笑要出现在第 2–4 秒。', False),
    'S17': ('俯拍微距，窗边的旧木桌，柔和的晨光：一双手在缝一本中式线装书，针牵着一根发光的暖金色丝线，穿过一叠空白米色宣纸书脊上的孔。'
            '动作：双手小心地把针和金线拉过装订孔，收紧这一针，再把针穿进下一个孔，书一点点装订起来；阳光里浮尘飘动，镜头缓缓向下漂移。'
            '有触感、平静、亲密，手部动作真实自然。纸上不能出现任何文字。',
            '手和针线最容易穿帮，挑片时先看手指数量和线的走向。', True),
    'S20': ('窗台上一本摊开的手工书，书页上停着一只折纸蝴蝶，翅膀上印着名画碎片：一边是旋转的蓝色星空，一边是宋代青绿山水与白鹤；'
            '窗外是日出时云雾缭绕的青绿群山。动作：纸蝴蝶缓缓开合翅膀两次，然后从书页上起飞，轻盈地穿过敞开的窗户，'
            '飞向雾中的群山和初升的太阳；镜头略微跟随并上升。暖色逆光透过纸翅发亮，浮尘闪烁。魔幻现实主义，温柔、上扬，无文字。',
            '素材第 5 秒前蝴蝶要飞出窗外（成片 109.50 s 溶到黎明）。', True),
    'S21': ('超广角的黎明大全景：层层叠叠的青绿山峰从云海中浮出，色调与构图取自宋代青绿山水，金色太阳在地平线升起，'
            '远处明亮的天空里有一只小小的蝴蝶剪影；画面上半部留出大面积空白。机位近乎静止，极缓慢、庄严地向前推。'
            '云海在山峰间缓缓流动，太阳升高一点，金光在云层上铺开，光束缓缓移动，远处的小蝴蝶慢慢飞向太阳。'
            '宁静、壮阔、有希望，无文字。',
            '上半部要放片名和结尾问句，不要让云或太阳冲到画面正中偏上。', False),
}

PAINT = {
    'p06': ('宋徽宗《瑞鹤图》绢本画面轻微地活过来：白鹤缓缓扇动翅膀，在宫殿屋脊上空盘旋滑翔，停在鸱吻上的两只鹤轻轻转头，'
            '淡金色的祥云缓慢飘动。极慢的轻推。', ''),
    'p02': ('王希孟《千里江山图》青绿山水长卷轻微地活过来，保持矿物颜料的绢本质感：薄雾在山谷间缓慢飘移，江上的小渔舟缓缓滑行，'
            '水面微微闪光。镜头平稳缓慢地向右平移，像展开一幅手卷。', ''),
    'p04': ('达·芬奇《维特鲁威人》手稿：纸面不动，只有一缕暖光在纸上缓慢移动，镜头极慢推近。人体线条与比例必须保持原样，'
            '不要新增或改动任何笔画。',
            '成片用的是静帧 + 推镜 + 合成器描出的金色圆与方框；AI 很容易改坏人体比例和手稿字迹，不换也完全成立。'),
    'p09': ('拉斐尔壁画《雅典学院》轻微地活过来，保持文艺复兴湿壁画的质感：柏拉图和亚里士多德在大拱门下缓步向前，'
            '周围的哲人们边辩论边打手势、转身，衣袍微动，身后拱顶大厅透进柔和的日光。镜头平稳缓慢地推向中央拱门。', ''),
    'p11': ('提香《审慎的寓言》几乎静止，保持晚期提香松动的油画笔触：一道温暖、微微摇曳的光从左到右缓慢扫过三张面孔，'
            '像时间从老年走到青年，深色阴影轻轻呼吸。极其缓慢的推近。', '三张脸最容易变形，挑片先看五官。'),
    'p10': ('老彼得·勃鲁盖尔《巴别塔》轻微地活过来，保持木板油画的质感：云从巨塔顶端缓缓飘过，港口里的小帆船慢慢滑行，'
            '坡道上细小的工人在移动，跪着的石匠躬身。极慢地推近塔身。', ''),
    'p01': ('老彼得·勃鲁盖尔《雪中猎人》轻微地活过来，保持木板油画的质感：细雪开始轻轻飘落，黑色的乌鸦掠过苍白的天空，'
            '山下结冰的池塘上小人在滑冰，旅店的火堆冒出袅袅青烟，猎人和猎犬在雪里慢慢向前走。极慢推近。',
            '这条素材还给产品页（S15）当模糊背景、给频闪（S13）用。'),
    'p05': ('提埃波罗的维尔茨堡天顶画轻微地活过来，保持洛可可湿壁画的质感：翻滚的云层缓慢旋转、飘移，飘浮的人物和小天使在空中轻轻摇摆，'
            '衣袍飘动，中心的金光像呼吸一样明暗起伏。镜头仰视天顶，缓慢地顺时针旋转。', ''),
    'p03': ('约瑟夫·赖特《气泵里的鸟实验》轻微地活过来，保持 18 世纪油画的明暗对比：唯一的烛火摇曳，暖光在众人脸上颤动，'
            '玻璃罩里的白色凤头鹦鹉微微扑一下翅膀，旁观者有细微的呼吸动作，窗外一片薄云掠过月亮。极慢地推近玻璃罩。',
            '可灵当时没通过审核（原因未证实），成片用的是静帧 + 推镜 + 合成器里的烛光。Astra 生成不了就沿用静帧。'),
    'p07': ('弗里德里希《冰海》轻微地活过来，保持浪漫主义油画的质感：寒风吹起细粉雪，掠过破碎的冰板；薄云移动，'
            '苍白的光在冰封的海面上缓慢变化；辽阔、寂静。极慢地推近中央的冰塔。', ''),
    'p08': ('莫奈《撑阳伞的女人》活过来，保持印象派松散的笔触：夏日微风吹动女子的白裙和面纱，绿色阳伞轻轻倾斜，'
            '长草和野花成片起伏，白云在亮蓝的天空里较快地飘过，小男孩站着不动。轻柔、缓慢地推近。', ''),
    'p12': ('梵高《星月夜》活过来，保持厚涂的笔触：夜空的巨大漩涡像水流一样缓慢转动，星星和新月带着光晕脉动，'
            '深色的柏树像火焰一样向上闪动，山下的村庄保持安静。极慢推近。', ''),
}

# 程序生成的镜头：不需要 Astra，重出片时合成器自动生成
PROC_NOTE = [
    ('S12', '倒带隧道 + 年份倒数', '纯程序生成（速度线 + 金色螺旋 + 年份），重出片时自动生成。'),
    ('S13', '名画频闪 + 2027', '用 12 幅画的素材自动快切，换了名画素材这里自动跟着换。'),
    ('S14', '12 期封面墙', '用官方封面图排版，不经过视频生成，AI 会改坏封面上的字。'),
    ('S15', '1 月产品页', '界面排版 + 四本书封面；背景取《雪中猎人》素材（p01）模糊。'),
    ('S18', '追问之书四卷', '官方实物图 + 推镜，不要让 AI 动书封上的字。'),
    ('S19', '小馄饨对话框', '界面与逐字打字动画，纯程序生成。'),
]

SPEEDS_NEEDED_EXTRA = {'p01': 2.45}      # p01 还被产品页背景读到 2.45 s；频闪最多读到 2.4 s


def shot(sid):
    return next(s for s in TL.SHOTS if s['id'] == sid)


def plate_path(src):
    for ext in ('.mp4', '.jpg'):
        p = os.path.join(PLATES, src + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(src)


def frame_at(path, sec):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    i = max(0, min(n - 1, int(round(sec * TL.FPS))))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, f = cap.read()
    cap.release()
    return f, i, n


def save_frame(img, path):
    if img.shape[1] != 1920 or img.shape[0] != 1080:
        h, w = img.shape[:2]
        if abs(w / h - 16 / 9) < .02:
            img = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_AREA if w > 1920 else cv2.INTER_CUBIC)
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])


def gen_plan(need):
    """常见生成时长 5 / 10 秒；不够长时给出 timeline 里 speed 的改法。"""
    for d in (5, 10):
        if need <= d + 0.15:        # 差 0.15 秒以内：最后几帧停住，看不出来
            return d, ''
    return 10, 'over'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', metavar='DIR', help='检查重拍回来的片子')
    ap.add_argument('--fix', action='store_true', help='把补救参数写进 DIR/timing.json')
    ap.add_argument('--cue', action='append', default=[], metavar='S08=4.2', help='手动指定卡点在素材里的秒数')
    ap.add_argument('--pack', metavar='ZIP', help='打包 storyboard/astra/ 交给 Astra')
    a = ap.parse_args()
    if a.pack:
        pack(a.pack)
        return
    if a.check:
        import astra_check
        manual = {k: float(v) for k, v in (c.split('=') for c in a.cue)}
        sys.exit(1 if astra_check.run(a.check, a.fix, manual) else 0)
    build()


def build():
    os.makedirs(os.path.join(OUT, '首帧'), exist_ok=True)
    os.makedirs(os.path.join(OUT, '尾帧'), exist_ok=True)
    items = []
    order = [s['id'] for s in TL.SHOTS if s['kind'] == 'clip']
    pid = {s['src']: s['id'] for s in TL.SHOTS if s['id'].startswith('P')}
    for sid in order:
        sh = shot(sid)
        src = sh['src']
        dur = sh['t1'] - sh['t0']
        sp = sh.get('speed', 1.0)
        src_in = sh.get('src_in', 0.0)
        need = src_in + dur * sp
        need = max(need, SPEEDS_NEEDED_EXTRA.get(src, 0))
        path = plate_path(src)
        is_still = path.endswith('.jpg')
        if sid.startswith('P'):
            prompt, note = PAINT[src]
            prompt = prompt + PAINT_KEEP
            want_last = False
            title = f"{sh['credit']}（{sh['year']}）"
        else:
            prompt, note, want_last = MAIN[sid]
            prompt = KEEP + prompt
            title = ''
        first = f'首帧/{sid}_{src}_首帧.jpg'
        if is_still:
            img = cv2.imread(path)
            save_frame(img, os.path.join(OUT, first))
            fi0, nfr = 0, 1
        else:
            img, fi0, nfr = frame_at(path, 0)
            save_frame(img, os.path.join(OUT, first))
        last = ''
        if want_last and not is_still:
            imgL, fiL, _ = frame_at(path, need)
            last = f'尾帧/{sid}_{src}_尾帧.jpg'
            save_frame(imgL, os.path.join(OUT, last))
        gen, flag = gen_plan(need)
        adj = ''
        if flag == 'over':
            new_sp = (gen - src_in - .05) / dur
            adj = f'能生成 {need:.1f} 秒以上就直接用；只能 10 秒时，把 timeline.py 里 {sid} 的 speed 改成 {new_sp:.2f}'
        items.append(dict(
            shot=sid, src=src, file=f'{src}.mp4', title=title,
            film=[sh['t0'], sh['t1']], src_in=src_in, speed=sp, need_sec=round(need, 2), gen_sec=gen, adjust=adj,
            first=first, last=last, prompt=prompt, note=note,
            still_in_film=is_still, skip=(src == 'p04')))
    json.dump(dict(negative=NEG, shots=items, procedural=[dict(shot=a, name=b, note=c) for a, b, c in PROC_NOTE]),
              open(os.path.join(OUT, 'prompts.json'), 'w'), ensure_ascii=False, indent=1)
    write_md(items)
    write_csv(items)
    overview(items)
    print('→', OUT, len(items), 'shots')


def write_md(items):
    L = ['# Astra 提示词 · 25 个生成镜头', '',
         '## 怎么用', '',
         '1. 每镜上传“首帧”图，贴中文提示词，按“建议生成”的时长出片。Astra 支持首尾帧就把“尾帧”也传上，有负面提示词栏就填下面的通用负面词。',
         '2. 每镜出 2–3 条，挑动作最稳、手和脸没变形、画面里没冒出假文字的一条。',
         '3. 按“文件名”一栏重命名（如 `v_ink.mp4`、`p06.mp4`），全部放进同一个文件夹，例如 `astra_plates/`。只换几镜也行，没换的自动沿用原素材。批量操作可以用 [`批量.csv`](批量.csv)，一行一镜。',
         '4. 运行 `bash film/render.sh astra_plates` 重出整片：先自动检查（时长、帧率、画幅、文件名、首帧是否对得上），S08 熄灯、S11 炸开两处卡点自动对齐，片子不够长自动算倍速，写进 `astra_plates/timing.json`；然后调色、2.39:1 遮幅、字幕、大字、题签、程序生成镜头、配乐、音效全部自动套上。输出 `release/混沌·人类的追问_1080p_astra_plates.mp4`，不覆盖原成片。第一次跑先执行 `bash tools/setup_models.sh` 下载字体。',
         '5. 看 `astra_plates/_检查/总览.jpg` 核对每镜的起点、卡点、终点。卡点自动没找到就手动指定：`python3 film/astra.py --check astra_plates --fix --cue S08=4.2`（素材里事件发生的秒数）；也可以直接改 `timing.json` 里的 `src_in` / `speed`，改完删掉 `_auto` 那一行，就不会再被覆盖。', '',
         '首帧是原素材的第 0 帧：未调色、无黑边、无字，也就是当初图生视频用的那张定帧。不要拿 `storyboard/clean/` 的关键帧当首帧，那些带了调色和黑边，重出片时会被再调一次色。', '',
         '提示词由当初在可灵上实际出过片的英文原词改写而来（英文原词见制作脚本第 10 节），还没在 Astra 上实测。', '',
         f'**通用负面词**（Astra 有负面提示词栏就填）：{NEG}', '',
         '**通用设置**：16:9 横屏，1080p，24 fps；运动幅度低到中（名画用低）；每镜出 2–3 条挑一条。', '']
    for it in items:
        L.append(f"## {it['shot']} · `{it['file']}`{(' · ' + it['title']) if it['title'] else ''}")
        L.append('')
        gen = '建议不生成（要试就生成 5 秒）' if it['skip'] else f"建议生成 {it['gen_sec']} 秒"
        L.append(f"- 成片 {it['film'][0]:.2f}–{it['film'][1]:.2f} s；素材从第 {it['src_in']:.2f} 秒起用，{it['speed']} 倍速 → 至少要 {it['need_sec']:.2f} 秒，{gen}")
        if it['adjust']:
            L.append(f"- 时长：{it['adjust']}")
        L.append(f"- 首帧：[`{it['first']}`]({it['first']})" + (f"；尾帧（可选）：[`{it['last']}`]({it['last']})" if it['last'] else ''))
        if it['note']:
            L.append(f"- 注意：{it['note']}")
        L += ['', '```text', it['prompt'], '```', '']
    L += ['## 不需要 Astra 的镜头（重出片时合成器自动生成）', '', '| 镜号 | 内容 | 说明 |', '|---|---|---|']
    for a, b, c in PROC_NOTE:
        L.append(f'| {a} | {b} | {c} |')
    open(os.path.join(OUT, '提示词.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')


# 压缩包里一律用英文文件名：Linux/Mac 打的包里中文名到了 Windows 自带解压常被当成 GBK 读成乱码，甚至整个文件丢掉。
# 表格和文档的内容仍是中文，只把里面提到的路径换成包内的英文路径。
PACK_RENAME = [('首帧总览.jpg', 'overview.jpg'), ('_首帧.jpg', '.jpg'), ('_尾帧.jpg', '.jpg'),
               ('首帧/', 'first_frames/'), ('尾帧/', 'last_frames/'),
               ('批量.csv', 'batch.csv'), ('提示词.md', 'prompts.md'), ('给Astra的指令.md', '00_instructions.md')]


def pack_name(rel):
    for a, b in PACK_RENAME:
        rel = rel.replace(a, b)
    return rel


def pack(zpath):
    items = json.load(open(os.path.join(OUT, 'prompts.json'), encoding='utf-8'))['shots']
    texts = ['给Astra的指令.md', '批量.csv', '提示词.md']
    imgs = ['首帧总览.jpg'] + [it['first'] for it in items] + [it['last'] for it in items if it['last']]
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        for rel in texts:
            enc = 'utf-8-sig' if rel.endswith('.csv') else 'utf-8'      # csv 带 BOM，Excel 才认得出中文
            txt = pack_name(open(os.path.join(OUT, rel), encoding=enc).read())
            z.writestr(pack_name(rel), txt.encode(enc))
        for rel in imgs:
            z.write(os.path.join(OUT, rel), pack_name(rel), compress_type=zipfile.ZIP_STORED)
        names = z.namelist()
    bad = [n for n in names if not n.isascii()]
    assert not bad, bad
    print('→', zpath, len(names), '个文件，全英文文件名')


def write_csv(items):
    """批量表：Excel / 表格软件直接打开（UTF-8 带 BOM），按行复制进 Astra。"""
    with open(os.path.join(OUT, '批量.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['序号', '镜号', '出片文件名', '首帧', '尾帧（可选）', '生成时长（秒）', '至少要（秒）', '提示词', '负面提示词', '注意'])
        for k, it in enumerate(items, 1):
            gen = '不建议生成' if it['skip'] else it['gen_sec']
            note = '；'.join(x for x in (it['note'], it['adjust']) if x)
            w.writerow([k, it['shot'], it['file'], it['first'], it['last'], gen, it['need_sec'], it['prompt'], NEG, note])


def overview(items):
    tw, th, cols = 384, 216, 5
    rows = math.ceil(len(items) / cols)
    sheet = Image.new('RGB', (cols * tw, rows * (th + 40)), (14, 13, 12))
    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(f'{FONT_DIR}/sans/OTF/SimplifiedChinese/SourceHanSansSC-Medium.otf', 22)
    for k, it in enumerate(items):
        x, y = (k % cols) * tw, (k // cols) * (th + 40)
        im = Image.open(os.path.join(OUT, it['first'])).convert('RGB').resize((tw - 6, th - 6), Image.LANCZOS)
        sheet.paste(im, (x + 3, y + 3))
        d.text((x + 6, y + th + 6), f"{it['shot']}  {it['file']}  生成 {it['gen_sec']} s", font=f, fill=(236, 202, 135))
    sheet.save(os.path.join(OUT, '首帧总览.jpg'), quality=88)


if __name__ == '__main__':
    main()
