# -*- coding: utf-8 -*-
"""
《混沌·人类的追问》—— 总时间线（唯一真相源）

配乐 score.py、音效、合成 compose.py、质检 qc.py 全部从这里读时间。
改片子 = 改这个文件，然后跑 film/render.sh。

时间单位：秒（成片时间）。帧率 24。72 BPM，一拍 0.8333 s，一小节 3.3333 s。
"""
FPS = 24
W, H = 1920, 1080
DUR = 117.0

BPM = 72
BEAT = 60.0 / BPM
BAR = 4 * BEAT


def bar(n, beat=1.0):
    """第 n 小节第 beat 拍的时刻（从 1 开始数）。"""
    return (n - 1) * BAR + (beat - 1) * BEAT


# ---------------------------------------------------------------------------
# 旁白：(编号, 发声起点)。音频文件 assets/vo/Vxx.flac，文字在 film/vo_lines.tsv
# 起点 = 第一个字出声的时刻（文件头约 0.2 s 静音会被自动扣掉）
# ---------------------------------------------------------------------------
VO = [
    ('V01', 1.20),    # 两千三百年前，庄子梦见自己，变成了一只蝴蝶。
    ('V02', 7.00),    # 醒来，他问：是我梦见了蝴蝶，还是蝴蝶，梦见了我？
    ('V03', 14.00),   # 两千三百年后，这个问题，换了个问法——
    ('V04', 18.10),   # 是我在刷手机，还是手机，在刷我？
    ('V05', 22.00),   # 猜你喜欢。在你开口之前，答案已经到了。
    ('V06', 27.00),   # 我们从未拥有过这么多答案，
    ('V07', 29.55),   # 却很久，没有问过一个真正的问题。
    ('V08', 34.20),   # 可这个世界，已经没有作业可抄了。
    ('V09', 38.00),   # 地图是暗的。前面的路，没有人走过。
    ('V10', 43.80),   # 反者，道之动。
    ('V11', 46.10),   # 破茧，靠的不是更多答案，
    ('V12', 48.75),   # 是一个好问题。
    ('V13', 50.90),   # 顺着一个问题往回拉，你会发现——
    ('V14', 54.30),   # 九百年来，人一直在问。
    ('V15', 80.25),   # 二零二七，混沌把这些追问，放进你的一年。
    ('V16', 84.60),   # 一个月，一个问题。听学者讲规律，看创业者怎么做，再读透四本书。
    ('V17', 92.10),   # 最后，回到你自己。
    ('V18', 94.30),   # 到年底，这根线，会把你走过的路，装订成一本只有你能写的书。
    ('V19', 100.60),  # AI不替你回答。它陪你，继续追问。
    ('V20', 110.30),  # 混沌，为追问而生。
]
# 这些句子由大字排版承担，不再出底部字幕
VO_NO_SUB = {'V04', 'V10', 'V12', 'V16', 'V20'}   # V16 由产品页的大字与卡片承担

# ---------------------------------------------------------------------------
# 关键节点（配乐、音效、画面都对齐这些点）
# ---------------------------------------------------------------------------
CUE = dict(
    open_drop=0.35,        # 第一滴水
    silence1=13.33,        # 静默 1：蝴蝶散成墨，音乐断
    phone_on=13.75,        # 屏幕亮
    cocoon=21.67,          # 茧出现
    silence2=33.33,        # 静默 2：硬切黑
    map_in=33.90,
    candle_out=38.17,      # 烛火灭（与 V09“地图是暗的”对齐；v_map 源 5.1 s 处）
    thread=43.33,          # 金线出现
    hit=50.00,             # 破茧：画幅从 2.39:1 打开到 16:9
    rewind=53.33,          # 年份倒拉 2026→1112
    paint0=56.67,          # 第一幅画
    strobe=76.67,          # 画作闪切 + 年份冲到 2027
    y2027=79.17,           # “2027” 落定
    product=80.00,         # 产品段（降 B 大调）
    self_=92.00,           # 回到你自己
    book=94.30,
    ai=101.00,
    resolve=105.00,        # 蝴蝶起飞，D 大调解决
    dawn=109.50,
    title=110.30,
    stinger=113.60,        # “那么，你的问题是什么？”
    fade=116.00,
)

# 画幅：(时刻, 宽高比)。中间线性缓动。
ASPECT = [(0.0, 2.39), (CUE['hit'], 2.39), (CUE['hit'] + 1.2, 16 / 9), (DUR, 16 / 9)]

# ---------------------------------------------------------------------------
# 镜头表。kind: clip=视频素材 / still=静帧推拉 / proc=程序生成 / black
#   src     素材名（assets/plates/<src>.mp4 或 .png/.jpg）
#   src_in  从素材第几秒开始用；speed 播放速度
#   zoom    (起, 止) 额外推拉倍数；pan (dx0,dy0,dx1,dy1) 画面比例位移
#   grade   调色预设名（见 compose.py GRADES）
# ---------------------------------------------------------------------------
SHOTS = [
    # —— 第一幕 · 茧（2.39:1）——
    dict(id='S01', t0=0.00, t1=13.33, kind='clip', src='v_ink', src_in=0.0, speed=0.976, zoom=(1.00, 1.06), grade='ink', fade_in=1.2),
    dict(id='S02', t0=13.33, t1=13.75, kind='black'),
    dict(id='S03', t0=13.75, t1=17.60, kind='clip', src='v_thumb', src_in=0.3, zoom=(1.04, 1.10), grade='screen'),
    dict(id='S04', t0=17.60, t1=21.67, kind='clip', src='v_eye', src_in=0.0, zoom=(1.02, 1.08), grade='screen'),
    dict(id='S05', t0=21.67, t1=26.67, kind='clip', src='v_cocoon1', src_in=0.0, zoom=(1.00, 1.03), grade='cocoon'),   # 信息流缠绕、推近
    dict(id='S06', t0=26.67, t1=33.33, kind='clip', src='v_cocoon2', src_in=0.0, speed=0.9, zoom=(1.00, 1.05), grade='cocoon'),  # 茧合拢、拉远
    dict(id='S07', t0=33.33, t1=33.90, kind='black'),
    # —— 第二幕 · 暗图 ——
    dict(id='S08', t0=33.90, t1=43.33, kind='clip', src='v_map', src_in=1.0, speed=0.96, zoom=(1.00, 1.08), grade='map', fade_in=0.5),
    # —— 第三幕 · 抽丝 ——
    dict(id='S09', t0=43.33, t1=46.25, kind='clip', src='v_man2', src_in=0.3, zoom=(1.02, 1.07), grade='thread'),
    dict(id='S10', t0=46.25, t1=50.00, kind='clip', src='v_pull1', src_in=0.6, zoom=(1.00, 1.06), grade='thread'),
    dict(id='S11', t0=50.00, t1=53.33, kind='clip', src='v_burst', src_in=1.25, speed=1.125, zoom=(1.00, 1.12), grade='thread'),
    dict(id='S12', t0=53.33, t1=56.67, kind='proc', proc='rewind'),
    # —— 第四幕 · 九百年（12 幅画，每幅半小节）见 PAINTINGS ——
    dict(id='S13', t0=76.67, t1=80.00, kind='proc', proc='strobe'),
    # —— 第五幕 · 成书 ——
    dict(id='S14', t0=80.00, t1=84.60, kind='proc', proc='covers'),
    dict(id='S15', t0=84.60, t1=92.00, kind='proc', proc='product'),
    dict(id='S16', t0=92.00, t1=94.30, kind='clip', src='v_man1', src_in=1.6, zoom=(1.02, 1.08), grade='warm'),
    dict(id='S17', t0=94.30, t1=98.80, kind='clip', src='v_sew', src_in=0.5, zoom=(1.00, 1.05), grade='warm'),
    dict(id='S18', t0=98.80, t1=101.00, kind='proc', proc='book'),     # 追问之书四卷（发布会实物图）
    dict(id='S19', t0=101.00, t1=105.00, kind='proc', proc='chat'),
    # —— 第六幕 · 蝶 ——
    dict(id='S20', t0=105.00, t1=109.50, kind='clip', src='v_fly', src_in=0.6, zoom=(1.00, 1.05), grade='dawn'),
    dict(id='S21', t0=109.50, t1=117.00, kind='clip', src='v_dawn', src_in=0.3, speed=1.0, zoom=(1.00, 1.06), grade='dawn', fade_out=1.0),
]

# 12 幅画：按年代排，不按月份。每幅半小节（1.667 s），切点全部落在第 1、3 拍。
PAINT_LEN = BAR / 2
PAINTINGS = [
    # src,  年份,   署名,                              画上的追问（12 期官方“本月追问”的压缩版）, 母题
    ('p06', '1112', '宋 · 赵佶《瑞鹤图》',                '审美的根脉，在当代怎样表达？',     '审美与传承'),
    ('p02', '1113', '宋 · 王希孟《千里江山图》',           '不同文明，为何走上不同道路？',     '山河与文明'),
    ('p04', '1490', '达·芬奇《维特鲁威人》',               '现代生活，适合我们的身体吗？',     '身体与健康'),
    ('p09', '1509', '拉斐尔《雅典学院》',                  '旧范式失效，如何重新理解世界？',   '认知与建构'),
    ('p11', '1550', '提香《审慎的寓言》',                  '长寿社会，会怎样改变我们的一生？', '人口与结构'),
    ('p10', '1563', '老彼得·勃鲁盖尔《巴别塔》',           '中西文化的精神差异，从何而来？',   '历史与宗教'),
    ('p01', '1565', '老彼得·勃鲁盖尔《雪中猎人》',         '我们究竟处在周期的哪个阶段？',     '经济与周期'),
    ('p05', '1752', '提埃波罗 · 维尔茨堡天顶画',           '怎样让不同的人走到一起？',         '合作与秩序'),
    ('p03', '1768', '德比的约瑟夫·赖特《气泵里的鸟实验》', '工具，又怎样重新塑造人？',         '技术与变革'),
    ('p07', '1824', '弗里德里希《冰海》',                  '地球正在经历怎样的变化？',         '气候与自然'),
    ('p08', '1875', '莫奈《撑阳伞的女人》',                '如何共同生活，又保有各自的人生？', '关系与生活'),
    ('p12', '1889', '梵高《星月夜》',                      '人生的意义，从何而来？',           '意义与人生'),
]
for i, (src, year, credit, q, theme) in enumerate(PAINTINGS):
    t0 = CUE['paint0'] + i * PAINT_LEN
    SHOTS.append(dict(id=f'P{i+1:02d}', t0=round(t0, 4), t1=round(t0 + PAINT_LEN, 4), kind='clip', src=src,
                      src_in=0.6, zoom=(1.03, 1.09), grade='paint', year=year, credit=credit, question=q, theme=theme))
SHOTS.sort(key=lambda s: s['t0'])

# 产品段的小节点（V16 的分句）
PRODUCT_BEATS = dict(month=84.60, question=85.61, scholar=87.05, founder=88.69, books=90.37)
JAN_QUESTION = '把今天放进更长的周期，\n我们究竟处在哪个阶段？'
JAN_BOOKS = [('大转型', 'book_15'), ('置身事内', 'book_38'), ('债务危机', 'book_08'), ('周期', 'book_12')]   # 1 月四本书，按官方阅读顺序

# 封面墙：12 张封面依次落下
COVER_T0, COVER_STEP = 80.05, 0.11

# 和 AI 的一问一答（画面与音效共用这组时间）。回复 103.75 打完，留 1.25 s 给观众读完再切蝴蝶
CHAT = dict(type0=101.25, type1=101.95, send=102.05, dots0=102.20, dots1=102.65, reply0=102.70, reply1=103.75,
            user='我该怎么选？', bot='先别急着选。这件事里，你真正害怕失去的是什么？')

# 大字排版事件（非字幕）
TITLES = [
    dict(t0=18.10, t1=21.55, kind='hook', lines=['是我在刷手机，', '还是手机，在刷我？'], at=[18.10, 19.75]),
    dict(t0=22.00, t1=26.50, kind='chips', text='猜你喜欢'),
    dict(t0=43.70, t1=46.10, kind='vertical', text='反者道之动'),
    dict(t0=48.75, t1=49.98, kind='center', text='是一个好问题。'),
    dict(t0=110.30, t1=116.40, kind='title', text='混沌，为追问而生', sub='HUNDUN · 2027 年度追问'),
    dict(t0=113.60, t1=116.40, kind='stinger', text='那么，你的问题是什么？'),
    dict(t0=114.40, t1=116.60, kind='credit', text='本片由 Astra 独立完成：听懂发布会录音、读完全部素材后，自主编剧 · 分镜 · 生成画面 · 作曲 · 配音 · 剪辑'),
]


def export(path):
    import json
    json.dump(dict(FPS=FPS, W=W, H=H, DUR=DUR, BPM=BPM, VO=VO, CUE=CUE, ASPECT=ASPECT, SHOTS=SHOTS,
                   PAINTINGS=PAINTINGS, TITLES=TITLES, PRODUCT_BEATS=PRODUCT_BEATS),
              open(path, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    import sys
    export(sys.argv[1] if len(sys.argv) > 1 else 'build/timeline.json')
    # 自检：镜头首尾相接、无空洞
    t = 0.0
    for s in SHOTS:
        assert abs(s['t0'] - t) < 1e-3, (s['id'], s['t0'], t)
        t = s['t1']
    assert abs(t - DUR) < 1e-3, t
    print('timeline ok:', len(SHOTS), 'shots,', DUR, 's')
