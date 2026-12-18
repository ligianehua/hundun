# 混沌 · 人类的追问（可编辑工程）

混沌学园 2027 改版共创视频投稿。117 秒品牌短片。编剧、分镜、画面调度、作曲、配音、剪辑都由 AI 独立完成。

**成片**：`release/混沌·人类的追问_1080p.mp4`（16:9，1920×1080，24 fps，−14 LUFS）　**封面**：`release/cover.jpg`

**怎么改、怎么重新出片**：见 [`编辑说明.md`](编辑说明.md)。

| 目录 / 文件 | 内容 |
|---|---|
| `film/timeline.py` | **唯一的时间真相源**：旁白起点、镜头表、十二幅画、大字排版、画幅、卡点 |
| `film/score.py` | 程序化作曲 + 音效 + 旁白混音 + 母带（72 BPM，D 小调 → D 大调） |
| `film/compose.py` | 逐帧合成器：调色、遮幅、字幕、排版、程序生成镜头（倒带隧道、闪切、封面墙、产品页、AI 对话） |
| `film/render.sh` | 一键出片 |
| `film/keyframes.py` | 关键帧导出：按时间码从合成器取帧（干净版 / 带字版）、每幕联系表、旁白与屏幕文字 SRT |
| `film/qc_audio.py` | 用离线 ASR 回读成片旁白，计算字错率 |
| `film/vo_lines.tsv` | 旁白原文 |
| `assets/vo/` | 20 句旁白音频及其停顿标注 |
| `assets/plates/` | 画面素材（可灵生成的镜头、名画活化） |
| `assets/samples/` | 乐器采样（CC-BY 3.0） |
| `assets/source/` | 发布会资料：12 期封面、48 本书封、追问之书、小馄饨 |
| `storyboard/` | **53 张横屏关键帧**（`clean/` 无字参考，`text/` 与成片一致）、联系表、`subs/旁白字幕.srt`、`subs/屏幕文字.srt`，索引见 [`storyboard/README.md`](storyboard/README.md) |
| `film/astra.py` | Astra 重拍包：25 个生成镜头的首帧 / 尾帧（原素材第 0 帧 / 末帧）、中文提示词、生成时长与回填流程 → `storyboard/astra/`；`--pack 文件.zip` 打成交给 Astra 的压缩包（包内全英文文件名，Windows 解压不乱码） |
| `film/astra_check.py` | 回收检查（`film/astra.py --check 文件夹 [--fix]`）：时长、帧率、画幅、文件名、首帧一致性；S08 / S11 卡点按亮度曲线自动对齐，补救参数写进 `timing.json` |
| `storyboard/astra/` | **Astra 重拍包**：`首帧/`、`尾帧/`、[`提示词.md`](storyboard/astra/提示词.md)、`批量.csv`、`prompts.json`；生成后按文件名放进一个文件夹，`bash film/render.sh 文件夹` 重出整片 |
| `docs/01_素材记忆.md` | 2 小时 25 分钟直播录音稿、28 页发布会资料消化后的事实底稿 |
| `docs/02_竞品拆解.md` | 已发布共创视频的拆解 |
| `docs/03_导演手册_v1.md` | **成片版导演手册**：逐段结构、声音暗扣、视觉系统、取舍 |
| `docs/03_导演手册_v0.md` | 前期方案（保留作对照） |
| `tools/` | 字体、采样、模型的一键下载脚本 |

## 质检结果（v1）

- 时长 117.00 s，2808 帧
- 响度 −14.0 LUFS，真峰值 −1.3 dBTP；两处设计静默为数字静音
- 每句旁白比背景高 ≥ 11 dB
- 成片旁白 ASR 回读整体字错率 1.8%，剩余全部是同音字
