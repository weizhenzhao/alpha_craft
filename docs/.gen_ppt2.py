"""生成阳光风格 PPT v2:详情页嵌入研报图表
数据源: quantsplaybook-review.html 的 R/TEXTS + .qp_figs/ 图片
"""
import json
import math

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HTML = "/Volumes/Elements/alpha_craft/docs/quantsplaybook-review.html"
FIGS_JSON = "/Volumes/Elements/alpha_craft/docs/.qp_figs.json"
OUT = "/Volumes/Elements/alpha_craft/docs/quantsplaybook-review.pptx"

html = open(HTML, encoding="utf-8").read()


def extract_obj(marker):
    i = html.index(marker)
    seg = html[i + len(marker) :].lstrip()
    opener = seg[0]
    if opener not in "{[":
        raise ValueError(marker)
    closer = {"{": "}", "[": "]"}[opener]
    depth = 0
    in_str = False
    quote = ""
    start = i + len(marker) + (len(html[i + len(marker) :]) - len(seg))
    k = start
    while k < len(html):
        ch = html[k]
        if in_str:
            if ch == "\\":
                k += 1
            elif ch == quote:
                in_str = False
        elif ch == '"':
            in_str = True
            quote = ch
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return json.loads(html[start : k + 1])
        k += 1
    raise ValueError(marker)


R = extract_obj("const R = ")
TEXTS = extract_obj("const TEXTS = ")
FIGS = json.load(open(FIGS_JSON, encoding="utf-8"))
# 合并条目 feat-dist(一/二) 的第二张图别名
if "feat-dist2" in FIGS:
    FIGS["feat-dist-2"] = FIGS["feat-dist2"]

CREAM = RGBColor(0xFF, 0xF9, 0xEC)
WARM = RGBColor(0xFF, 0xF3, 0xD6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
AMBER = RGBColor(0xE8, 0x89, 0x0C)
AMBER_DEEP = RGBColor(0xC9, 0x6F, 0x00)
SUN = RGBColor(0xFF, 0xB0, 0x20)
BROWN = RGBColor(0x3D, 0x2E, 0x1E)
MUTED = RGBColor(0x7A, 0x6A, 0x55)
FAINT = RGBColor(0xA8, 0x97, 0x7E)
LINE = RGBColor(0xF0, 0xE2, 0xC8)
OK = RGBColor(0x2E, 0x7D, 0x32)
OK_BG = RGBColor(0xE8, 0xF5, 0xE9)
WARN = RGBColor(0x9A, 0x6F, 0x00)
WARN_BG = RGBColor(0xFF, 0xF8, 0xE1)
LOW_BG = RGBColor(0xF6, 0xF1, 0xE7)
BAD = RGBColor(0xC6, 0x28, 0x28)
BAD_BG = RGBColor(0xFD, 0xED, 0xED)
BLUE = RGBColor(0x15, 0x65, 0xC0)
BLUE_BG = RGBColor(0xE8, 0xF2, 0xFD)
SECTION_BG = RGBColor(0xFD, 0xEE, 0xD3)
ABSTRACT_BG = RGBColor(0xFF, 0xF8, 0xE6)

SW, SH = Inches(13.333), Inches(7.5)
prs = Presentation()
prs.slide_width = SW
prs.slide_height = SH
BLANK = prs.slide_layouts[6]


def bg(slide, color=CREAM):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def rect(slide, x, y, w, h, fill=None, line=None, radius=None):
    from pptx.enum.shapes import MSO_SHAPE

    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE, x, y, w, h)
    if radius is not None:
        try:
            shp.adjustments[0] = radius
        except Exception:
            pass
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    shp.shadow.inherit = False
    return shp


def text(slide, x, y, w, h, runs, size=14, color=BROWN, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.15):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    if isinstance(runs, str):
        runs = [runs]
    for i, item in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        if isinstance(item, str):
            item = {"t": item}
        r = p.add_run()
        r.text = item.get("t", "")
        f = r.font
        f.size = Pt(item.get("size", size))
        f.bold = item.get("bold", bold)
        f.color.rgb = item.get("color", color)
        f.name = "PingFang SC"
    return tb


def badge_colors(u):
    return {"高": (OK, OK_BG), "中": (WARN, WARN_BG), "低": (MUTED, LOW_BG)}[u]


def today_badge(k):
    return {"alive": ("仍可用", OK, OK_BG), "residual": ("需改造", BLUE, BLUE_BG), "decay": ("衰减", WARN, WARN_BG), "dead": ("失效", BAD, BAD_BG)}[k]


def footer(slide, idx):
    rect(slide, Inches(0), SH - Inches(0.28), SW, Inches(0.28), fill=WARM)
    text(slide, Inches(0.5), SH - Inches(0.30), Inches(6), Inches(0.24), "QuantsPlaybook 研报梳理 · 日频选股因子参考", size=9, color=FAINT)
    text(slide, SW - Inches(1.2), SH - Inches(0.30), Inches(0.7), Inches(0.24), str(idx), size=9, color=FAINT, align=PP_ALIGN.RIGHT)


def sun_icon(slide, x, y, size=Inches(0.5)):
    from pptx.enum.shapes import MSO_SHAPE

    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, x + size / 4, y + size / 4, size / 2, size / 2)
    c.fill.solid()
    c.fill.fore_color.rgb = SUN
    c.line.fill.background()
    c.shadow.inherit = False
    cx, cy = x + size / 2, y + size / 2
    for k in range(8):
        ang = k * math.pi / 4
        ln = slide.shapes.add_connector(1, Emu(int(cx + math.cos(ang) * size * 0.34)), Emu(int(cy + math.sin(ang) * size * 0.34)), Emu(int(cx + math.cos(ang) * size * 0.48)), Emu(int(cy + math.sin(ang) * size * 0.48)))
        ln.line.color.rgb = SUN
        ln.line.width = Pt(2.2)


# ===== 封面 =====
s = prs.slides.add_slide(BLANK)
bg(s)
rect(s, Inches(0), Inches(0), SW, Inches(0.18), fill=SUN)
sun_icon(s, Inches(5.9), Inches(1.15), Inches(1.5))
text(s, Inches(1), Inches(2.9), Inches(11.33), Inches(1.1), "QuantsPlaybook 研报梳理", size=44, bold=True, color=AMBER_DEEP, align=PP_ALIGN.CENTER)
text(s, Inches(1), Inches(4.0), Inches(11.33), Inches(0.5), "日频选股因子参考 · 持仓 3~5 天视角", size=20, color=MUTED, align=PP_ALIGN.CENTER)
cats = [("B", "因子构建类", 25), ("C", "择时类", 27), ("A", "量化基本面", 2), ("D", "组合优化", 2)]
cw, gap = Inches(2.2), Inches(0.35)
x0 = (SW - (cw * 4 + gap * 3)) / 2
for i, (code, name, n) in enumerate(cats):
    x = x0 + i * (cw + gap)
    rect(s, x, Inches(5.0), cw, Inches(1.25), fill=WHITE, line=LINE, radius=0.18)
    text(s, x, Inches(5.18), cw, Inches(0.5), str(n), size=26, bold=True, color=AMBER_DEEP, align=PP_ALIGN.CENTER)
    text(s, x, Inches(5.75), cw, Inches(0.35), f"{code} · {name}", size=12, color=MUTED, align=PP_ALIGN.CENTER)
text(s, Inches(1), Inches(6.55), Inches(11.33), Inches(0.35), "评估基准:日频级别、持仓 3~5 天的股票涨跌预测 · 2026-08-17", size=11, color=FAINT, align=PP_ALIGN.CENTER)

# ===== 结论速览 =====
s = prs.slides.add_slide(BLANK)
bg(s)
rect(s, Inches(0.5), Inches(0.45), SW - Inches(1), Inches(0.9), fill=WARM, line=LINE, radius=0.25)
text(s, Inches(0.85), Inches(0.62), Inches(9), Inches(0.55), "结论速览", size=22, bold=True, color=AMBER_DEEP)
sun_icon(s, Inches(12.1), Inches(0.6), Inches(0.5))
text(s, Inches(0.85), Inches(1.6), Inches(11.7), Inches(4.6), [
    {"t": "核心金矿:B-因子构建类(25 篇)", "bold": True, "size": 16, "color": AMBER_DEEP, "space_after": 6},
    {"t": "价量微观结构、动量、行为金融、波动率、筹码五个子类几乎都能直接做成日频选股因子。", "size": 14, "space_after": 12},
    {"t": "择时类(27 篇)多数是指数层面", "bold": True, "size": 16, "color": AMBER_DEEP, "space_after": 6},
    {"t": "但个股趋势预测、北向资金、价量共振、形态识别四篇可下沉到个股;CSVC/情绪/扩散指标可做 regime 状态变量。", "size": 14, "space_after": 12},
    {"t": "基本面(A)与组合优化(D)帮助有限", "bold": True, "size": 16, "color": AMBER_DEEP, "space_after": 6},
    {"t": "基本面季度频与 3~5 日错配;组合优化属组合层方法。项目已落地:alpha206(上下影线)、alpha207(振幅)。", "size": 14, "space_after": 12},
    {"t": "怎么读「有效/最强」", "bold": True, "size": 16, "color": AMBER_DEEP, "space_after": 6},
    {"t": "「有效」= 规律准(RankIC 高),不是因子数字大。乘不乘负号决定高好还是低好;接入前先测 RankIC 防方向翻转。", "size": 14},
], line_spacing=1.3)
footer(s, 2)

# ===== 高价值表(分页) =====
page_no = 3
high = [r for r in R if r["usefulness"] == "高"]
today_labels = {"alive": "仍可用", "residual": "需改造", "decay": "衰减", "dead": "失效"}
PER_PAGE = 12
for pg in range(0, len(high), PER_PAGE):
    chunk = high[pg : pg + PER_PAGE]
    s = prs.slides.add_slide(BLANK)
    bg(s)
    rect(s, Inches(0.5), Inches(0.45), SW - Inches(1), Inches(0.9), fill=WARM, line=LINE, radius=0.25)
    text(s, Inches(0.85), Inches(0.62), Inches(11), Inches(0.55), f"最推荐落地:高价值研报({len(high)} 篇) · {pg // PER_PAGE + 1}/{-(-len(high) // PER_PAGE)}", size=22, bold=True, color=AMBER_DEEP)
    col_x = [Inches(0.7), Inches(5.6), Inches(7.3), Inches(8.6), Inches(10.2)]
    col_w = [Inches(4.8), Inches(1.6), Inches(1.2), Inches(1.5), Inches(2.5)]
    headers = ["研报/策略", "子类", "对3~5日", "今日状态", "因子方向速记"]
    rect(s, Inches(0.6), Inches(1.5), SW - Inches(1.2), Inches(0.42), fill=SUN, radius=0)
    for i, htxt in enumerate(headers):
        text(s, col_x[i], Inches(1.55), col_w[i], Inches(0.32), htxt, size=12, bold=True, color=WHITE)
    row_y, row_h = Inches(2.0), Inches(0.42)
    for i, r in enumerate(chunk):
        y = row_y + i * row_h
        if i % 2 == 0:
            rect(s, Inches(0.6), y - Inches(0.02), SW - Inches(1.2), row_h, fill=WHITE)
        text(s, col_x[0], y, col_w[0], Inches(0.3), r["name"], size=11, bold=True)
        text(s, col_x[1], y, col_w[1], Inches(0.3), r["sub"], size=10, color=MUTED)
        text(s, col_x[2], y, col_w[2], Inches(0.3), r["usefulness"], size=11, color=OK, bold=True)
        tk = r["today"]["k"]
        tc = {"alive": OK, "residual": BLUE, "decay": WARN, "dead": BAD}[tk]
        text(s, col_x[3], y, col_w[3], Inches(0.3), today_labels[tk], size=11, color=tc, bold=True)
        dr = r.get("direction", "")
        short = dr.split("。")[0][:40] if dr else "—"
        text(s, col_x[4], y, col_w[4], Inches(0.3), short, size=9.5, color=MUTED)
    footer(s, page_no)
    page_no += 1

# ===== 分类目录 =====
cat_pages = [
    ("B", "B · 因子构建类(25 篇) — 核心金矿", [r for r in R if r["cat"] == "B"]),
    ("C", "C · 择时类(27 篇) — 指数层面为主", [r for r in R if r["cat"] == "C"]),
    ("AD", "A · 量化基本面(2) 与 D · 组合优化(2)", [r for r in R if r["cat"] in ("A", "D")]),
]
for code, title, rows in cat_pages:
    s = prs.slides.add_slide(BLANK)
    bg(s)
    rect(s, Inches(0.5), Inches(0.4), SW - Inches(1), Inches(0.8), fill=WARM, line=LINE, radius=0.25)
    text(s, Inches(0.85), Inches(0.55), Inches(11.5), Inches(0.5), title, size=20, bold=True, color=AMBER_DEEP)
    per_col = 14 if code != "AD" else 4
    colw = Inches(5.9)
    for i, r in enumerate(rows):
        col = i // per_col
        rowi = i % per_col
        x = Inches(0.7) + col * Inches(6.1)
        y = Inches(1.45) + rowi * Inches(0.41)
        fc, _bc = badge_colors(r["usefulness"])
        rect(s, x, y + Inches(0.05), Inches(0.16), Inches(0.16), fill=fc, radius=0.5)
        ucolor = {"高": OK, "中": WARN, "低": MUTED}[r["usefulness"]]
        text(s, x + Inches(0.26), y, Inches(0.28), Inches(0.3), r["usefulness"], size=10, color=ucolor, bold=True)
        text(s, x + Inches(0.56), y, colw - Inches(0.6), Inches(0.3), r["name"], size=11, bold=True)
        text(s, x + Inches(0.56), y + Inches(0.17), colw - Inches(0.6), Inches(0.22), r["source"] + " · " + r["sub"], size=8.5, color=FAINT)
    footer(s, page_no)
    page_no += 1

# ===== 详情页(带图) =====
import os

FIGDIR = "/Volumes/Elements/alpha_craft/docs/.qp_figs"
from PIL import Image


def add_figs_ppt(slide, rid, x, y, max_w, max_h):
    """嵌入研报图(最多2张,横排),返回使用张数"""
    keys = [rid]
    if f"{rid}-2" in FIGS:
        keys.append(f"{rid}-2")
    n = 0
    slot_w = max_w / len(keys) if len(keys) > 1 else max_w
    for i, k in enumerate(keys):
        info = FIGS.get(k)
        if not info:
            continue
        p = os.path.join(FIGDIR, info["file"])
        if not os.path.exists(p):
            continue
        im = Image.open(p)
        iw, ih = im.size
        sw_ = slot_w - Inches(0.1) * len(keys)
        scale = min(sw_ / iw, max_h / ih, 1.0)
        w, h = int(iw * scale), int(ih * scale)
        px = x + i * slot_w + (slot_w - w) / 2
        py = y + (max_h - h) / 2
        slide.shapes.add_picture(p, int(px), int(py), width=w, height=h)
        n += 1
    return n


for r in R:
    s = prs.slides.add_slide(BLANK)
    bg(s)
    rect(s, Inches(0), Inches(0), SW, Inches(1.15), fill=WARM)
    rect(s, Inches(0), Inches(1.15), SW, Inches(0.06), fill=SUN)
    text(s, Inches(0.55), Inches(0.18), Inches(9.6), Inches(0.75), r["name"], size=24, bold=True, color=BROWN, anchor=MSO_ANCHOR.MIDDLE)
    bx = Inches(10.3)
    fc, fbg = badge_colors(r["usefulness"])
    rect(s, bx, Inches(0.42), Inches(0.75), Inches(0.34), fill=fbg, radius=0.5)
    text(s, bx, Inches(0.46), Inches(0.75), Inches(0.28), r["usefulness"], size=12, bold=True, color=fc, align=PP_ALIGN.CENTER)
    tlabel, tcolor, tbg = today_badge(r["today"]["k"])
    rect(s, bx + Inches(1.5), Inches(0.42), Inches(1.0), Inches(0.34), fill=tbg, radius=0.5)
    text(s, bx + Inches(1.5), Inches(0.46), Inches(1.0), Inches(0.28), tlabel, size=10.5, bold=True, color=tcolor, align=PP_ALIGN.CENTER)

    has_fig = r["id"] in FIGS or (r["id"] + "-2") in FIGS
    # ---- 左列:总结 + 摘要 ----
    lx, lw = Inches(0.55), Inches(6.5)
    y = Inches(1.5)
    rect(s, lx, y, lw, Inches(0.4), fill=SUN, radius=0.15)
    text(s, lx + Inches(0.15), y + Inches(0.05), lw - Inches(0.3), Inches(0.3), "高度总结", size=13, bold=True, color=WHITE)
    # 总结高度按内容
    sum_lines = math.ceil(len(r["summary"]) / 52)
    sum_h = Inches(0.5) + Inches(0.2) * sum_lines
    rect(s, lx, y + Inches(0.42), lw, sum_h, fill=WHITE, line=LINE, radius=0.08)
    text(s, lx + Inches(0.15), y + Inches(0.52), lw - Inches(0.3), sum_h - Inches(0.2), r["summary"], size=11, color=BROWN, line_spacing=1.25)
    y2 = y + Inches(0.42) + sum_h + Inches(0.15)
    # 摘要
    t = TEXTS.get(r["id"], {})
    abs_txt = (t.get("abstract") or "").strip()
    if abs_txt:
        rect(s, lx, y2, lw, Inches(0.4), fill=AMBER, radius=0.15)
        text(s, lx + Inches(0.15), y2 + Inches(0.05), lw - Inches(0.3), Inches(0.3), "★ 研报摘要(原文)", size=13, bold=True, color=WHITE)
        abs_h = SH - Inches(1.45) - y2 - Inches(0.42)
        rect(s, lx, y2 + Inches(0.42), lw, abs_h, fill=ABSTRACT_BG, line=LINE, radius=0.08)
        max_chars = int(abs_h / Inches(0.185) * 46)
        shown = abs_txt[:max_chars] + ("…" if len(abs_txt) > max_chars else "")
        text(s, lx + Inches(0.15), y2 + Inches(0.52), lw - Inches(0.3), abs_h - Inches(0.2), shown, size=10.5, color=RGBColor(0x4A, 0x3A, 0x22), line_spacing=1.28)
    else:
        ex = r.get("example", {})
        if ex:
            rect(s, lx, y2, lw, Inches(0.4), fill=AMBER, radius=0.15)
            text(s, lx + Inches(0.15), y2 + Inches(0.05), lw - Inches(0.3), Inches(0.3), "★ 要点速记", size=13, bold=True, color=WHITE)
            abs_h = SH - Inches(1.45) - y2 - Inches(0.42)
            rect(s, lx, y2 + Inches(0.42), lw, abs_h, fill=ABSTRACT_BG, line=LINE, radius=0.08)
            body = (ex.get("how", "") + " " + (ex.get("takeaway", "")))[:600]
            max_chars = int(abs_h / Inches(0.185) * 46)
            shown = body[:max_chars] + ("…" if len(body) > max_chars else "")
            text(s, lx + Inches(0.15), y2 + Inches(0.52), lw - Inches(0.3), abs_h - Inches(0.2), shown, size=10.5, color=RGBColor(0x4A, 0x3A, 0x22), line_spacing=1.28)

    # ---- 右列:4 板块 + 图 ----
    rx, rw = Inches(7.35), Inches(5.45)
    yy = Inches(1.5)
    fig_h = Inches(2.35) if has_fig else Inches(0)
    y_max = SH - Inches(1.45) - fig_h - (Inches(0.55) if has_fig else Inches(0.1))
    sections = [
        ("因子值是高好还是低好", r.get("direction", "—")),
        ("主要捕捉什么行情", r["regime"]),
        ("验证与测试数据", r["data"]),
        ("放到今天还会起作用吗", r["today"]["t"]),
    ]
    for title, body in sections:
        lines = math.ceil(len(body) / 45)
        h = Inches(0.42) + Inches(0.185) * lines
        if yy + Inches(0.38) + h > y_max:
            avail = y_max - yy - Inches(0.44)
            if avail < Inches(0.5):
                break
            h = avail
        rect(s, rx, yy, rw, Inches(0.36), fill=SECTION_BG, radius=0.15)
        text(s, rx + Inches(0.12), yy + Inches(0.03), rw - Inches(0.24), Inches(0.3), title, size=12, bold=True, color=AMBER_DEEP)
        max_chars = int(h / Inches(0.185) * 45) - 8
        shown = body[:max_chars] + ("…" if len(body) > max_chars else "")
        rect(s, rx, yy + Inches(0.38), rw, h, fill=WHITE, line=LINE, radius=0.08)
        text(s, rx + Inches(0.12), yy + Inches(0.46), rw - Inches(0.24), h - Inches(0.16), shown, size=10, color=MUTED, line_spacing=1.22)
        yy += h + Inches(0.44)

    # ---- 右列底部:研报图示 ----
    if has_fig:
        nfigs = 2 if (r["id"] + "-2") in FIGS else 1
        fy = SH - Inches(1.45) - Inches(2.3)
        rect(s, rx, fy, rw, Inches(0.3), fill=SECTION_BG, radius=0.2)
        text(s, rx + Inches(0.12), fy + Inches(0.02), rw - Inches(0.24), Inches(0.26), f"▣ 研报图示({nfigs} 张)", size=10.5, bold=True, color=AMBER_DEEP)
        rect(s, rx, fy + Inches(0.34), rw, Inches(2.3) - Inches(0.36), fill=WHITE, line=LINE, radius=0.08)
        add_figs_ppt(s, r["id"], rx + Inches(0.06), fy + Inches(0.4), rw - Inches(0.12), Inches(2.3) - Inches(0.48))

    # 底部
    text(s, Inches(0.55), SH - Inches(0.85), Inches(12.2), Inches(0.3), "因子: " + " · ".join(r["factors"][:5]), size=10, color=AMBER_DEEP, bold=True)
    text(s, Inches(0.55), SH - Inches(0.55), Inches(12.2), Inches(0.26), "来源:" + r["source"] + "  |  " + (r["refs"][0][:80] if r.get("refs") else ""), size=8.5, color=FAINT)
    footer(s, page_no)
    page_no += 1

prs.save(OUT)
print(f"已生成 {OUT}: {len(prs.slides.__iter__.__self__._sldIdLst)} 页" if False else f"已生成 {OUT}: {page_no - 1} 页")
