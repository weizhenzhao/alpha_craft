"""从 QuantsPlaybook 研报 PDF 提取图表图片。
策略:
1. 优先取 PDF 内嵌位图(券商研报的净值曲线多为整图嵌入)
2. 无内嵌图时,用矢量图形簇聚类(页面上密集的绘图指令块)裁剪渲染
输出: docs/.qp_figs/{id}.jpg + .qp_figs.json (id -> {file, caption})
"""
import json
import os
import re
from collections import defaultdict

import pymupdf

REPO = "/Users/zhaoweizhen/Downloads/QuantsPlaybook-master"
OUTDIR = "/Volumes/Elements/alpha_craft/docs/.qp_figs"
OUTJSON = "/Volumes/Elements/alpha_craft/docs/.qp_figs.json"
PAGES_JSON = "/Volumes/Elements/alpha_craft/docs/.qp_pages.json"

os.makedirs(OUTDIR, exist_ok=True)

# id -> pdf 相对路径(与上次提取一致,含子目录完整路径)
PDF_MAP = {
    "buy-pressure": "B-因子构建类/基于量价关系度量股票的买卖压力/20191029-东方证券- 因子选股系列研究六十：基于量价关系度量股票的买卖压力.pdf",
    "reversal-micro": "B-因子构建类/开源证券-市场微观结构研究系列（1）：A股反转之力的微观来源/20191223-开源证券-市场微观结构研究系列（1）：A股反转之力的微观来源.pdf",
    "amplitude": "B-因子构建类/振幅因子的隐藏结构/20200516-开源证券-市场微观结构研究系列（7）：振幅因子的隐藏结构.pdf",
    "smart-money": "B-因子构建类/聪明钱因子模型的2.0版本/20200209-开源证券-市场微观结构研究系列（3）：聪明钱因子模型的2.0版本.pdf",
    "apm": "B-因子构建类/APM因子模型/20200307-开源证券-市场微观结构研究系列（5）：APM因子模型的进阶版.pdf",
    "shadow": "B-因子构建类/上下影线因子/20200619-东吴证券-“技术分析拥抱选股因子”系列研究（二）：上下影线，蜡烛好还是威廉好？.pdf",
    "ma-conv": "B-因子构建类/开源证券-开源量化评论（91）：形态识别，均线的收敛与发散/docs/20240414-开源证券-开源量化评论（91）：形态识别，均线的收敛与发散.pdf",
    "mom-construct": "B-因子构建类/A股市场中如何构造动量因子？/20200721-开源证券-开源量化评论（3）：A股市场中如何构造动量因子？.pdf",
    "mom-revisit": "B-因子构建类/再论动量因子/20190615-光大证券-多因子系列报告之二十二：再论动量因子.pdf",
    "team-coin": "B-因子构建类/个股动量效应的识别及球队硬币因子/参考/20220611-方正证券-多因子选股系列研究之四：个股动量效应识别及“球队硬币”因子构建.pdf",
    "idvol": "B-因子构建类/剔除跨期截面相关性的纯真波动率因子/20200528-东吴证券-“波动率选股因子”系列研究（一）：寻找特质波动率中的纯真信息，剔除跨期截面相关性的纯真波动率因子.pdf",
    "cgo": "B-因子构建类/处置效应因子/20170707-广发证券-行为金融因子研究之一：资本利得突出量CGO与风险偏好.pdf",
    "str": "B-因子构建类/凸显理论STR因子/参考/20221214-招商证券-“青出于蓝”系列研究之四：行为金融新视角，“凸显性收益”因子STR.pdf",
    "hp-corr": "B-因子构建类/高频价量相关性，意想不到的选股因子/20200223_东吴证券_“技术分析拥抱选股因子”系列研究（一）：高频价量相关性，意想不到的选股因子.pdf",
    "idx-enhance": "B-因子构建类/多因子指数增强/【华泰金工】指数增强方法汇总及实例20180531.pdf",
    "factor-timing": "B-因子构建类/因子择时/光大证券-Alpha1.0&Alpha2.pdf",
    "industry-vp": "B-因子构建类/行业有效量价因子与行业轮动策略/【华西证券】金融工程研究报告：行业有效量价因子与行业轮动策略【洞见研报DJyanbao.com】.pdf",
    "gold-stock": "B-因子构建类/金股增强策略/20220822_浙商证券_投资策略_金融工程深度：金股数据库及金股组合增强策略（一）.pdf",
    "fund-alpha": "B-因子构建类/来自优秀基金经理的超额收益/20191127-东方证券-《因子选股系列研究之六十二》：来自优秀基金经理的超额收益.pdf",
    "fund-overweight": "B-因子构建类/基金重仓超配因子及其对指数增强组合的影响/20200707-海通证券-选股因子系列研究（六十八）：基金重仓超配因子及其对指数增强组合的影响.pdf",
    "lifecycle": "B-因子构建类/企业生命周期/20220225-招商证券-“因时制宜”系列研究之二：基于企业生命周期的因子有效性分析.pdf",
    "point-eff": "C-择时类/基于点位效率理论的个股趋势预测研究/20210917-兴业证券-花开股市，相似几何系列二：基于点位效率理论的个股趋势预测研究.pdf",
    "vol-res": "C-择时类/成交量的奥秘_另类价量共振指标的择时/参考/2019-02-22_华创证券_金融工程_成交量的奥秘：另类价量共振指标的择时.pdf",
    "northbound": "C-择时类/北向资金交易能力一定强吗/20200624-安信证券-金融工程主题报告：北向资金交易能力一定强吗.pdf",
    "ta-framework": "C-择时类/技术分析算法框架与实战/20210831_中泰证券_破解“看图”之谜：技术分析算法、框架与实战.pdf",
    "rsrs": "C-择时类/RSRS择时指标/20191117-光大证券-技术指标系列报告之六：RSRS择时~回顾与改进.pdf",
    "qrs": "C-择时类/QRS择时信号/参考/20210121-中金公司-量化择时系列（1）：金融工程视角下的技术择时艺术.pdf",
    "low-lag": "C-择时类/低延迟趋势线与交易择时/20170303-广发证券-低延迟趋势线与交易择时.pdf",
    "ma-channel": "C-择时类/均线交叉结合通道突破择时研究/20180410-申万宏源-均线交叉结合通道突破择时研究.pdf",
    "icu": "C-择时类/ICU均线/参考/20230412_中泰证券_“均线”才是绝对收益利器-ICU均线下的择时策略.pdf",
    "alligator": "C-择时类/基于鳄鱼线的指数择时及轮动策略/参考/20240507-招商证券-金融工程：基于鳄鱼线的指数择时及轮动策略.pdf",
    "saucer": "C-择时类/技术分析算法框架与实战二/20211231_中泰证券_技术分析算法、框架与实战之二：识别“圆弧底”.pdf",
    "trend-def": "C-择时类/趋与势的量化定义研究/数量化专题之六十四_趋与势的量化定义研究_2015-08-10_国泰君安.pdf",
    "rs-vol": "C-择时类/基于相对强弱下单向波动差值应用/20151022-国信证券-市场波动率研究：基于相对强弱下单向波动差值应用.pdf",
    "csvc": "C-择时类/CSVC框架及熊牛指标/择时-20190927-华泰证券-华泰金工量化择时系列：波动率与换手率构造牛熊指标.pdf",
    "sentiment": "C-择时类/投资者情绪指数择时模型/20140804_国信证券_量化择时系列报告之二：国信投资者情绪指数择时模型.pdf",
    "nhnl": "C-择时类/行业指数顶部和底部信号/华福证券-市场情绪指标专题（五）：行业指数顶部和底部信号，净新高占比（（NH~NL）%）-230302.pdf",
    "cck": "C-择时类/基于CCK模型的股票市场羊群效应研究/20181128-国泰君安-数量化专题之一百二十二：基于CCK模型的股票市场羊群效应研究.pdf",
    "diffusion": "C-择时类/扩散指标/择时-20190924-东北证券-金融工程研究报告：扩散指标择时研究之一，基本用法.pdf",
    "feat-dist": "C-择时类/特征分布建模择时/参考/2022-06-17_华创证券_金融工程_特征分布建模择时系列之一：物极必反，龙虎榜机构模型.pdf",
    "feat-dist2": "C-择时类/特征分布建模择时系列之二/20220805_华创证券_宏观研究_特征分布建模择时系列之二：物极必反，巧妙做空，特征成交量，模型终完备.pdf",
    "tsharpe": "C-择时类/时变夏普/20101028-国海证券-新量化择时指标之二：时变夏普比率把握长中短趋势.pdf",
    "hht": "C-择时类/结合改进HHT模型和分类算法的交易策略/参考/20241210-招商证券-技术择时系列研究：结合改进HHT模型和分类算法的交易策略.pdf",
    "trader-co": "C-择时类/Trader-Company集成算法交易策略/参考/20220517_浙商证券_金融工程_一种自适应寻找市场alpha的方法：“trader-company”集成算法交易策略.pdf",
    "etf-idm": "C-择时类/另类ETF交易策略：日内动量/参考/20240809-西部证券-指数化配置系列研究（1）：另类ETF交易策略，日内动量.pdf",
    "high-moment": "C-择时类/指数高阶矩择时/20150520-广发证券-交易性择时策略研究之八：指数高阶矩择时策略.pdf",
    "cvix": "C-择时类/C-VIX中国版VIX编制手册/参考/20200317_浙商证券_金融工程_衍生品系列（一）：c-vix：中国版vix编制手册.pdf",
    "wavelet": "C-择时类/小波分析/20100621-国信证券-基于小波分析和支持向量机的指数预测模型.pdf",
    "rober": "A-量化基本面/申万大师系列十三/20151019-申万宏源-申万大师系列.价值投资篇之十三：罗伯.瑞克超额现金流选股法则.pdf",
    "ffscore": "A-量化基本面/华泰FFScore/20170209-华泰证券-华泰价值选股之FFScore模型：比乔斯基选股模型A股实证研究.pdf",
    "de-opt": "D-组合优化/DE算法下的组合优化/20191101-浙商证券-FOF组合系列（一）：回撤最小目标下的偏债FOF组合构建以，一家公募产品为例.pdf",
    "mlt-tsmom": "D-组合优化/MLT_TSMOM/参考/Constructing Time-Series Momentum Portfolios with Deep Multi-Task Learning.pdf",
}

# 图表关键词:用于找包含这些词附近的图
FIG_WORDS = ["净值", "回测", "分组", "多空", "超额", "IC", "走势", "示意", "分布", "构建", "示意图", "绩效", "表现"]


def page_score(page, words):
    txt = page.get_text()
    return sum(1 for w in words if w in txt)


def pick_fig_page(doc):
    """选图表最多的正文页(跳过首页和目录页)"""
    best, best_score = None, -1
    for pno in range(1, min(len(doc), 15)):
        page = doc[pno]
        txt = page.get_text()
        if "目  录" in txt or txt.count("....") > 5:  # 目录页特征
            continue
        sc = page_score(page, FIG_WORDS)
        n_img = len(page.get_images(full=True))
        sc += n_img * 2  # 有内嵌图的页优先
        if sc > best_score:
            best, best_score = pno, sc
    if best is None:
        best = 1
    return best, best_score


def extract_image_from_page(doc, pno, rid, idx):
    """从指定页提取最合适的图:先内嵌位图,后矢量簇"""
    page = doc[pno]
    # 1) 内嵌位图
    imgs = page.get_images(full=True)
    cands = []
    for xref, *rest in imgs:
        try:
            info = doc.extract_image(xref)
            w, h = info["width"], info["height"]
            if w < 300 or h < 150:  # 太小是 logo/图标
                continue
            if w / h > 6 or h / w > 4:  # 细长条多为分隔线
                continue
            pix = pymupdf.Pixmap(doc, xref)
            if pix.alpha or pix.n - pix.alpha > 3:
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            cands.append((w * h, pix))
        except Exception:
            continue
    if cands:
        cands.sort(key=lambda x: -x[0])
        area, pix = cands[0]
        if pix.alpha:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        fname = f"{rid}.png"
        pix.save(os.path.join(OUTDIR, fname))
        pix = None
        return fname, "位图"
    # 2) 矢量图形簇:找 drawing 指令密集的矩形区域
    drawings = page.get_drawings()
    if not drawings:
        return None, "无图"
    # 聚类:按矩形合并重叠的绘图块
    boxes = []
    for d in drawings:
        r = d["rect"]
        if r.width < 60 or r.height < 40:
            continue
        boxes.append([r.x0, r.y0, r.x1, r.y1])
    if not boxes:
        return None, "无大块矢量"
    # 简单合并
    changed = True
    while changed and len(boxes) > 1:
        changed = False
        out = []
        for b in boxes:
            merged = False
            for o in out:
                if not (b[2] < o[0] - 20 or b[0] > o[2] + 20 or b[3] < o[1] - 20 or b[1] > o[3] + 20):
                    o[0] = min(o[0], b[0]); o[1] = min(o[1], b[1]); o[2] = max(o[2], b[2]); o[3] = max(o[3], b[3])
                    merged = True
                    changed = True
                    break
            if not merged:
                out.append(b)
        boxes = out
    # 选面积最大且不太扁的块
    boxes.sort(key=lambda b: -((b[2] - b[0]) * (b[3] - b[1])))
    for b in boxes:
        w, h = b[2] - b[0], b[3] - b[1]
        if w / h > 5 or h / w > 3:
            continue
        clip = pymupdf.Rect(b[0] - 6, b[1] - 6, b[2] + 6, b[3] + 6) & page.rect
        if clip.width < 120 or clip.height < 80:
            continue
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2.2, 2.2), clip=clip)
        fname = f"{rid}.png"
        pix.save(os.path.join(OUTDIR, fname))
        return fname, f"矢量簇(p{pno + 1})"
    return None, "矢量块不合尺寸"


def main():
    out = {}
    pages_info = {}
    stats = defaultdict(int)
    fallback_pages = []  # 首轮失败重试
    for rid, rel in PDF_MAP.items():
        p = os.path.join(REPO, rel)
        if not os.path.exists(p):
            stats["无PDF"] += 1
            continue
        try:
            doc = pymupdf.open(p)
            pno, sc = pick_fig_page(doc)
            pages_info[rid] = {"pages": len(doc), "fig_page": pno + 1}
            fname, how = extract_image_from_page(doc, pno, rid, 0)
            if fname:
                out[rid] = {"file": fname, "how": how, "page": pno + 1}
                stats["位图" if how == "位图" else "矢量"] += 1
            else:
                fallback_pages.append((rid, doc, pno))
        except Exception as e:
            stats["异常"] += 1
            print("ERR", rid, str(e)[:60])
    # 重试:遍历其它页找矢量块
    for rid, doc, orig_pno in fallback_pages:
        got = False
        for pno in range(1, len(doc)):
            if pno == orig_pno:
                continue
            fname, how = extract_image_from_page(doc, pno, rid, 0)
            if fname:
                out[rid] = {"file": fname, "how": how + "重试", "page": pno + 1}
                stats["矢量重试"] += 1
                got = True
                break
        if not got:
            stats["最终失败"] += 1
            print("FAIL", rid)
        doc.close()
    json.dump(out, open(OUTJSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(pages_info, open(PAGES_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("提取图表:", len(out), "/", len(PDF_MAP))
    print("统计:", dict(stats))


if __name__ == "__main__":
    main()
