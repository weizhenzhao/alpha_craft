#!/usr/bin/env python3
"""生成迅投 QMT 风格的回测报告（深色终端 + 资金/回撤/仓位 + 买卖点 + 成交/持仓）。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NAV = ROOT / "data" / "sim_bt_demo" / "bt_demo_csi300_nav.csv"
DEFAULT_TRADES = ROOT / "data" / "sim_bt_demo" / "bt_demo_csi300_trades.csv"
DEFAULT_INDEX = ROOT / "data" / "csi300_jq" / "csi300_jq_index_daily.csv"
DEFAULT_STOCK = ROOT / "data" / "csi300_jq" / "csi300_jq_stock_daily.csv"
DEFAULT_OUT = ROOT / "data" / "sim_bt_demo" / "bt_demo_csi300_report.html"
ECHARTS_REL = "/docs/assets/echarts.min.js"


def _num(x, nd=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), nd)


def _consec(signs):
    best_w = best_l = cur_w = cur_l = 0
    for s in signs:
        if s > 0:
            cur_w += 1
            cur_l = 0
            best_w = max(best_w, cur_w)
        elif s < 0:
            cur_l += 1
            cur_w = 0
            best_l = max(best_l, cur_l)
        else:
            cur_w = cur_l = 0
    return best_w, best_l


def _load_names(stock_csv: Path) -> dict[str, str]:
    if not stock_csv.exists():
        return {}
    df = pd.read_csv(stock_csv, encoding="utf-8-sig", usecols=["代码", "简称"])
    df = df.drop_duplicates("代码", keep="first")
    return dict(zip(df["代码"].astype(str), df["简称"].astype(str)))


def build_payload(nav_csv, trades_csv, index_csv, stock_csv, capital: float,
                  title: str) -> dict:
    nav = pd.read_csv(nav_csv, encoding="utf-8-sig")
    nav.columns = [c.strip() for c in nav.columns]
    nav["dt"] = pd.to_datetime(nav["dt"])
    nav = nav.sort_values("dt").drop_duplicates("dt").reset_index(drop=True)
    if "equity" not in nav.columns:
        nav["equity"] = nav["nav"] * capital
    if "nav" not in nav.columns:
        nav["nav"] = nav["equity"] / capital
    has_cash = "cash" in nav.columns

    idx = pd.read_csv(index_csv, encoding="utf-8-sig", usecols=["trade_date", "close"])
    idx["trade_date"] = pd.to_datetime(idx["trade_date"])
    idx = idx.set_index("trade_date")["close"]
    nav = nav.set_index("dt")
    # 去掉回测预热空窗（净值尚未变动的交易日），报表从真正开始交易前一天起
    moved = nav["nav"].ne(nav["nav"].iloc[0])
    if moved.any():
        first = moved.idxmax()
        loc = nav.index.get_loc(first)
        nav = nav.iloc[max(0, loc - 1):]
    bench_px = idx.reindex(nav.index).ffill()
    first_px = bench_px.dropna().iloc[0]
    bench_nav = bench_px / first_px

    rets = nav["equity"].pct_change()
    b_rets = bench_px.pct_change()
    n = int(rets.dropna().shape[0])
    total = float(nav["nav"].iloc[-1] - 1)
    bench_total = float(bench_nav.dropna().iloc[-1] - 1)
    years = max(n / 252.0, 1e-9)
    ann = (1 + total) ** (1 / years) - 1 if total > -1 else float("nan")
    b_ann = (1 + bench_total) ** (1 / years) - 1 if bench_total > -1 else float("nan")
    vol = float(rets.std() * math.sqrt(252)) if n > 2 else float("nan")
    sharpe = float(rets.mean() / rets.std() * math.sqrt(252)) if rets.std() > 0 else float("nan")
    downside = rets[rets < 0]
    dstd = float(downside.std()) if len(downside) > 1 else float("nan")
    sortino = float(rets.mean() / dstd * math.sqrt(252)) if dstd and dstd > 0 else float("nan")

    peak = nav["equity"].cummax()
    dd = nav["equity"] / peak - 1
    max_dd = float(dd.min())
    trough = dd.idxmin()
    peak_dt = nav.loc[:trough, "equity"].idxmax() if pd.notna(trough) else None
    calmar = float(ann / abs(max_dd)) if max_dd < 0 else float("nan")

    trades = pd.read_csv(trades_csv, encoding="utf-8-sig")
    names = _load_names(Path(stock_csv))
    trades["股票名称"] = trades["股票代码"].astype(str).map(names).fillna("")
    trades["买入日期"] = pd.to_datetime(trades["买入日期"])
    trades["卖出日期"] = pd.to_datetime(trades["卖出日期"])
    trades = trades.sort_values(["买入日期", "交易编号"]).reset_index(drop=True)
    pnl = trades["净盈亏"]
    wins = trades[pnl > 0]
    losses = trades[pnl < 0]
    n_tr = len(trades)
    win_rate = float(len(wins) / n_tr) if n_tr else 0.0
    avg_win = float(wins["净盈亏"].mean()) if len(wins) else 0.0
    avg_loss = float(losses["净盈亏"].mean()) if len(losses) else 0.0
    profit_factor = float(wins["净盈亏"].sum() / abs(losses["净盈亏"].sum())) if len(losses) and losses["净盈亏"].sum() != 0 else float("nan")
    payoff = float(avg_win / abs(avg_loss)) if avg_loss != 0 else float("nan")
    best_w, best_l = _consec(np.sign(pnl.to_numpy()))
    reason_dist = trades["备注"].value_counts().to_dict()

    # 每日持仓只数 / 占用（按买入成本）
    dates = nav.index
    pos_n = pd.Series(0, index=dates, dtype=int)
    pos_cost = pd.Series(0.0, index=dates)
    for _, r in trades.iterrows():
        mask = (dates >= r["买入日期"]) & (dates < r["卖出日期"])
        pos_n.loc[mask] += 1
        pos_cost.loc[mask] += float(r["买入金额"])
    exposure = (pos_cost / capital).clip(upper=2.0)

    # 买卖点（按日聚合）
    buy_g = trades.groupby(trades["买入日期"].dt.strftime("%Y-%m-%d"))
    sell_g = trades.groupby(trades["卖出日期"].dt.strftime("%Y-%m-%d"))
    nav_by_day = {d.strftime("%Y-%m-%d"): float(v) for d, v in nav["nav"].items()}

    def _marks(grouped, kind):
        out = []
        for day, g in grouped:
            if day not in nav_by_day:
                continue
            items = [f"{row['股票名称'] or row['股票代码']} {row['净收益率(%)']:+.2f}%"
                     if kind == "sell" else f"{row['股票名称'] or row['股票代码']}"
                     for _, row in g.iterrows()]
            out.append({"dt": day, "nav": nav_by_day[day], "n": int(len(g)), "items": items[:8]})
        return out

    # 月度收益热力图
    monthly = (nav["nav"].resample("ME").last().pct_change())
    monthly.iloc[0] = nav["nav"].resample("ME").last().iloc[0] / nav["nav"].iloc[0] - 1
    years_set = sorted({d.year for d in monthly.index})
    months = list(range(1, 13))
    heat = []
    yoy = []
    for y in years_set:
        row = []
        for m in months:
            hit = monthly[(monthly.index.year == y) & (monthly.index.month == m)]
            row.append(_num(float(hit.iloc[0]) * 100, 2) if len(hit) else None)
        heat.append(row)
        y_nav = nav.loc[nav.index.year == y, "nav"]
        b_nav = bench_nav.loc[bench_nav.index.year == y].dropna()
        if len(y_nav) >= 2:
            ys = float(y_nav.iloc[-1] / y_nav.iloc[0] - 1)
            bs = float(b_nav.iloc[-1] / b_nav.iloc[0] - 1) if len(b_nav) >= 2 else None
            yoy.append({"year": y, "strat": _num(ys * 100, 2),
                        "bench": _num(bs * 100, 2) if bs is not None else None,
                        "excess": _num((ys - bs) * 100, 2) if bs is not None else None})

    trade_rows = []
    for _, r in trades.iterrows():
        trade_rows.append({
            "id": int(r["交易编号"]),
            "code": str(r["股票代码"]),
            "name": str(r["股票名称"]),
            "sig": r["信号日期"] if not isinstance(r["信号日期"], pd.Timestamp) else r["信号日期"].strftime("%Y-%m-%d"),
            "buy": r["买入日期"].strftime("%Y-%m-%d"),
            "bp": _num(r["买入价格"], 4),
            "size": int(r["股数"]),
            "sell": r["卖出日期"].strftime("%Y-%m-%d"),
            "sp": _num(r["卖出价格"], 4),
            "hold": int(r["持有交易日"]),
            "buy_fee": _num(float(r["买入费用"]) if "买入费用" in r.index and pd.notna(r["买入费用"]) else 0.0, 2),
            "sell_fee": _num(float(r["卖出费用"]) if "卖出费用" in r.index and pd.notna(r["卖出费用"]) else 0.0, 2),
            "pnl": _num(r["净盈亏"], 2),
            "ret": _num(r["净收益率(%)"], 2),
            "reason": str(r["备注"]),
        })

    start, end = nav.index[0], nav.index[-1]
    payload = {
        "title": title,
        "start": start.strftime("%Y-%m-%d"),
        "end": end.strftime("%Y-%m-%d"),
        "capital": capital,
        "final_equity": _num(float(nav["equity"].iloc[-1]), 2),
        "days": n,
        "metrics": {
            "total": _num(total * 100, 2),
            "ann": _num(ann * 100, 2),
            "bench_total": _num(bench_total * 100, 2),
            "bench_ann": _num(b_ann * 100, 2),
            "excess": _num((total - bench_total) * 100, 2),
            "max_dd": _num(max_dd * 100, 2),
            "dd_peak": peak_dt.strftime("%Y-%m-%d") if peak_dt is not None else "",
            "dd_trough": trough.strftime("%Y-%m-%d") if trough is not None else "",
            "sharpe": _num(sharpe, 3),
            "sortino": _num(sortino, 3),
            "calmar": _num(calmar, 3),
            "vol": _num(vol * 100, 2),
            "win_rate": _num(win_rate * 100, 1),
            "n_trades": n_tr,
            "avg_hold": _num(float(trades["持有交易日"].mean()), 2),
            "avg_win": _num(avg_win, 0),
            "avg_loss": _num(avg_loss, 0),
            "payoff": _num(payoff, 2),
            "pf": _num(profit_factor, 2),
            "max_win_streak": best_w,
            "max_loss_streak": best_l,
            "win_n": int(len(wins)),
            "loss_n": int(len(losses)),
        },
        "reasons": reason_dist,
        "dates": [d.strftime("%Y-%m-%d") for d in nav.index],
        "nav": [_num(v, 6) for v in nav["nav"]],
        "bench": [_num(v, 6) if pd.notna(v) else None for v in bench_nav],
        "dd": [_num(v * 100, 4) for v in dd],
        "pos_n": [int(v) for v in pos_n],
        "exposure": [_num(v * 100, 2) for v in exposure],
        "cash_pct": [_num(float(c) / float(e) * 100, 2) for c, e in zip(nav["cash"], nav["equity"])] if has_cash else None,
        "buys": _marks(buy_g, "buy"),
        "sells": _marks(sell_g, "sell"),
        "heat_years": years_set,
        "heat": heat,
        "yoy": yoy,
        "trades": trade_rows,
    }
    return payload


def render_html(payload: dict) -> str:
    data = json.dumps(payload, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>{payload["title"]} · 策略回测报告</title>
<script src="{ECHARTS_REL}"></script>
<script>if(typeof echarts==="undefined"){{document.write('<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"><\\/script>')}}</script>
<style>
:root {{
  --bg:#0b1220; --panel:#141c2b; --panel2:#1b2536; --line:#243044;
  --text:#d8e0ee; --muted:#8b9bb4; --gold:#e8b84a; --cyan:#3ec3ff;
  --red:#ef4444; --green:#22c55e; --yellow:#f59e0b;
}}
* {{ box-sizing:border-box; }}
html,body {{ margin:0; background:var(--bg); color:var(--text);
  font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",sans-serif; font-size:13px; }}
.top {{ background:linear-gradient(180deg,#1a2436,#0f1726); border-bottom:2px solid var(--gold);
  padding:14px 22px 12px; display:flex; justify-content:space-between; align-items:flex-end; gap:16px; }}
.top h1 {{ margin:0; font-size:18px; font-weight:600; color:#f3e6c0; letter-spacing:.5px; }}
.top .sub {{ color:var(--muted); margin-top:4px; }}
.top .tag {{ color:var(--gold); font-size:12px; border:1px solid #6b5420; padding:2px 8px; border-radius:2px; }}
.wrap {{ padding:14px 18px 28px; }}
.kpis {{ display:grid; grid-template-columns:repeat(6,1fr); gap:8px; margin-bottom:12px; }}
.kpi {{ background:var(--panel); border:1px solid var(--line); padding:10px 12px; }}
.kpi .lab {{ color:var(--muted); font-size:11px; }}
.kpi .val {{ font-size:20px; font-weight:600; margin-top:4px; font-variant-numeric:tabular-nums; }}
.kpi .hint {{ color:var(--muted); font-size:11px; margin-top:2px; }}
.up {{ color:var(--red); }} .dn {{ color:var(--green); }} .neu {{ color:var(--cyan); }}
.grid2 {{ display:grid; grid-template-columns:1fr; gap:10px; }}
.card {{ background:var(--panel); border:1px solid var(--line); }}
.card h3 {{ margin:0; padding:8px 12px; font-size:13px; font-weight:600; color:#f0d78c;
  border-bottom:1px solid var(--line); background:var(--panel2); }}
.chart {{ height:340px; }}
.chart.sm {{ height:220px; }}
.tabs {{ display:flex; gap:0; border-bottom:1px solid var(--line); background:var(--panel2); }}
.tab {{ padding:8px 16px; cursor:pointer; color:var(--muted); border-right:1px solid var(--line); }}
.tab.on {{ color:var(--gold); background:var(--panel); }}
.pane {{ display:none; padding:10px; }}
.pane.on {{ display:block; }}
table {{ width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }}
th,td {{ padding:6px 8px; border-bottom:1px solid var(--line); text-align:right; white-space:nowrap; }}
th {{ color:#c9b27a; font-weight:600; background:#121a28; position:sticky; top:0; }}
td:nth-child(1),td:nth-child(2),td:nth-child(3),th:nth-child(1),th:nth-child(2),th:nth-child(3),
#trades td:last-child,#trades th:last-child {{ text-align:left; }}
tr:hover {{ background:#1e2a3d; }}
.tblwrap {{ max-height:480px; overflow:auto; }}
.tools {{ display:flex; gap:8px; align-items:center; margin-bottom:8px; color:var(--muted); }}
.tools input,.tools select {{ background:#0e1624; color:var(--text); border:1px solid var(--line); padding:4px 8px; }}
.heat td,.heat th {{ text-align:center; }}
.legend {{ color:var(--muted); font-size:12px; padding:6px 12px 10px; }}
@media (max-width:1100px) {{ .kpis {{ grid-template-columns:repeat(3,1fr); }} }}
</style>
</head>
<body>
<div class="top">
  <div>
    <div class="tag">策略回测报告</div>
    <h1 id="title"></h1>
    <div class="sub" id="meta"></div>
  </div>
  <div class="sub" id="capital"></div>
</div>
<div class="wrap">
  <div class="kpis" id="kpis"></div>
  <div class="grid2">
    <div class="card"><h3>资金曲线（相对净值） · 红△买入 / 绿▽卖出</h3><div id="eq" class="chart"></div>
      <div class="legend">蓝线=策略 · 黄线=沪深300 · 标记为当日开平仓聚合点，悬停可看标的</div></div>
    <div class="card"><h3>回撤曲线</h3><div id="dd" class="chart sm"></div></div>
    <div class="card"><h3>持仓过程 · 当日持仓只数 / 仓位占用（按买入成本）</h3><div id="pos" class="chart sm"></div></div>
  </div>
  <div class="card" style="margin-top:10px">
    <div class="tabs">
      <div class="tab on" data-p="trades">成交明细</div>
      <div class="tab" data-p="hold">持仓区间</div>
      <div class="tab" data-p="month">月度收益</div>
      <div class="tab" data-p="year">年度对比</div>
      <div class="tab" data-p="reason">退出分布</div>
    </div>
    <div id="trades" class="pane on">
      <div class="tools">
        <input id="q" placeholder="代码 / 名称 筛选">
        <select id="side"><option value="">全部</option><option value="win">盈利</option><option value="loss">亏损</option></select>
        <select id="why"><option value="">全部退出</option></select>
        <span id="tcnt"></span>
      </div>
      <div class="tblwrap"><table>
        <thead><tr>
          <th>编号</th><th>代码</th><th>名称</th><th>买入日</th><th>买入价</th><th>股数</th>
          <th>卖出日</th><th>卖出价</th><th>持有</th><th>手续费</th><th>净盈亏</th><th>收益率</th><th>备注</th>
        </tr></thead>
        <tbody id="tbody"></tbody>
      </table></div>
    </div>
    <div id="hold" class="pane"><div id="gantt" class="chart" style="height:520px"></div>
      <div class="legend">每根横条=一笔持仓，红色盈利 / 绿色亏损，可缩放拖动时间轴</div></div>
    <div id="month" class="pane"><div class="tblwrap"><table class="heat" id="heat"></table></div></div>
    <div id="year" class="pane"><div class="tblwrap"><table id="yoy"></table></div></div>
    <div id="reason" class="pane"><div id="pie" class="chart"></div></div>
  </div>
</div>
<script>
const D = {data};
const $ = s => document.querySelector(s);
const updn = v => v==null ? "—" : ((v>0?"+":"")+v.toFixed(typeof v==="number" && Math.abs(v)<10?2:2));
const cls = v => v==null?"neu":(v>0?"up":(v<0?"dn":"neu"));

$("#title").textContent = D.title;
$("#meta").textContent = `回测区间 ${{D.start}} ~ ${{D.end}}  ·  ${{D.days}} 个交易日`;
$("#capital").innerHTML = `初始资金 <b>${{D.capital.toLocaleString()}}</b> 元<br>期末权益 <b>${{D.final_equity.toLocaleString()}}</b> 元`;

const M = D.metrics;
const cards = [
  ["累计收益", M.total, "%", `基准 ${{updn(M.bench_total)}}%`],
  ["年化收益", M.ann, "%", `基准 ${{updn(M.bench_ann)}}%`],
  ["超额收益", M.excess, "%", "相对沪深300"],
  ["最大回撤", M.max_dd, "%", `${{M.dd_peak}} → ${{M.dd_trough}}`],
  ["夏普比率", M.sharpe, "", `索提诺 ${{M.sortino??"—"}}`],
  ["卡玛比率", M.calmar, "", `波动 ${{M.vol??"—"}}%`],
  ["胜率", M.win_rate, "%", `${{M.win_n}}胜 / ${{M.loss_n}}负`],
  ["盈亏比", M.payoff, "", `利润因子 ${{M.pf??"—"}}`],
  ["交易次数", M.n_trades, "笔", `均持仓 ${{M.avg_hold}} 日`],
  ["平均盈利", M.avg_win, "元", `平均亏损 ${{M.avg_loss}} 元`],
  ["最大连胜", M.max_win_streak, "笔", `最大连亏 ${{M.max_loss_streak}} 笔`],
  ["退出结构", null, "", Object.entries(D.reasons).map(([k,v])=>k+v).join(" / ")],
];
$("#kpis").innerHTML = cards.map(([lab,v,unit,hint]) => {{
  const shown = (lab==="退出结构") ? Object.keys(D.reasons).length+" 类" : (v==null?"—":(typeof v==="number"? (unit==="%"||unit==="元"||unit==="笔"? (lab==="平均盈利"||lab==="平均亏损"? Math.round(v).toLocaleString(): v) : v):v));
  const c = (lab==="最大回撤") ? "dn" : (typeof v==="number"? cls(v):"neu");
  return `<div class="kpi"><div class="lab">${{lab}}</div><div class="val ${{c}}">${{shown}}${{v==null||lab==="退出结构"?"":unit}}</div><div class="hint">${{hint}}</div></div>`;
}}).join("");

function lineOpt(yName, series, extra={{}}) {{
  return Object.assign({{
    backgroundColor:"transparent",
    tooltip:{{trigger:"axis", backgroundColor:"#1b2536", borderColor:"#334", textStyle:{{color:"#d8e0ee"}}}},
    legend:{{textStyle:{{color:"#8b9bb4"}}, top:4}},
    grid:{{left:50,right:20,top:36,bottom:28}},
    xAxis:{{type:"category", data:D.dates, axisLine:{{lineStyle:{{color:"#334"}}}}, axisLabel:{{color:"#8b9bb4", fontSize:10}}}},
    yAxis:{{type:"value", name:yName, splitLine:{{lineStyle:{{color:"#1e2a3d"}}}}, axisLabel:{{color:"#8b9bb4"}}}},
    dataZoom:[{{type:"inside"}},{{type:"slider", height:16, bottom:4, borderColor:"#243044", textStyle:{{color:"#8b9bb4"}}}}],
    series
  }}, extra);
}}
const eq = echarts.init(document.getElementById("eq"));
eq.setOption(lineOpt("净值", [
  {{name:"策略", type:"line", data:D.nav, symbol:"none", lineStyle:{{width:1.6,color:"#3ec3ff"}}, itemStyle:{{color:"#3ec3ff"}}}},
  {{name:"沪深300", type:"line", data:D.bench, symbol:"none", lineStyle:{{width:1.2,color:"#e8b84a"}}, itemStyle:{{color:"#e8b84a"}}}},
  {{name:"买入", type:"scatter", data:D.buys.map(b=>[b.dt,b.nav]), symbol:"triangle", symbolSize:10,
    itemStyle:{{color:"#ef4444"}},
    tooltip:{{formatter:p=>{{const b=D.buys.find(x=>x.dt===p.data[0]); return `${{b.dt}} 买入 ${{b.n}} 笔<br>${{b.items.join("<br>")}}`;}}}}}},
  {{name:"卖出", type:"scatter", data:D.sells.map(b=>[b.dt,b.nav]), symbol:"diamond", symbolSize:9,
    itemStyle:{{color:"#22c55e"}},
    tooltip:{{formatter:p=>{{const b=D.sells.find(x=>x.dt===p.data[0]); return `${{b.dt}} 卖出 ${{b.n}} 笔<br>${{b.items.join("<br>")}}`;}}}}}}
], {{yAxis:{{scale:true, splitLine:{{lineStyle:{{color:"#1e2a3d"}}}}, axisLabel:{{color:"#8b9bb4"}}}}}}));

echarts.init(document.getElementById("dd")).setOption(lineOpt("回撤%", [
  {{name:"回撤", type:"line", data:D.dd, symbol:"none", areaStyle:{{color:"rgba(239,68,68,.18)"}},
    lineStyle:{{color:"#ef4444",width:1}}, itemStyle:{{color:"#ef4444"}}}}
]));
echarts.init(document.getElementById("pos")).setOption({{
  backgroundColor:"transparent",
  tooltip:{{trigger:"axis", backgroundColor:"#1b2536", borderColor:"#334", textStyle:{{color:"#d8e0ee"}}}},
  legend:{{textStyle:{{color:"#8b9bb4"}}, top:4}},
  grid:{{left:50,right:50,top:36,bottom:28}},
  xAxis:{{type:"category", data:D.dates, axisLabel:{{color:"#8b9bb4",fontSize:10}}, axisLine:{{lineStyle:{{color:"#334"}}}}}},
  yAxis:[
    {{type:"value", name:"只数", splitLine:{{lineStyle:{{color:"#1e2a3d"}}}}, axisLabel:{{color:"#8b9bb4"}}}},
    {{type:"value", name:"占用%", splitLine:{{show:false}}, axisLabel:{{color:"#8b9bb4"}}}}
  ],
  dataZoom:[{{type:"inside"}},{{type:"slider", height:16, bottom:4, borderColor:"#243044"}}],
  series:[
    {{name:"持仓只数", type:"bar", data:D.pos_n, itemStyle:{{color:"#2a4a6a"}}, barMaxWidth:4}},
    {{name:"仓位占用%", type:"line", yAxisIndex:1, data:D.exposure, symbol:"none", lineStyle:{{color:"#e8b84a",width:1.3}}}}
  ]
}});

const why = $("#why");
[...new Set(D.trades.map(t=>t.reason))].forEach(r=>{{
  const o=document.createElement("option"); o.value=r; o.textContent=r; why.appendChild(o);
}});
function renderTable() {{
  const q=$("#q").value.trim();
  const side=$("#side").value;
  const w=$("#why").value;
  const rows=D.trades.filter(t=>{{
    if(q && !(t.code.includes(q)||t.name.includes(q))) return false;
    if(side==="win" && !(t.pnl>0)) return false;
    if(side==="loss" && !(t.pnl<0)) return false;
    if(w && t.reason!==w) return false;
    return true;
  }});
  $("#tcnt").textContent = `显示 ${{rows.length}} / ${{D.trades.length}} 笔`;
  $("#tbody").innerHTML = rows.map(t=>`<tr>
    <td>${{t.id}}</td><td>${{t.code}}</td><td>${{t.name}}</td>
    <td>${{t.buy}}</td><td>${{t.bp}}</td><td>${{t.size}}</td>
    <td>${{t.sell}}</td><td>${{t.sp}}</td><td>${{t.hold}}</td>
    <td title="买入 ${{t.buy_fee}} / 卖出 ${{t.sell_fee}}">${{((t.buy_fee||0)+(t.sell_fee||0)).toFixed(2)}}</td>
    <td class="${{cls(t.pnl)}}">${{t.pnl}}</td>
    <td class="${{cls(t.ret)}}">${{t.ret>0?"+":""}}${{t.ret}}%</td>
    <td>${{t.reason}}</td></tr>`).join("");
}}
["q","side","why"].forEach(id=>$("#"+id).addEventListener("input", renderTable));
renderTable();

const cats = D.trades.map(t=>`${{t.name||t.code}} #${{t.id}}`);
const charts = {{eq}};
function ensureChart(key, elId, option) {{
  if (charts[key]) {{ charts[key].resize(); return charts[key]; }}
  const el = document.getElementById(elId);
  if (!el) return null;
  const boot = () => {{
    if (charts[key]) {{ charts[key].resize(); return; }}
    if (!el.clientWidth) {{ setTimeout(boot, 50); return; }}
    const c = echarts.init(el);
    c.setOption(option);
    charts[key] = c;
  }};
  boot();
}}
function ganttOpt() {{
  const ts = s => +new Date(s + "T00:00:00");
  const n = D.trades.length;
  const y0 = Math.max(0, 100*(1-40/Math.max(n,1)));
  const vis = D.trades.slice(Math.floor(n*y0/100));
  const xmin = ts(D.start), xmax = ts(D.end);
  const vmin = Math.min(...(vis.length?vis:D.trades).map(t=>ts(t.buy)));
  const vmax = Math.max(...(vis.length?vis:D.trades).map(t=>ts(t.sell)));
  const pad = 5*86400000;
  const span = Math.max(xmax-xmin, 1);
  const x0 = Math.max(0, 100*(vmin-pad-xmin)/span);
  const x1 = Math.min(100, 100*(vmax+pad-xmin)/span);
  return {{
    backgroundColor:"transparent",
    tooltip:{{formatter:p=>{{
      const t=D.trades[p.dataIndex];
      if(!t) return "";
      return `${{t.name}} ${{t.code}}<br>${{t.buy}} → ${{t.sell}} · ${{t.hold}}日<br>盈亏 ${{t.pnl}} (${{t.ret}}%) · ${{t.reason}}`;
    }}}},
    grid:{{left:100,right:24,top:20,bottom:40}},
    xAxis:{{type:"time", min:xmin, max:xmax,
      axisLabel:{{color:"#8b9bb4"}}, splitLine:{{lineStyle:{{color:"#1e2a3d"}}}}}},
    yAxis:{{type:"category", data:cats, axisLabel:{{color:"#8b9bb4", fontSize:10, width:88, overflow:"truncate"}}, inverse:true}},
    dataZoom:[
      {{type:"inside", yAxisIndex:0, filterMode:"none", start:y0, end:100}},
      {{type:"slider", yAxisIndex:0, width:12, right:4, start:y0, end:100}},
      {{type:"inside", xAxisIndex:0, start:x0, end:x1}},
      {{type:"slider", xAxisIndex:0, height:16, bottom:6, start:x0, end:x1}}
    ],
    series:[{{type:"custom",
      encode:{{x:[0,1], y:2}},
      renderItem:(params,api)=>{{
        const t=D.trades[params.dataIndex];
        if(!t) return;
        const y = cats[params.dataIndex];
        const start=api.coord([api.value(0), y]);
        const end=api.coord([api.value(1), y]);
        if(!start || !end || !isFinite(start[0]) || !isFinite(end[0])) return;
        const h=Math.max(api.size([0,1])[1]*0.55, 4);
        return {{type:"rect", shape:{{x:start[0], y:start[1]-h/2, width:Math.max(end[0]-start[0],8), height:h}},
          style:{{fill: t.pnl>=0 ? "rgba(239,68,68,.75)" : "rgba(34,197,94,.75)"}}}};
      }}, data:D.trades.map((t,i)=>[ts(t.buy), ts(t.sell), i])}}]
  }};
}}
function pieOpt() {{
  return {{
    backgroundColor:"transparent",
    tooltip:{{trigger:"item"}},
    legend:{{textStyle:{{color:"#8b9bb4"}}, bottom:8}},
    series:[{{type:"pie", radius:["40%","64%"], label:{{color:"#d8e0ee"}},
      data:Object.entries(D.reasons).map(([k,v])=>({{name:k,value:v}})),
      itemStyle:{{borderColor:"#141c2b",borderWidth:2}},
      color:["#e8b84a","#ef4444","#3ec3ff","#22c55e","#a78bfa"]}}]
  }};
}}

const hy=["","1月","2月","3月","4月","5月","6月","7月","8月","9月","10月","11月","12月","全年"];
let hhtml=`<tr>${{hy.map(x=>`<th>${{x}}</th>`).join("")}}</tr>`;
D.heat_years.forEach((y,i)=>{{
  const cells=D.heat[i].map(v=>{{
    if(v==null) return "<td></td>";
    const bg=v>0?`rgba(239,68,68,${{Math.min(.15+Math.abs(v)/40,.7)}})`:`rgba(34,197,94,${{Math.min(.15+Math.abs(v)/40,.7)}}`;
    return `<td style="background:${{bg}}" class="${{cls(v)}}">${{v.toFixed(1)}}</td>`;
  }});
  const yoy=D.yoy.find(x=>x.year===y);
  hhtml += `<tr><th>${{y}}</th>${{cells.join("")}}<td class="${{cls(yoy&&yoy.strat)}}">${{yoy?yoy.strat:""}}</td></tr>`;
}});
$("#heat").innerHTML=hhtml;

$("#yoy").innerHTML = `<tr><th>年份</th><th>策略</th><th>沪深300</th><th>超额</th></tr>` +
  D.yoy.map(r=>`<tr><td>${{r.year}}</td><td class="${{cls(r.strat)}}">${{r.strat}}%</td>
    <td class="${{cls(r.bench)}}">${{r.bench??"—"}}%</td><td class="${{cls(r.excess)}}">${{r.excess??"—"}}%</td></tr>`).join("");

document.querySelectorAll(".tab").forEach(tab=>tab.onclick=()=>{{
  document.querySelectorAll(".tab").forEach(t=>t.classList.remove("on"));
  document.querySelectorAll(".pane").forEach(p=>p.classList.remove("on"));
  tab.classList.add("on");
  document.getElementById(tab.dataset.p).classList.add("on");
  const draw = () => {{
    if(tab.dataset.p==="hold") ensureChart("gantt","gantt",ganttOpt());
    if(tab.dataset.p==="reason") ensureChart("pie","pie",pieOpt());
  }};
  draw();
  setTimeout(draw, 80);
}});
window.addEventListener("resize", ()=>{{ Object.values(charts).forEach(c=>c && c.resize()); }});
</script>
</body>
</html>
"""


def write_report(nav_csv=DEFAULT_NAV, trades_csv=DEFAULT_TRADES,
                 index_csv=DEFAULT_INDEX, stock_csv=DEFAULT_STOCK,
                 out_html=DEFAULT_OUT, title="沪深300 top5 止盈5% 持有2日 VOTE2",
                 capital=1_000_000.0) -> Path:
    payload = build_payload(nav_csv, trades_csv, index_csv, stock_csv, capital, title)
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(payload), encoding="utf-8")
    return out


if __name__ == "__main__":
    p = write_report()
    print(f"QMT风格报表 → {p}")
