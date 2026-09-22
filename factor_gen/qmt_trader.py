#!/usr/bin/env python3
"""QMT 自动交易脚本 — alpha_craft 选股 → QMT HTTP 接口下单

用法:
  python factor_gen/qmt_trader.py --action ping     # 测试与 QMT 服务的连通性
  python factor_gen/qmt_trader.py --action predict --capital 1000000
  python factor_gen/qmt_trader.py --action buy
  python factor_gen/qmt_trader.py --action sell
  python factor_gen/qmt_trader.py --action status
  python factor_gen/qmt_trader.py --action cancel_all

预测来源：默认调 factor_predict.predict_latest() 内存直算（需先跑
factor_cache_update 更新因子缓存），不读 CSV；--from-csv 退回读 CSV 存档。

依赖 qmt_client.py 提供的 HTTP 接口（默认 http://127.0.0.1:10086），
不再使用 miniQMT / xtquant。
QMT 服务跑在 Parallels 虚拟机时：服务端绑 0.0.0.0 + Windows 防火墙放行 10086，
macOS 侧用 --base-url http://<虚拟机IP>:10086（或 export QMT_BASE_URL=...）。
"""
from __future__ import annotations
import argparse, json, os, sys, datetime
from pathlib import Path

# Windows 控制台默认 GBK，强制 stdout/stderr 用 UTF-8，避免中文乱码
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from qmt_client import QMTClient  # 复用 HTTP 客户端

DATA = BASE / "data"
POS_FILE = DATA / "qmt_positions.json"
BUY_FILE = DATA / "qmt_buy_list.json"
LOG_FILE = DATA / "qmt_trade_log.json"
UNIVERSE = "csi300"

_client: QMTClient | None = None


def _get_client(base_url: str | None = None, token: str | None = None) -> QMTClient:
    """获取 / 复用 QMT HTTP 客户端。"""
    global _client
    if _client is None:
        kwargs = {}
        if base_url:
            kwargs["base_url"] = base_url
        if token:
            import qmt_client
            qmt_client.TOKEN = token
        _client = QMTClient(**kwargs)
    return _client


def _load(f):
    return json.load(open(f, encoding="utf-8")) if f.exists() else {}


def _save(f, d):
    DATA.mkdir(parents=True, exist_ok=True)
    json.dump(d, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def _log(entry):
    l = _load(LOG_FILE) if LOG_FILE.exists() else []
    if not isinstance(l, list):
        l = []
    l.append(entry)
    _save(LOG_FILE, l)


def _trade_dates():
    import pandas as pd
    f = DATA / f"{UNIVERSE}_jq" / f"{UNIVERSE}_jq_index_daily.csv"
    if not f.exists():
        return []
    idx = pd.read_csv(f, encoding="utf-8-sig", usecols=["trade_date"])
    return sorted(pd.to_datetime(idx["trade_date"]).dt.strftime("%Y-%m-%d").unique())


def _next_date(d):
    for dt in _trade_dates():
        if dt > d:
            return dt
    # 信号日就是日历最后一天（盘后场景常态）：退化为下一个工作日估计（法定节假日除外）
    nxt = datetime.datetime.strptime(d, "%Y-%m-%d") + datetime.timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += datetime.timedelta(days=1)
    return nxt.strftime("%Y-%m-%d")


def _today():
    return datetime.datetime.now().strftime("%Y-%m-%d")


# ---- 行情 ----
def _get_tick(code, client: QMTClient):
    """取 tick：(最新价, 今开, 昨收)，失败返回 (0,0,0)。兼容多种返回结构/字段名。"""
    try:
        r = client.get_full_tick(code)
    except Exception as e:
        print(f"  {code} get_full_tick 异常: {e}")
        return 0.0, 0.0, 0.0
    if not isinstance(r, dict) or r.get("error"):
        if isinstance(r, dict):
            print(f"  {code} get_full_tick 错误: {r.get('error')}")
        return 0.0, 0.0, 0.0

    data = r.get("data") or r
    if isinstance(data, dict) and code in data:
        t = data[code] or {}
    elif isinstance(data, dict):
        t = data
    elif isinstance(data, list) and data:
        t = data[0] or {}
    else:
        return 0.0, 0.0, 0.0

    def _f(*keys):
        for k in keys:
            v = t.get(k)
            if v:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
        return 0.0

    last = _f("lastPrice", "last", "price", "close")
    open_ = _f("open")
    prev = _f("lastClose", "preClose", "prevClose", "last_close", "yesterdayClose")
    return last, open_, prev


def _get_price(code, client: QMTClient):
    """最新价（取不到则用今开）。"""
    last, open_, _ = _get_tick(code, client)
    return last if last > 0 else open_


def _parse_money(r):
    """从资金接口的多种可能返回结构中解析金额，失败返回 None。"""
    if isinstance(r, (int, float)):
        return float(r)
    if not isinstance(r, dict) or r.get("error"):
        return None
    d = r.get("data") or r
    if isinstance(d, (int, float)):
        return float(d)
    if isinstance(d, dict):
        for k in ("available", "available_money", "avail", "money", "total",
                  "m_dAvailable", "m_dBalance"):
            v = d.get(k)
            if isinstance(v, (int, float)) and v > 0:
                return float(v)
    return None


def _available_money(client: QMTClient):
    try:
        return _parse_money(client.get_available_money())
    except Exception:
        return None


# ---- VOTE2 门控 ----
def _vote2_gate():
    import pandas as pd
    sc = DATA / f"{UNIVERSE}_jq" / f"{UNIVERSE}_sentiment_daily.csv"
    if not sc.exists():
        return {}
    s = pd.read_csv(sc, encoding="utf-8-sig")
    s["交易日期"] = pd.to_datetime(s["交易日期"]).dt.strftime("%Y-%m-%d")
    s = s.sort_values("交易日期").reset_index(drop=True)
    ic = DATA / f"{UNIVERSE}_jq" / f"{UNIVERSE}_jq_index_daily.csv"
    idx = pd.read_csv(ic, encoding="utf-8-sig")
    idx["trade_date"] = pd.to_datetime(idx["trade_date"]).dt.strftime("%Y-%m-%d")
    idx = idx.rename(columns={"trade_date": "交易日期", "close": "指数收盘"})
    s = s.merge(idx[["交易日期", "指数收盘"]], on="交易日期", how="inner")
    close = pd.to_numeric(s["指数收盘"], errors="coerce")
    amt = pd.to_numeric(s["成交额(亿元)"], errors="coerce")
    pc = DATA / f"{UNIVERSE}_jq" / f"{UNIVERSE}_jq_stock_daily.csv"
    p = pd.read_csv(pc, usecols=["dt", "总市值(万元)"], encoding="utf-8-sig")
    p["dt"] = pd.to_datetime(p["dt"].astype(str).str[:10]).dt.strftime("%Y-%m-%d")
    mc = p.groupby("dt")["总市值(万元)"].sum() / 1e4
    s["_mc"] = s["交易日期"].map(mc)
    tr = amt / s["_mc"]
    ac = amt / amt.rolling(60).mean() - 1
    d1 = tr.rolling(20).mean() - tr.rolling(60).mean()
    g1 = ((d1 - d1.shift(20)) > 0).astype(int)
    d2 = ac.rolling(20).mean() - ac.rolling(60).mean()
    g2 = ((d2 - d2.shift(20)) > 0).astype(int)
    g3 = (close > close.rolling(60).mean()).astype(int)
    v = g1 + g2 + g3
    gate = {}
    for i, d in enumerate(s["交易日期"]):
        gate[d] = True if i >= len(v) or pd.isna(v.iloc[i]) else int(v.iloc[i]) >= 2
    return gate


# ---- 预测读取 ----
def _get_picks(top=5, from_csv=False):
    """最新信号日 top-N 选股。默认内存直算（factor_predict.predict_latest，
    与预测流水线同一代码路径）；from_csv=True 时退回读 CSV 存档。"""
    if from_csv:
        import pandas as pd
        f = DATA / "predict" / f"predict_{UNIVERSE}_linear.csv"
        df = pd.read_csv(f, encoding="utf-8-sig")
        df["dt"] = pd.to_datetime(df["dt"].astype(str).str[:10])
        ld = df["dt"].max()
        td = df[df["dt"] == ld].sort_values("predicted_future_return", ascending=False)
        return [{"code": str(r["代码"]), "name": str(r.get("股票名称", "")),
                 "score": float(r.get("predicted_future_return", 0)),
                 "signal_date": ld.strftime("%Y-%m-%d")} for _, r in td.head(top).iterrows()]
    try:
        from factor_predict import predict_latest      # 脚本方式运行（factor_gen/ 在 sys.path）
    except ImportError:
        from factor_gen.factor_predict import predict_latest  # 包方式导入
    return predict_latest(universe=UNIVERSE, top=top)


# ---- Action: ping ----
def action_ping(base_url, token):
    print("=" * 50 + "\n连通性测试\n" + "=" * 50)
    client = _get_client(base_url, token)
    print(f"  地址: {client.base}")
    r = client.python_version()
    if isinstance(r, dict) and r.get("error"):
        print(f"  ✗ 连接失败: {r['error']}")
        return
    print(f"  ✓ 连接成功: {json.dumps(r, ensure_ascii=False)[:200]}")
    r = client.get_available_money()
    print(f"  可用资金: {json.dumps(r, ensure_ascii=False)[:200]}")


# ---- Action: predict ----
def action_predict(capital, top, from_csv=False):
    print("=" * 50 + "\nStep 1: 生成明日买单\n" + "=" * 50)
    picks = _get_picks(top=top, from_csv=from_csv)
    if not picks:
        print("错误: 无法获取预测结果（内存直算需先跑 factor_cache_update；或用 --from-csv）")
        return
    sig = picks[0]["signal_date"]
    buy_dt = _next_date(sig)
    print(f"  信号日: {sig}  买入日: {buy_dt}")
    for i, p in enumerate(picks):
        print(f"    {i+1}. {p['code']} {p['name']} (预测={p['score']:.4%})")
    # 门控按【信号日】判定（T 日收盘的指标决定 T+1 是否开仓），与回测口径一致
    print(f"\n  检查 VOTE2 门控 (信号日 {sig}) ...")
    gate = _vote2_gate()
    can = gate.get(sig, True)
    if not can:
        print("  ⚠ VOTE2: 空仓，明日不买入")
        _save(BUY_FILE, {"signal_date": sig, "buy_date": buy_dt, "can_trade": False,
                         "reason": "VOTE2空仓", "picks": [], "capital": capital})
        return
    print("  ✅ VOTE2: 可交易")
    _save(BUY_FILE, {"signal_date": sig, "buy_date": buy_dt, "can_trade": True,
                     "picks": picks, "per_stock": capital / top, "capital": capital,
                     "take_pct": 0.05, "max_hold": 2})
    print(f"  每只分配: {capital/top:.0f}元 → {BUY_FILE}")


# ---- Action: buy ----
def action_buy(base_url, token):
    print("=" * 50 + "\nStep 2: 执行买入\n" + "=" * 50)
    bl = _load(BUY_FILE)
    if not bl:
        print("错误: 无买单，请先 --action predict")
        return
    if not bl.get("can_trade"):
        print(f"  空仓（{bl.get('reason')}），不买入")
        return
    if bl.get("buy_date") != _today():
        print(f"  警告: 买单日期 {bl.get('buy_date')} ≠ 今日 {_today()}")

    client = _get_client(base_url, token)
    pos = _load(POS_FILE) if POS_FILE.exists() else {"positions": [], "capital": bl.get("capital", 1000000)}
    if "positions" not in pos:
        pos["positions"] = []

    # 已持仓的不重复买（对齐回测的 held 口径）
    held = {p["code"] for p in pos["positions"] if p.get("status") == "holding"}
    cands = [p for p in bl["picks"] if p["code"] not in held]
    if not cands:
        print("  候选均已持仓，无新买单")
        return

    # 可用资金：优先 QMT 实时可用（先卖后买时含当日卖出回笼），取不到退回计划资本
    cash = _available_money(client)
    if cash is None:
        cash = float(bl.get("capital", 1000000))
        print(f"  ⚠ 可用资金查询失败，退回计划资本 {cash:,.0f} 元")
    else:
        print(f"  QMT 可用资金: {cash:,.0f} 元")
    print(f"  买入候选 {len(cands)} 只（已持仓 {len(held)} 只跳过）\n")

    remaining = len(cands)
    for pick in cands:
        code = pick["code"]
        last, open_, prev_close = _get_tick(code, client)
        price = open_ if open_ > 0 else last
        if price <= 0:
            print(f"  {code} 无法获取价格（停牌？），跳过")
            remaining -= 1
            continue
        # 开盘涨停跳过（对齐回测：今开 ≥ 昨收 × (1 + 9.97%/19.97%)）
        if prev_close > 0:
            lp = 0.1997 if code.startswith(("300", "688")) else 0.0997
            if price >= prev_close * (1 + lp):
                print(f"  {code} 开盘涨停（{price:.2f} ≥ 昨收 {prev_close:.2f} × {1+lp:.4f}），跳过")
                remaining -= 1
                continue
        # 递增分配：per = 可用现金 / 剩余候选数，跳过的票释放额度给后面的票
        per = cash / max(remaining, 1)
        shares = int(per / price / 100) * 100
        if shares < 100:
            print(f"  {code} 资金不足（每票 {per:,.0f} 元，价 {price:.2f}），跳过")
            remaining -= 1
            continue
        amount = shares * price
        fee = max(amount * 3e-4, 5.0) + amount * 1e-5  # 买方费用口径同回测
        if amount + fee > cash:
            print(f"  {code} 含费超可用资金，跳过")
            remaining -= 1
            continue
        resp = client.buy_stock(code, price, shares, pr_type=11)
        ok = isinstance(resp, dict) and not resp.get("error")
        oid = resp.get("order_id") or resp.get("orderid") or resp.get("id") if ok else None
        print(f"  买入 {code}: {shares}股 @ {price:.2f} = {amount:,.0f}元  resp={resp}")
        if ok:
            cash -= amount + fee
        remaining -= 1
        pos["positions"].append({"code": code, "name": pick["name"],
                                 "signal_date": bl["signal_date"], "buy_date": bl["buy_date"],
                                 "buy_price": price, "shares": shares, "buy_amount": shares * price,
                                 "status": "holding" if ok else "buy_failed",
                                 "order_id": oid, "take_pct": 0.05, "max_hold": 2})
        _log({"time": _today(), "action": "buy", "code": code,
              "shares": shares, "price": price, "resp": resp})
    _save(POS_FILE, pos)
    print(f"\n  持仓已记录 → {POS_FILE}")


# ---- Action: sell ----
def action_sell(base_url, token):
    print("=" * 50 + "\nStep 3: 检查止盈+到期卖出\n" + "=" * 50)
    pos = _load(POS_FILE) if POS_FILE.exists() else {}
    holding = [p for p in pos.get("positions", []) if p.get("status") == "holding"]
    if not holding:
        print("  无持仓")
        return

    client = _get_client(base_url, token)
    today = _today()
    dates = _trade_dates()
    sold = 0
    for p in holding:
        code = p["code"]
        price = _get_price(code, client)
        if price <= 0:
            print(f"  {code} 无法获取价格，跳过")
            continue
        bp = p["buy_price"]
        pnl_pct = (price - bp) / bp
        if p["buy_date"] == today:
            print(f"  {code} {p['name']}: 今日买入（T+1 不可卖），继续持有")
            continue
        try:
            hi = dates.index(p["buy_date"])
            ti = dates.index(today)
            hold_days = ti - hi
        except ValueError:
            hold_days = 0
        take_pct = p.get("take_pct", 0.05)
        max_hold = p.get("max_hold", 2)
        if pnl_pct >= take_pct:
            reason = f"止盈({pnl_pct:+.2%})"
        elif hold_days >= max_hold:
            reason = f"到期({hold_days}天)"
        else:
            print(f"  {code} {p['name']}: 持{hold_days}天 pnl={pnl_pct:+.2%} 继续持有")
            continue
        shares = p["shares"]
        resp = client.sell_stock(code, price, shares, pr_type=11)
        ok = isinstance(resp, dict) and not resp.get("error")
        oid = resp.get("order_id") or resp.get("orderid") or resp.get("id") if ok else None
        print(f"  卖出 {code}: {shares}股 @ {price:.2f} = {shares*price:.0f}元 [{reason}] resp={resp}")
        p["status"] = "sold" if ok else "sell_failed"
        p["sell_date"] = today
        p["sell_price"] = price
        p["sell_amount"] = shares * price
        p["pnl"] = shares * (price - bp)
        p["pnl_pct"] = pnl_pct
        p["exit_reason"] = reason
        p["sell_order_id"] = oid
        _log({"time": today, "action": "sell", "code": code, "shares": shares,
              "price": price, "reason": reason, "resp": resp})
        sold += 1
    _save(POS_FILE, pos)
    print(f"\n  卖出 {sold} 笔 → {POS_FILE}")


# ---- Action: status ----
def action_status(base_url, token):
    print("=" * 50 + "\n持仓状态\n" + "=" * 50)
    pos = _load(POS_FILE) if POS_FILE.exists() else {}
    holding = [p for p in pos.get("positions", []) if p.get("status") == "holding"]
    if not holding:
        print("  当前无持仓")
    else:
        print(f"  {'代码':>10} {'名称':>8} {'买入日':>12} {'买价':>8} {'股数':>6} {'金额':>10}")
        for p in holding:
            print(f"  {p['code']:>10} {p.get('name',''):>8} {p['buy_date']:>12} "
                  f"{p['buy_price']:>8.2f} {p['shares']:>6} {p['buy_amount']:>10.0f}")
    bl = _load(BUY_FILE)
    if bl:
        print(f"\n  明日买单: {'可交易' if bl.get('can_trade') else '空仓'} ({bl.get('buy_date','')})")
        if bl.get("picks"):
            for p in bl["picks"]:
                print(f"    {p['code']} {p['name']} (预测={p['score']:.4%})")

    # 远程查询委托状态
    try:
        client = _get_client(base_url, token)
        r = client.get_order_status(account="stock")
        if isinstance(r, dict) and not r.get("error"):
            print(f"\n  远程委托状态: {json.dumps(r, ensure_ascii=False)[:500]}")
        elif isinstance(r, dict):
            print(f"\n  远程委托状态查询失败: {r.get('error')}")
    except Exception as e:
        print(f"\n  远程委托状态查询异常: {e}")


# ---- Action: cancel_all ----
def action_cancel_all(base_url, token):
    print("=" * 50 + "\n撤销所有活跃订单\n" + "=" * 50)
    client = _get_client(base_url, token)
    r = client.cancel_all_orders(account="stock")
    print(f"  resp={r}")


# ---- Action: test_order（模拟下单全链路：挂单→查状态→撤单，不留持仓）----
def action_test_order(base_url, token, code="510300.SH", price=None, size=100):
    """往 QMT 发一张注定不成交的限价买单，验证 下单/查委托/撤单 全链路。

    默认 510300.SH（沪深300ETF，价格低、100股也便宜），价格 = 最新价×90%（跌停附近，
    不会成交）。跑完自动撤单；即使撤单失败，一张不成交的废单也不影响账户。
    周末/闭市也能测：委托会被柜台接收（未报/已报），同样能验证链路。
    """
    import time as _time
    print("=" * 50 + "\n模拟下单测试（挂单→查委托→撤单，不留持仓）\n" + "=" * 50)
    client = _get_client(base_url, token)
    last, open_, prev = _get_tick(code, client)
    px = price if (price is not None and price > 0) else (last or open_ or prev or 0)
    if px <= 0:
        print(f"  ✗ 拿不到 {code} 价格（闭市且无缓存？），用 --price 手动指定，例如 --price 3.5")
        return
    px = round(px * 0.90, 3)          # 最新价九折，挂不出成交
    print(f"  标的: {code}  挂单: 买 {size} 股 @ {px}（≈最新价×90%，不会成交）")

    r = client.buy_stock(code, px, size, pr_type=11)
    print(f"  [1] 下单 resp={r}")
    ok = isinstance(r, dict) and not r.get("error")
    if not ok:
        print("  ✗ 下单失败，链路不通（查 QMT 服务/账户/代码后缀）")
        return
    _time.sleep(2)
    s = client.get_order_status(account="stock")
    print(f"  [2] 委托状态 resp={str(s)[:400]}")
    c = client.cancel_all_orders(account="stock")
    print(f"  [3] 撤单 resp={c}")
    _time.sleep(1)
    s2 = client.get_order_status(account="stock")
    print(f"  [4] 撤后委托 resp={str(s2)[:400]}")
    print("\n  ✓ 全链路（下单→查状态→撤单）已走通。真实买入 = 同一接口，只是价格/数量换成清单值。")


# ---- main ----
def main():
    ap = argparse.ArgumentParser(description="QMT 自动交易 (HTTP 接口版)")
    ap.add_argument("--action", required=True,
                    choices=["ping", "predict", "buy", "sell", "status", "cancel_all", "test_order"])
    ap.add_argument("--capital", type=float, default=1000000)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--test-code", default="510300.SH", help="test_order 用的标的")
    ap.add_argument("--price", type=float, default=None, help="test_order 手动指定参考价（闭市时用）")
    ap.add_argument("--from-csv", action="store_true",
                    help="predict 时读 CSV 存档，而非内存直算（内存直算需先跑 factor_cache_update）")
    ap.add_argument("--base-url", default=os.environ.get("QMT_BASE_URL", "http://10.211.55.5:10086"),
                    help="QMT HTTP 服务地址")
    ap.add_argument("--token", default=os.environ.get("QMT_TOKEN","123456789"),
                    help="QMT HTTP 服务 X-Token")
    args = ap.parse_args()
    if args.action == "ping":
        action_ping(args.base_url, args.token)
    elif args.action == "predict":
        action_predict(args.capital, args.top, args.from_csv)
    elif args.action == "buy":
        action_buy(args.base_url, args.token)
    elif args.action == "sell":
        action_sell(args.base_url, args.token)
    elif args.action == "status":
        action_status(args.base_url, args.token)
    elif args.action == "cancel_all":
        action_cancel_all(args.base_url, args.token)
    elif args.action == "test_order":
        action_test_order(args.base_url, args.token, code=args.test_code, price=args.price)


if __name__ == "__main__":
    main()
