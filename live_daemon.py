#!/usr/bin/env python3
"""live_daemon — alpha_craft 实盘常驻调度（时钟 + 锁，不重复造流水线）

到点调用 ./live_pipeline.sh；本文件只负责：交易日判断、时间窗、防重复锁、
失败重试、ping 守卫、急停开关。选股/买卖规则全部留在现有脚本里，不改一处。

调度表（Asia/Shanghai，仅交易日）:
  17:05-18:30   daily   ./live_pipeline.sh daily   盘后拉数+因子+滚动训练+选股清单
  09:25-09:40   open    sell → buy                 先卖后买（回笼资金当日可用）
  09:40-11:30 / 13:00-14:50  每5分钟 sell          盘中止盈巡检（T+1 守卫在脚本内）
  15:10-15:40   status  ./live_pipeline.sh status  收盘对账（只读，不下单）

用法:
  python3 live_daemon.py                        # 常驻运行
  python3 live_daemon.py --once daily|open|sell|status|ping   # 立即跑一个动作
  python3 live_daemon.py --dry-run              # 只打印将执行的命令，不执行不落锁
  python3 live_daemon.py --status               # 查看锁 / 急停 / 今日计划
  python3 live_daemon.py --once buy --force     # 无视急停与当日锁强制重跑

急停 / 重跑:
  echo 0 > data/AUTO_TRADE      # 急停（删掉该文件或写 1 恢复）
  rm data/qmt_job_locks/日期_动作.ok    # 删锁后当日窗口内会重跑

注意:
  - 与 crontab 里的 live_pipeline 定时任务二选一（锁能挡住重复，但别依赖）。
  - Mac 睡眠会错过窗口: caffeinate -i python3 live_daemon.py
  - QMT 虚拟机与 HTTP 10086 需常开；daily 需要 JQ_USER/JQ_PASSWORD 在环境变量里。
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parent
LIVE = BASE / "live_pipeline.sh"
LOCK_DIR = BASE / "data" / "qmt_job_locks"
KILL_FILE = BASE / "data" / "AUTO_TRADE"
LOG_DIR = BASE / "logs"
LOG_FILE = LOG_DIR / "live_daemon.log"
JOB_LOG_DIR = LOG_DIR / "live_daemon_jobs"
INDEX_CSV = BASE / "data" / "csi300_jq" / "csi300_jq_index_daily.csv"
TZ = ZoneInfo("Asia/Shanghai")

# 时间窗（当日分钟数，含头不含尾）
W_DAILY = (17 * 60 + 5, 18 * 60 + 30)                                # 盘后流水线
W_OPEN = (9 * 60 + 25, 9 * 60 + 40)                                  # 开盘先卖后买
W_TP = ((9 * 60 + 40, 11 * 60 + 30), (13 * 60, 14 * 60 + 50))        # 盘中止盈(午休停)
W_STATUS = (15 * 60 + 10, 15 * 60 + 40)                              # 收盘对账(只读)
TP_EVERY = 5          # 盘中巡检间隔（分钟）
LOOP_SEC = 15         # 主循环心跳
MAX_RETRY = 2         # 同一动作失败重试上限（共 1+2 次）
RETRY_COOLDOWN = 120  # 失败后冷却秒数

_fail_counts: dict[str, int] = {}   # lock_name -> 连续失败次数
_retry_after: dict[str, float] = {} # lock_name -> 下次可触发时间戳
_dates_cache: dict = {"key": None, "dates": []}
_idle_logged: dict[str, str] = {}   # 非交易日/急停 每天只提示一次


# ---------- 基础 ----------
def now() -> dt.datetime:
    return dt.datetime.now(TZ)


def log(msg: str) -> None:
    line = f"[{now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def kill_switch_on() -> bool:
    """data/AUTO_TRADE 存在且内容为 0 → 急停。"""
    try:
        return KILL_FILE.read_text(encoding="utf-8").strip() == "0"
    except FileNotFoundError:
        return False


def trade_dates() -> list[str]:
    if not INDEX_CSV.exists():
        return []
    key = INDEX_CSV.stat().st_mtime
    if _dates_cache["key"] == key:
        return _dates_cache["dates"]
    out = []
    with open(INDEX_CSV, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            v = (row.get("trade_date") or "")[:10]
            if v:
                out.append(v)
    dates = sorted(set(out))
    _dates_cache.update(key=key, dates=dates)
    return dates


def is_trading_day(d: dt.datetime) -> bool:
    """日历里有今天 → 是；日历没更新到今天（盘后常态）且是工作日 → 按是；
    周末 / 日历明确跳过的节假日 → 否。"""
    if d.weekday() >= 5:
        return False
    dates = trade_dates()
    if not dates:
        return True  # 没有日历文件时退化为工作日判断
    ds = d.strftime("%Y-%m-%d")
    if ds in dates:
        return True
    return ds > dates[-1]


def _in(m: int, w: tuple[int, int]) -> bool:
    return w[0] <= m < w[1]


def plan(t: dt.datetime):
    """t 时刻应触发的动作；None = 无事可做。返回 (action, steps, kwargs)。"""
    if not is_trading_day(t):
        return None
    m = t.hour * 60 + t.minute
    if _in(m, W_DAILY):
        return "daily", [["daily"]], {"timeout": 5400}
    if _in(m, W_OPEN):
        return "open", [["sell"], ["buy"]], {"needs_ping": True}
    if any(_in(m, w) for w in W_TP):
        slot = (m // TP_EVERY) * TP_EVERY
        return f"tp_{slot // 60:02d}{slot % 60:02d}", [["sell"]], {"needs_ping": True}
    if _in(m, W_STATUS):
        return "status", [["status"]], {"timeout": 120}
    return None


# ---------- 锁 ----------
def acquire(lock_name: str) -> Path | None:
    """创建 {name}.ok；已存在返回 None（今天跑过或正在跑）。"""
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    p = LOCK_DIR / f"{lock_name}.ok"
    try:
        with open(p, "x"):
            pass
        return p
    except FileExistsError:
        return None


def job_failed(lock_name: str, lock_path: Path) -> None:
    n = _fail_counts.get(lock_name, 0) + 1
    _fail_counts[lock_name] = n
    if n > MAX_RETRY:
        fail = lock_path.with_suffix(".fail")
        lock_path.rename(fail)
        log(f"[{lock_name}] 第 {n} 次失败 → {fail.name}，今日不再重试（删 .fail 可手动重跑）")
    else:
        lock_path.unlink(missing_ok=True)
        _retry_after[lock_name] = time.time() + RETRY_COOLDOWN
        log(f"[{lock_name}] 第 {n} 次失败，{RETRY_COOLDOWN}s 后在窗口内重试")


# ---------- 执行 ----------
def _job_log(action: str) -> Path:
    d = JOB_LOG_DIR / now().strftime("%Y-%m-%d")
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{action}_{now().strftime('%H%M%S')}.log"


def run_pipeline(args: list[str], timeout: float, action: str, dry: bool) -> bool:
    cmd = [str(LIVE)] + args
    if dry:
        log(f"  [dry-run] $ {' '.join(cmd)}")
        return True
    log(f"  $ {' '.join(cmd)}")
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=BASE, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=timeout)
        out, rc = r.stdout or "", r.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = (e.stdout or "") if isinstance(e.stdout, str) else "", 124
    p = _job_log(action)
    p.write_text(out if out.endswith("\n") or not out else out + "\n", encoding="utf-8")
    for line in [l for l in out.strip().splitlines() if l.strip()][-5:]:
        log(f"    | {line}")
    log(f"  完成 rc={rc} 耗时 {time.time() - t0:.0f}s 完整输出 → {p.relative_to(BASE)}")
    return rc == 0


def ping_ok(dry: bool) -> bool:
    if dry:
        log("  [dry-run] $ ./live_pipeline.sh ping")
        return True
    try:
        r = subprocess.run([str(LIVE), "ping"], cwd=BASE, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=60)
        return "✓ 连接成功" in (r.stdout or "")
    except Exception as e:
        log(f"  ping 异常: {e}")
        return False


def trigger(action: str, steps: list[list[str]], *, timeout: float = 300,
            needs_ping: bool = False, dry: bool = False, force: bool = False) -> bool:
    """执行一组步骤（各自是 live_pipeline.sh 的参数）。全部成功才算成功。"""
    ds = now().strftime("%Y-%m-%d")
    lock_name = f"{ds}_{action}"
    if _retry_after.get(lock_name, 0) > time.time():
        return False
    if not dry:
        if kill_switch_on() and not force:
            log(f"[{lock_name}] 急停生效（data/AUTO_TRADE=0），跳过")
            return False
        if force:
            for suffix in (".ok", ".fail"):
                (LOCK_DIR / f"{lock_name}{suffix}").unlink(missing_ok=True)
        lock = acquire(lock_name)
        if lock is None:
            return False  # 今天已跑过（.ok 在）或正被别的进程跑
    else:
        lock = None
        log(f"[dry-run] 触发 {lock_name}: steps={steps}")

    if needs_ping and not ping_ok(dry):
        log(f"[{lock_name}] QMT ping 失败，本轮跳过")
        if not dry:
            lock.unlink(missing_ok=True)
            _retry_after[lock_name] = time.time() + RETRY_COOLDOWN
        return False

    ok = True
    for args in steps:
        ok = run_pipeline(args, timeout, action, dry)
        if not ok:
            break  # 卖失败就不买（ping 已过，失败说明有异常，保守处理）
    if dry:
        return ok
    if ok:
        log(f"[{lock_name}] ✅ 全部步骤成功")
        return True
    job_failed(lock_name, lock)
    return False


# ---------- 主循环 ----------
def loop(dry: bool) -> None:
    log("live_daemon 启动（Ctrl-C 退出）")
    log("窗口: daily 17:05 | open 09:25(sell→buy) | tp 每5分钟(09:40-11:30,13:00-14:50) | status 15:10")
    if not LIVE.exists():
        log(f"错误: 找不到 {LIVE}")
        sys.exit(1)
    if dry:
        log("** dry-run 模式：只打印命令，不执行、不落锁 **")
    if not any(os_ in __import__("os").environ for os_ in ("JQ_USER",)):
        log("提示: 环境变量缺 JQ_USER/JQ_PASSWORD，daily（盘后拉数）步骤会失败")

    while True:
        try:
            t = now()
            ds = t.strftime("%Y-%m-%d")

            if kill_switch_on():
                if _idle_logged.get("kill") != ds:
                    log("急停中（data/AUTO_TRADE=0）。删除该文件或写入 1 恢复。")
                    _idle_logged["kill"] = ds
            elif not is_trading_day(t):
                if _idle_logged.get("off") != ds:
                    log(f"{ds} 非交易日（或日历未更新且非工作日），今天休息。")
                    _idle_logged["off"] = ds
            elif plan_result := plan(t):
                action, steps, kw = plan_result
                trigger(action, steps, dry=dry, **kw)
        except KeyboardInterrupt:
            log("收到退出信号，bye")
            return
        except Exception as e:  # 单轮异常不拖垮守护
            log(f"主循环异常（忽略继续）: {e}")
        time.sleep(LOOP_SEC)


# ---------- 模拟 ----------
def simulate(date_str: str, step_min: int = 5) -> None:
    """用假时钟把某交易日从 09:00 走到 18:00，演示 daemon 会做什么。
    不执行、不落锁、不读急停；锁用内存集合模拟，行为与真实 loop 一致：
    同一动作当日只触发一次，之后的窗口时刻静默跳过。"""
    t = dt.datetime.strptime(f"{date_str} 09:00", "%Y-%m-%d %H:%M").replace(tzinfo=TZ)
    end = dt.datetime.strptime(f"{date_str} 18:00", "%Y-%m-%d %H:%M").replace(tzinfo=TZ)
    print(f"===== 模拟 {date_str}（步长 {step_min} 分钟，09:00→18:00；不执行不落锁）=====")
    if not is_trading_day(t):
        print(f"{date_str} 非交易日（或日历未更新且非工作日）→ daemon 全天只打一句「今天休息」")
        return
    done: set[str] = set()
    while t <= end:
        p = plan(t)
        if p:
            action, steps, kw = p
            if action in done:
                pass  # 真实 daemon：锁存在，静默跳过
            else:
                ping = "（先 ping QMT，不通则本轮跳过稍后重试）" if kw.get("needs_ping") else ""
                print(f"[{t.strftime('%H:%M')}] 触发 {action}: "
                      f"{' → '.join('./live_pipeline.sh ' + ' '.join(s) for s in steps)}{ping}")
                done.add(action)
        t += dt.timedelta(minutes=step_min)
    print(f"===== 结束：当日实际执行 {len(done)} 个动作，其余窗口时刻被当日锁挡住 =====")


# ---------- 状态查看 ----------
def print_status() -> None:
    t = now()
    ds = t.strftime("%Y-%m-%d")
    print(f"现在: {t.strftime('%Y-%m-%d %H:%M:%S %Z')}  交易日: {is_trading_day(t)}")
    print(f"急停: {'开（AUTO_TRADE=0）' if kill_switch_on() else '关'}")
    print(f"日历: {INDEX_CSV} 最后交易日 {trade_dates()[-1] if trade_dates() else '无'}")
    print("今日锁:")
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    hits = sorted(p.name for p in LOCK_DIR.glob(f"{ds}*"))
    for h in hits or ["（无，窗口未到或未跑）"]:
        print(f"  - {h}")


# ---------- 入口 ----------
def main() -> int:
    ap = argparse.ArgumentParser(description="alpha_craft 实盘常驻调度",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("用法:")[1] if __doc__ else None)
    ap.add_argument("--once", choices=["daily", "open", "sell", "status", "ping"],
                    help="立即执行一个动作（绕过时间窗，仍受急停/锁约束）")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令，不执行不落锁")
    ap.add_argument("--force", action="store_true", help="--once 时无视急停与当日锁")
    ap.add_argument("--status", action="store_true", help="查看锁/急停/日历状态")
    ap.add_argument("--simulate", metavar="YYYY-MM-DD",
                    help="模拟指定交易日 09:00→18:00 的调度（不执行不落锁）")
    ap.add_argument("--step", type=int, default=5, help="--simulate 的时间步长（分钟）")
    args = ap.parse_args()

    if args.status:
        print_status()
        return 0
    if args.simulate:
        simulate(args.simulate, step_min=args.step)
        return 0
    if args.once:
        steps = {
            "daily": ([["daily"]], dict(timeout=5400)),
            "open": ([["sell"], ["buy"]], dict(needs_ping=True)),
            "sell": ([["sell"]], dict(needs_ping=True)),
            "status": ([["status"]], dict(timeout=120)),
            "ping": ([["ping"]], dict(timeout=60)),
        }[args.once]
        ok = trigger(args.once, steps[0], dry=args.dry_run, force=args.force, **steps[1])
        return 0 if ok else 1
    loop(args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
