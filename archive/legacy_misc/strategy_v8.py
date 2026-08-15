#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
中证全指 T+1 交易策略 V8（最终版）
规则：当天跌(<0)买入 → 持有2天 → 累计跌幅超-1%止损（固定亏100元）
资金：1万本金循环使用，持仓期间无法开新仓
数据：从Excel文件读取（dt列=日期，指数涨跌幅列=日涨跌）
"""

import csv
import os
import sys

# ==================== 配置 ====================
INITIAL_CAPITAL = 10000  # 初始本金（元）
STOP_LOSS_PCT = -1.0     # 止损线（累计跌幅%）
HOLD_DAYS = 2            # 计划持有天数


def find_data_file():
    """自动搜索数据文件，支持多个候选路径"""
    candidates = [
        # 命令行参数指定
        sys.argv[1] if len(sys.argv) > 1 else None,
        # 当前工作目录
        "指数涨跌幅.xlsx",
        "./指数涨跌幅.xlsx",
        # 脚本所在目录
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "指数涨跌幅.xlsx"),
        # 常见upload目录
        "/mnt/agents/upload/指数涨跌幅.xlsx",
        "../upload/指数涨跌幅.xlsx",
        "upload/指数涨跌幅.xlsx",
    ]

    for path in candidates:
        if path and os.path.exists(path):
            return os.path.abspath(path)

    # 都没找到，返回第一个候选路径用于报错提示
    return candidates[2] if candidates[2] else "指数涨跌幅.xlsx"


# 数据文件路径
DATA_FILE = find_data_file()
# 输出CSV文件路径（默认保存到脚本所在目录或当前工作目录）
script_dir = os.path.dirname(os.path.abspath(__file__))
cwd = os.getcwd()
# 优先使用脚本所在目录（可写），其次当前目录
output_dir = script_dir if os.access(script_dir, os.W_OK) else cwd
OUTPUT_CSV = os.path.join(output_dir, "strategy_v8_result.csv")


def load_data(filepath):
    """从Excel文件读取数据，返回日期列表和涨跌幅列表"""
    try:
        import pandas as pd
    except ImportError:
        print("错误：缺少pandas依赖，请安装：pip install pandas openpyxl")
        raise

    if not os.path.exists(filepath):
        print(f"错误：数据文件不存在: {filepath}")
        print(f"请将Excel文件放置在: {filepath}")
        exit(1)

    df = pd.read_excel(filepath)

    # 自动识别列名（支持常见命名）
    date_col = None
    return_col = None

    for col in df.columns:
        col_str = str(col).strip()
        if col_str in ['dt', 'date', '日期', 'trade_date', '日期(第N天)']:
            date_col = col
        if col_str in ['指数涨跌幅', '涨跌幅', 'return', 'returns', '当日涨跌幅', '当日涨跌幅(%)']:
            return_col = col

    if date_col is None:
        # 尝试第一列
        date_col = df.columns[0]
        print(f"提示：自动使用第一列作为日期列: {date_col}")

    if return_col is None:
        # 尝试第二列
        return_col = df.columns[1]
        print(f"提示：自动使用第二列作为涨跌幅列: {return_col}")

    dates = df[date_col].tolist()
    returns = df[return_col].astype(float).tolist()

    print(f"✅ 数据加载成功: {len(returns)}个交易日")
    print(f"   日期范围: {dates[0]} ~ {dates[-1]}")

    return dates, returns


def run_strategy(dates, returns):
    """执行V8策略模拟"""
    capital_available = True  # 资金是否可用
    cumulative_pnl = 0        # 累计盈亏
    total_trades = 0          # 总交易次数
    total_stops = 0           # 止损次数
    total_skips = 0           # 因资金占用跳过次数

    trade_records = []        # 交易记录（用于资金回笼判断）
    daily_log = []            # 每日状态记录

    for i in range(len(returns)):
        day_num = i + 1
        today_return = returns[i]
        today_date = dates[i]
        # 统一日期格式
        if hasattr(today_date, 'strftime'):
            today_date = today_date.strftime('%Y-%m-%d')
        else:
            today_date = str(today_date)[:10]

        # 检查今天是否有持仓卖出（资金回笼）
        for t in trade_records:
            if t.get("sell_day") == day_num and not t.get("logged_sell", False):
                t["logged_sell"] = True
                capital_available = True
                break

        # 判断今天是否满足买入条件
        can_buy = (
            today_return < 0
            and capital_available
            and (i + HOLD_DAYS < len(returns))
        )

        if can_buy:
            # 获取未来两天数据
            day1_return = returns[i + 1]  # 次日
            day2_return = returns[i + 2]  # 第3天

            # ===== 累计-1%止损逻辑 =====
            stopped = False

            # 检查次日是否累计<=-1%
            if day1_return <= STOP_LOSS_PCT:
                hold_return = STOP_LOSS_PCT
                actual_pnl = 10000 * STOP_LOSS_PCT / 100  # -100元
                actual_sell_day = day_num + 1
                stopped = True
                total_stops += 1
                note = "次日止损(-100元)"
                day2_display = ""
            else:
                # 次日未触发，检查第3天累计是否<=-1%
                cum_day2 = day1_return + day2_return
                if cum_day2 <= STOP_LOSS_PCT:
                    hold_return = STOP_LOSS_PCT
                    actual_pnl = 10000 * STOP_LOSS_PCT / 100  # -100元
                    actual_sell_day = day_num + 2
                    stopped = True
                    total_stops += 1
                    note = "第3天止损(-100元)"
                    day2_display = f"{day2_return:+.2f}"
                else:
                    # 正常持有2天
                    hold_return = cum_day2
                    actual_pnl = 10000 * cum_day2 / 100
                    actual_sell_day = day_num + 2
                    stopped = False
                    day2_display = f"{day2_return:+.2f}"
                    if actual_pnl > 0:
                        note = "正常卖出(盈)"
                    else:
                        note = "正常卖出(亏)"

            # 更新累计盈亏
            cumulative_pnl += actual_pnl
            total_trades += 1
            capital_available = False

            # 记录交易（用于后续资金回笼判断）
            trade_records.append({
                "sell_day": actual_sell_day,
                "logged_sell": False,
            })

            daily_log.append({
                "day": day_num,
                "date": today_date,
                "return": today_return,
                "capital": "可用",
                "action": "买入",
                "day1": day1_return,
                "day2_display": day2_display,
                "hold_return": hold_return,
                "pnl": actual_pnl,
                "cumulative": cumulative_pnl,
                "note": note,
            })

        elif today_return < 0 and not capital_available:
            # 资金被占用，跳过
            total_skips += 1
            daily_log.append({
                "day": day_num,
                "date": today_date,
                "return": today_return,
                "capital": "占用",
                "action": "跳过",
                "day1": "",
                "day2_display": "",
                "hold_return": "",
                "pnl": "",
                "cumulative": cumulative_pnl,
                "note": "资金被占用",
            })

        else:
            # 无操作
            cap_status = "可用" if capital_available else "占用"
            note = "无操作"
            # 检查是否是卖出日
            for t in trade_records:
                if t.get("sell_day") == day_num:
                    note = "无操作(卖出日)"
                    break

            daily_log.append({
                "day": day_num,
                "date": today_date,
                "return": today_return,
                "capital": cap_status,
                "action": "--",
                "day1": "",
                "day2_display": "",
                "hold_return": "",
                "pnl": "",
                "cumulative": cumulative_pnl,
                "note": note,
            })

    return {
        "trades": trade_records,
        "daily_log": daily_log,
        "total_trades": total_trades,
        "total_stops": total_stops,
        "total_skips": total_skips,
        "cumulative_pnl": cumulative_pnl,
    }


def print_results(result, dates, returns):
    """打印策略结果"""
    daily_log = result["daily_log"]
    trades_in_log = [r for r in daily_log if r["action"] == "买入"]

    win_count = sum(1 for r in trades_in_log if "盈" in r["note"])
    loss_count = sum(1 for r in trades_in_log if "亏" in r["note"] and "止损" not in r["note"])

    print("=" * 100)
    print("中证全指 T+1 交易策略 V8（累计-1%止损）结果")
    print("=" * 100)
    print(f"\n【策略参数】")
    print(f"  初始本金: {INITIAL_CAPITAL:,}元")
    print(f"  买入条件: 当天下跌(<0)")
    print(f"  持有时间: 最多2天")
    print(f"  止损规则: 持仓期间累计跌幅<=-1%立即止损（固定亏100元）")
    print(f"  资金周转: 1万本金循环使用，持仓期间无法开新仓")

    print(f"\n【交易统计】")
    print(f"  总交易日: {len(returns)}天")
    print(f"  总交易: {result['total_trades']}次")
    print(f"  止损(-100元): {result['total_stops']}次")
    print(f"  正常卖出(盈): {win_count}次")
    print(f"  正常卖出(亏): {loss_count}次")
    print(f"  因资金占用跳过: {result['total_skips']}次")

    print(f"\n【盈亏汇总】")
    print(f"  总盈亏: {result['cumulative_pnl']:+.0f}元")
    print(f"  收益率: {result['cumulative_pnl'] / INITIAL_CAPITAL * 100:+.2f}%")
    print(f"  最大单次亏损: -100元（止损固定）")

    # 找出最大单次盈利
    if trades_in_log:
        max_trade = max(trades_in_log, key=lambda x: x["pnl"])
        print(f"  最大单次盈利: +{max_trade['pnl']:.0f}元（{max_trade['date']}）")

    print(f"\n【交易明细】")
    print(f"{'#':>3} | {'日期':>10} | {'当日':>7} | {'次日':>7} | {'第3天':>7} | {'收益':>7} | {'盈亏':>7} | {'说明'}")
    print("-" * 80)
    for i, r in enumerate(trades_in_log):
        d2 = r["day2_display"] if r["day2_display"] else "---"
        print(f"{i+1:>3} | {r['date']} | {r['return']:>+6.2f} | {r['day1']:>+6.2f} | {d2:>7} | {r['hold_return']:>+6.2f} | {r['pnl']:>+6.0f} | {r['note']}")


def export_csv(result, filepath):
    """导出逐日明细到CSV"""
    daily_log = result["daily_log"]

    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "日期", "当日涨跌幅(%)", "资金状态", "操作",
            "次日涨跌幅(%)", "第3天涨跌幅(%)", "实际收益(%)",
            "盈亏(元)", "累计盈亏(元)", "操作说明"
        ])

        for log in daily_log:
            day2_val = log["day2_display"].replace("%", "") if log["day2_display"] else ""

            # 浮点精度处理
            hr = log["hold_return"]
            hr_str = f"{hr:.2f}" if hr != "" else ""
            pnl_str = f"{log['pnl']:.0f}" if log["pnl"] != "" else ""
            cum_str = f"{log['cumulative']:.0f}"

            writer.writerow([
                log["date"],
                f"{log['return']:.2f}",
                log["capital"],
                log["action"],
                f"{log['day1']:.2f}" if log["day1"] != "" else "",
                day2_val,
                hr_str,
                pnl_str,
                cum_str,
                log["note"],
            ])

    print(f"\n✅ CSV已导出: {filepath}")


if __name__ == "__main__":
    # 1. 加载数据
    dates, returns = load_data(DATA_FILE)

    # 2. 运行策略
    result = run_strategy(dates, returns)

    # 3. 打印结果
    print_results(result, dates, returns)

    # 4. 导出CSV
    export_csv(result, OUTPUT_CSV)
