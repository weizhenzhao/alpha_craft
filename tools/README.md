# alpha_craft tools — 流水线工具化与自动化

把 `realtime_alpha_predict_pipeline.sh` / `postclose_pipeline.sh` / `daily_pipeline.sh` 里的命令
封装成**可复用的工具层**，用 OS crontab 调度数据流水线，用 Cursor SDK 链式触发 LLM 分析。

## 架构

```
                    ┌──────────────────────────────────────────────┐
                    │  tools/steps.py   单步函数（唯一真相源）       │
                    │  10 个 step + 3 个 workflow + prepare_analysis │
                    └───────────────┬──────────────┬───────────────┘
                              ┌─────┴─────┐  ┌─────┴──────┐
                ┌─────────────┴──┐   ┌────┴────────┐  │
        tools/cli.py        tools/mcp_server.py        │
        (crontab 用)         (Cursor agent / 任意        │
         JSON 输出            MCP client 用，stdio)      │
                │                      │                │
        orchestrator.sh        .cursor/mcp.json         │
        (crontab 入口)         注册 alpha-craft server   │
                │                                        │
         workflow A/B 成功 ──> tools/trigger_analysis.py
                                  (cursor_sdk 启 local agent)
                                          │
                            .cursor/skills/alpha-craft-pipeline/
                            SKILL.md（含 5 条分析规则）+ reference.md
```

三层调用面都指向 `steps.py`，agent 和 crontab 永不漂移。

## 文件

| 文件 | 作用 |
|---|---|
| `tools/steps.py` | 10 个单步函数 + 3 个 workflow 编排 + `prepare_analysis`。唯一真相源 |
| `tools/cli.py` | 命令行分发器，每个 step/workflow 一个子命令，JSON 输出。crontab 用 |
| `tools/mcp_server.py` | MCP server（stdio），把 steps 暴露成 14 个 tool。agent 用 |
| `tools/trigger_analysis.py` | 用 `cursor_sdk` 启 local agent 跑工作流 C（5 条规则分析） |
| `tools/orchestrator.sh` | crontab 入口：跑 workflow A/B → 成功后链式触发分析 |
| `.cursor/mcp.json` | 注册 alpha-craft MCP server |
| `.cursor/skills/alpha-craft-pipeline/SKILL.md` | skill：三个 workflow 编排 + 逐字嵌 5 条分析规则 |
| `.cursor/skills/alpha-craft-pipeline/reference.md` | 每个 tool 的参数/返回/常见错误 |

## 三个工作流

| 工作流 | 触发 | 步骤 | 一键调用 |
|---|---|---|---|
| A 盘中实时 | 周一至五 14:50 | realtime_quotes → jq_fundamentals → merge_panel → alpha_incremental → cache_update → predict | `cli.py workflow-realtime` / MCP `workflow_realtime` |
| B 盘后聚宽覆盖 | 周一至五 17:00 | postclose_jq_daily → index → fundamentals → panel → alpha_incremental → cache_update → predict | `cli.py workflow-postclose` / MCP `workflow_postclose` |
| C 末日分析 | A/B 成功后链式 | prepare_analysis → agent 按 5 条规则分析 → data/analysis_YYYYMMDD.md | `trigger_analysis.py` / MCP `prepare_analysis` |

## 安装 crontab

1. **准备环境变量文件**（聚宽账号 + Cursor API key）：
   ```bash
   cat > ~/.alpha_craft.env <<'EOF'
   export JQ_USER="你的聚宽账号"
   export JQ_PASSWORD="你的聚宽密码"
   export CURSOR_API_KEY="你的 Cursor API key（Dashboard → Integrations）"
   export ALPHA_CRAFT_MODEL="auto"
   EOF
   chmod 600 ~/.alpha_craft.env
   ```

2. **写入 crontab**：
   ```bash
   crontab -l 2>/dev/null > /tmp/cron_bak
   cat >> /tmp/cron_bak <<'EOF'
   50 14 * * 1-5 cd /root/autodl-tmp/alpha_craft && ./tools/orchestrator.sh realtime  >>logs/orchestrator_$(date +\%Y\%m\%d).log 2>&1
   0  17 * * 1-5 cd /root/autodl-tmp/alpha_craft && ./tools/orchestrator.sh postclose >>logs/orchestrator_$(date +\%Y\%m\%d).log 2>&1
   EOF
   crontab /tmp/cron_bak
   crontab -l   # 确认
   ```

   cron 默认 PATH 很精简，`orchestrator.sh` 已 export `/root/miniconda3/bin`。如 cron 仍报
   `python: not found`，在 crontab 顶部加 `PATH=/root/miniconda3/bin:/usr/bin:/bin`。

3. **日志**：
   - 数据步骤 → `logs/tools_YYYY-MM-DD.log`（每个 step 带 `[HH:MM:SS] >>> step: cmd` 头）
   - orchestrator → `logs/orchestrator_YYYYMMDD.log`
   - 分析输出 → `data/analysis_YYYY-MM-DD.md`

## 手动使用

### 命令行（crontab 同款）
```bash
cd /root/autodl-tmp/alpha_craft
python -m tools.cli workflow-realtime                    # 跑盘中实时
python -m tools.cli workflow-postclose                   # 跑盘后覆盖（当天）
python -m tools.cli workflow-postclose --start 2026-07-09 --end 2026-07-10  # 补跑区间
python -m tools.cli alpha-incremental --date 2026-07-10  # 单步补算某天 alpha
python -m tools.cli cache-update --dates 2026-07-10      # 单步更新某天 cache
python -m tools.cli predict                              # 重预测
python -m tools.cli prepare-analysis                     # 抽末日分析数据
python -m tools.cli prepare-analysis --date 2026-07-09   # 指定日
```
每个子命令输出 JSON，退出码 0=成功 1=失败，便于脚本分支。

### Cursor agent（交互式）
重启 Cursor 让 `.cursor/mcp.json` 生效后，对 agent 说"分析今天的预测"或"跑盘后覆盖"，
`alpha-craft-pipeline` skill 会自动加载（描述里含触发词），agent 通过 MCP 调用工具并按 5 条规则分析。

### 链式分析（A/B 完成后自动）
```bash
CURSOR_API_KEY=xxx python tools/trigger_analysis.py       # 分析末日
CURSOR_API_KEY=xxx python tools/trigger_analysis.py --date 2026-07-10
```
无 `CURSOR_API_KEY` 时软跳过（退出 0），数据流水线不受影响。

## 在非 Cursor 的 agent / MCP client 里复用

`tools/mcp_server.py` 是标准 stdio MCP server，任何 MCP client 都能注册。例如 Claude Desktop
的 `claude_desktop_config.json`：
```json
{
  "mcpServers": {
    "alpha-craft": {
      "command": "/root/miniconda3/bin/python",
      "args": ["-m", "tools.mcp_server"],
      "cwd": "/root/autodl-tmp/alpha_craft",
      "env": {"INDUSTRY_SOURCE": "sw"}
    }
  }
}
```
SKILL.md 的「可移植加载」说明：脚本启动的 agent 先 Read 本文件再执行；任何能读 Markdown
的 agent 都能用这套规则，不强制 Cursor。

## 常见问题

| 现象 | 修复 |
|---|---|
| 某天 alpha 全 0 | 当天 `alpha_incremental` 没跑，cache 把缺失填 0。`alpha-incremental --date 该日` → `cache-update --dates 该日` → `predict` |
| jq 步骤 auth 失败 | 设 `JQ_USER`/`JQ_PASSWORD` |
| 链式分析没触发 | `CURSOR_API_KEY` 未设；或 orchestrator 日志里看 trigger_analysis 退出码 |
| MCP tool 在 Cursor 里不可见 | 改了 `.cursor/mcp.json` 后需重启 Cursor |
| cron 没触发 | `crontab -l` 确认；检查 cron 服务 `systemctl status cron`；PATH 问题 |

## 依赖

- Python 3.12，`mcp>=1.27`（MCP server）、`cursor-sdk`（链式分析）、`pandas`（prepare_analysis）
- 已装在 `/root/miniconda3`。`cursor-sdk` 装：`pip install cursor-sdk`
