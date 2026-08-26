# CoreCoder

> 面向 AI Coding Agent 的**轻量级 Harness**，重点探索**工具调度（Tool Scheduling）、Trace / Eval、Context Engineering 与 MCP Tool Scaling**。

它不是"开箱即用的生产级 Claude Code 替代品"，而是一个结构清晰、可读、可扩展的工程化基线。

**归因**：本项目基于开源项目 [he-yufeng/CoreCoder](https://github.com/he-yufeng/CoreCoder) 进行二次开发。原始的 Agent Loop 与基础工具实现来自上游；本仓库在此之上进行了 Harness Engineering 增强（工具调度、Trace/Eval、上下文计量、MCP 传输加固、渐进式工具披露等），并附带对应实验证据。

[English](README.md) · [Architecture](docs/ARCHITECTURE.md) · [Evaluation](docs/EVALUATION.md) · [Resume Evidence](docs/RESUME_EVIDENCE.md)

## 核心能力

- **Agent Loop** — `user → LLM(tools) → tool calls → execute → append results → next round`
- **Conflict-aware Tool Scheduler** — READ_ONLY / RESOURCE_WRITE / EXCLUSIVE + 资源重叠检测 + 保序并行
- **Trace / Observability** — append-only JSONL，隐私优先（默认只记 hash 与数字指标）
- **Context Engineering** — 全请求上下文计量 + 三层压缩（50/70/90%）+ tool-call group 结构完整性
- **MCP Progressive Disclosure** — Registry → Lexical Search → Top-K → Working Set → active_tools
- **Multi-model** — OpenAI SDK / LiteLLM，DeepSeek V4 thinking（reasoning_content replay）+ cache-aware 计费

## 快速开始

```bash
pip install -e .
export OPENAI_API_KEY=sk-...                       # 不要提交真实 key
export OPENAI_BASE_URL=https://api.deepseek.com
export CORECODER_MODEL=deepseek-v4-flash

corecoder                                        # 交互式 REPL
corecoder -p "read src/main.py and fix the broken import"   # 单次执行
```

MCP 可选配置在 `~/.corecoder/mcp.json`（`command` / `args` / `timeout` / `tool_concurrency` / `tool_resources`），示例见英文 README。

## 关键指标（真实运行）

- **Coding baseline**：20 任务 × 3 repeats = 60 runs，60/60 valid traces、100% trace completeness、100% exact cost-accounting coverage；scheduler 遥测 44/60 attempts 并行、15/20 任务用过并行 batch。
- **MCP scaling（50 tools @ 8K，静态工具上下文重建）**：ALL → Progressive：active 50→8、tool schema 7,492→2,456、system inventory 2,633→1,129、combined 10,125→3,585（**−64.6%**）。*注：这是 active tool static-context reduction，非 end-to-end 结论。*
- **Acceptance smoke**（真实 DeepSeek v4-flash，各 1 次）：M01 / M09 / M10 progressive 全部 PASS。

## Structured Memory（Experimental · 默认关闭）

实现过 bounded pinned structured memory 并做了同 commit paired ablation；**未在预注册 pressure subset 证明成功率收益（OFF 8/12 vs ON 7/12，verdict: NEGATIVE），因此默认关闭**。这是工程实验，不是 production feature win。详见 [docs/EVALUATION.md](docs/EVALUATION.md)。

## 配置

`CORECODER_TOOL_DISCLOSURE`（all|progressive，默认 all）· `CORECODER_MCP_TOP_K`（8）· `CORECODER_MCP_WORKING_SET_MAX`（12）· `CORECODER_MCP_DISCLOSURE_BUDGET_RATIO`（0.20）· `CORECODER_MAX_CONTEXT`（128000）· `CORECODER_STRUCTURED_MEMORY`（0/1，默认 0）· `CORECODER_TRACE_FILE`。

## 测试

```
python -m pytest tests/ -q
465 passed
```

465 项自动化测试，包含真实 stdio subprocess 的 MCP transport integration tests。

## License

MIT（基于 he-yufeng/CoreCoder 二次开发；上游 LICENSE 保留）。
