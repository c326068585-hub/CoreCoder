# CoreCoder

> A lightweight **AI coding agent harness** for tool orchestration, observability,
> context management and MCP tool scaling.

CoreCoder 是一个面向 AI Coding Agent 的轻量级 Harness，重点探索**工具调度（Tool Scheduling）、Trace / Eval、Context Engineering 与 MCP Tool Scaling**。它不是一个"开箱即用的生产级 Claude Code 替代品"，而是一个结构清晰、可读、可扩展的工程化基线——适合阅读源码、做实验、以及在此基础上构建自己的 Agent 能力。

**Attribution**：本项目基于开源项目 [he-yufeng/CoreCoder](https://github.com/he-yufeng/CoreCoder) 进行二次开发。原始的 Agent Loop 与基础工具实现来自上游；本仓库在此之上进行了 Harness Engineering 增强（工具调度、Trace/Eval、上下文计量、MCP 传输加固、渐进式工具披露等），并附带对应实验证据。

---

## 核心能力

- **Agent Loop** — `user → LLM(tools) → tool calls → execute → append results → next round`（`max_rounds=50`）
- **Conflict-aware Tool Scheduler** — READ_ONLY / RESOURCE_WRITE / EXCLUSIVE 三态并发模型 + 资源重叠检测
- **Trace / Observability** — append-only JSONL，隐私优先（默认只记 hash 与数字指标）
- **Context Engineering** — 全请求上下文计量 + 三层压缩（50/70/90%）+ 工具调用组结构完整性
- **MCP Progressive Disclosure** — Registry → Lexical Search → Top-K → Working Set → active_tools
- **Multi-model** — OpenAI SDK / LiteLLM，DeepSeek V4 thinking（reasoning_content replay）+ cache-aware 计费

## Architecture

```mermaid
flowchart TD
    U[User Task] --> R[Agent Runtime]

    subgraph R [Agent Runtime]
        CM[Context Manager<br/>full-request accounting<br/>50/70/90 compression]
        TR[Trace Recorder<br/>JSONL · privacy-first]
        TS[Tool Scheduler<br/>READ_ONLY / RESOURCE_WRITE / EXCLUSIVE<br/>ResourceRef overlap · per-agent executor]
        SM[Structured Memory<br/>experimental · default OFF]
    end

    R --> AT[Active Tools]
    AT --> B[Built-ins<br/>bash · read_file · write_file · edit_file<br/>glob · grep · agent]
    AT --> MCP[ MCP Progressive Disclosure ]
    subgraph MCP [MCP Progressive Disclosure]
        REG[ToolRegistry<br/>server__tool namespace]
        IDX[Lexical ToolSearchIndex]
        WS[Bounded Working Set]
    end
    MCP --> STDIO[stdio JSON-RPC 2.0<br/>request-id routing · timeout<br/>typed errors · resource metadata]

    R --> G[LLM Gateway<br/>OpenAI / LiteLLM]
    G --> TC[Tool Calls]
    TC --> TS
```

调度语义：无冲突调用进入同一 batch 并行（如 `read a.txt` + `read b.txt`）；资源冲突与 EXCLUSIVE 调用形成 barrier（如 `write a.txt` 后 `read a.txt` 串行）；`bash` / 未知工具保守 EXCLUSIVE。

## Quick Start

```bash
pip install -e .            # or: pip install corecoder
```

配置模型（任意 OpenAI-compatible API，或通过 LiteLLM 接入其支持的提供商）：

```bash
export OPENAI_API_KEY=sk-...                 # 不要提交真实 key
export OPENAI_BASE_URL=https://api.deepseek.com
export CORECODER_MODEL=deepseek-v4-flash

# 交互式 REPL
corecoder

# 单次执行
corecoder -p "read src/main.py and fix the broken import"
```

可选 MCP 配置（`~/.corecoder/mcp.json`）：

```json
{
  "mcpServers": {
    "docs": {
      "command": "python",
      "args": ["-m", "your_mcp_server"],
      "timeout": 30,
      "tool_concurrency": {
        "search_documents": "read_only",
        "update_document": "exclusive"
      },
      "tool_resources": {
        "read_doc":  {"reads":  [{"namespace": "filesystem", "argument": "path"}]},
        "update_doc": {"writes": [{"namespace": "filesystem", "argument": "path"}]}
      }
    }
  }
}
```

`corecoder` 命令来自 `pyproject.toml` 的 `[project.scripts]`（`corecoder.cli:main`）。

## Tool Scheduler

`ConcurrencyMode` 三态：

| Mode | 语义 |
|---|---|
| `READ_ONLY` | 可与其他 READ_ONLY 并行（`read_file` / `glob` / `grep`） |
| `RESOURCE_WRITE` | 资源不重叠时可并行（`write_file` / `edit_file`） |
| `EXCLUSIVE` | 严格串行 barrier（`bash` / `agent` / 未配置的 MCP 工具） |

- `ResourceRef` 归一化资源并检测 read×write / write×write 重叠；filesystem 命名空间支持**递归目录**语义（目录读与嵌套写冲突）。
- 执行顺序保持模型调用顺序；同一 batch 内并行、batch 之间串行（conflict barrier）。
- 每 Agent 一个 `ThreadPoolExecutor`（惰性创建、`chat()` 结束时关闭），不跨 batch 复用提交。
- MCP 工具默认 EXCLUSIVE；可通过 `tool_resources` 声明参数派生的资源元数据，声明缺失/解析失败时保守回退 EXCLUSIVE。

示例：

```
read a.txt  +  read b.txt   → 并行
write a.txt +  read a.txt   → 冲突，串行
bash(...)   +  任意调用      → EXCLUSIVE barrier
```

## Trace / Observability

append-only JSONL（`trace_id` / `agent_id` / `parent_agent_id` / `seq`），事件覆盖：agent 生命周期、round、LLM 调用、scheduler batch、tool start/end、approval、context compression、tool search、error/retry、memory/working-set 更新。

**隐私优先**：默认不记录用户原始 prompt、源码正文、tool 输出与 `reasoning_content`——只记 hash 与数字指标；正文仅在显式开启 content tracing 时以 redacted preview 形式记录。本实现**不是** OpenTelemetry-compatible。

## Eval

| 套件 | 内容 |
|---|---|
| **Coding Eval** | 20 个 repository-level 任务（debugging、multi-file feature、long-horizon、context pressure、tool error recovery、refactor、API migration 等），deterministic judge + 结构化维度评分 |
| **MCP Eval** | 10 个 deterministic tool-selection 任务（M01–M10）：near-neighbor 区分、跨 server 同名、多工具链、lexical mismatch、built-in+MCP 混合、50-tool 压力 |

Judge 均为 deterministic：reference trajectory 必须 PASS、adversarial trajectory 必须 FAIL，无 LLM-as-Judge。

## Evidence Highlights

**Coding baseline**（真实运行，20 任务 × 3 repeats = 60 runs）：60/60 valid traces，100% trace completeness，100% exact cost-accounting coverage；scheduler 遥测：44/60 attempts 观察到并行执行，15/20 任务实际使用并行 batch。

**MCP scaling**（50 MCP tools @ 8K budget，真实 acceptance run 的静态工具上下文重建）：

| 指标 | ALL | Progressive |
|---|---:|---:|
| Active MCP tools | 50 | 8 |
| Tool schema tokens | 7,492 | 2,456 |
| System inventory tokens | 2,633 | 1,129 |
| Combined static | 10,125 | 3,585 |

**Reduction：64.6%（combined static）**。*脚注：这是 active tool static-context reduction，不是完整 end-to-end token/cost reduction；未声称正式统计 benchmark。*

**Acceptance smoke**（真实 DeepSeek v4-flash，各 1 次）：M01 progressive **PASS**、M09 progressive **PASS**、M10 progressive **PASS**（M10 ALL 在同一预算下因超大静态上下文触发压缩并超时——正是 Progressive Disclosure 要解决的场景）。

## Progressive Disclosure

```
ToolRegistry → Lexical ToolSearchIndex → Initial Top-K → bounded Working Set → active_tools
```

- 7 个 core built-ins **永远可见**（bash/read_file/write_file/edit_file/glob/grep/agent）。
- MCP 工具量小或静态开销低于预算比例（默认 `max_context × 20%`）→ **fast path 全部注入**；否则按任务目标做 initial Top-K（默认 8）。
- 模型缺工具时可调用 `search_tools(query)` → 命中加入 working set → **下一轮 schemas 真实可见**（激活语义有集成测试）。
- **system tool inventory 与 LLM tools schemas 始终来自同一个 active tool collection**；working set 有界（默认 12），已成功使用的工具优先保留。
- 默认 `CORECODER_TOOL_DISCLOSURE=all`（兼容优先）；Progressive 为可选模式。

## Context Engineering

- **Full-request Context Accounting**：`system prompt + messages + tool schemas + reasoning_content` 全部计入（不是只算 messages）。
- 三层压缩：50% → tool output trimming；70% → LLM summary；90% → hard collapse。
- **Tool-call group structural integrity**：`assistant(tool_calls) + 对应 tool results` 作为 atomic group 压缩，杜绝 dangling tool results；压缩不注入合成 assistant 回合（修复了 DeepSeek thinking-mode 下的 `reasoning_content` replay 400）。
- Thinking provider：`reasoning_content` 只参与 context accounting / replay，**不写入 Trace / summary / memory**。

## Structured Memory

**Experimental · Default OFF**。实现过 bounded pinned structured memory（≤768 estimated tokens、Agent-local），并做了同 commit paired ablation。**当前设计未在预注册的 pressure subset 上证明成功率收益（OFF 8/12 vs ON 7/12，verdict: NEGATIVE），因此默认关闭**。这是工程实验，不是 production feature win。详见 [docs/EVALUATION.md](docs/EVALUATION.md)。

## Project Structure

```
corecoder/
  agent.py            Agent loop + scheduler + tool dispatch
  context.py          Full-request accounting + 3-layer compression + group integrity
  trace.py            JSONL trace recorder + privacy-first summarize
  memory.py           Structured Task Memory (experimental, off by default)
  llm.py              OpenAI SDK / LiteLLM gateway + cache-aware pricing
  tools/
    registry.py       ToolRegistry (built-in + MCP, canonical names)
    search.py         Lexical ToolSearchIndex (deterministic ranking)
    working_set.py    Bounded agent-local MCP working set
    search_tools.py   search_tools internal capability (progressive mode)
    mcp.py            stdio JSON-RPC transport + typed errors + resource metadata
eval/
  runner.py           Coding eval runner + reports
  tasks/              001–020 coding tasks
  mcp_runner.py       MCP eval runner (isolated config/HOME)
  mcp_tasks/          M01–M10 tool-selection tasks
tests/                465 automated tests (含真实 stdio subprocess MCP integration)
```

## Configuration

| Env | 默认 | 说明 |
|---|---|---|
| `CORECODER_MODEL` | gpt-4o | 模型名 |
| `CORECODER_MAX_CONTEXT` | 128000 | 上下文预算（压缩阈值基准） |
| `CORECODER_MAX_TOKENS` | 4096 | 单次响应上限 |
| `CORECODER_TEMPERATURE` | 0.0 | 采样温度 |
| `CORECODER_THINKING_MODE` / `CORECODER_REASONING_EFFORT` | provider default | DeepSeek thinking |
| `CORECODER_STRUCTURED_MEMORY` | 0 | 1/true 启用（experimental） |
| `CORECODER_TOOL_DISCLOSURE` | all | `all` \| `progressive` |
| `CORECODER_MCP_TOP_K` | 8 | 初始 Top-K（1–20） |
| `CORECODER_MCP_WORKING_SET_MAX` | 12 | working set 上限 |
| `CORECODER_MCP_DISCLOSURE_BUDGET_RATIO` | 0.20 | fast-path 预算比例 |
| `CORECODER_TRACE_FILE` | — | JSONL trace 输出路径 |

## Design Trade-offs

1. **Lexical retrieval instead of embeddings** — deterministic、零额外模型成本；语义召回受限。
2. **MCP 未配置默认 EXCLUSIVE** — 正确性优先；并发度更低（不猜测工具是否只读）。
3. **Structured Memory 默认 OFF** — 实验未证明收益（NEGATIVE ablation）。
4. **Progressive Disclosure 默认 all** — 兼容优先；Progressive 作为显式可选模式。

## Known Limitations

- MCP server 的 cwd 可能在 Agent `cd` 后与 workspace 分叉。
- Tool retrieval 仅 lexical（无 embedding / BM25 / 学习排序）。
- MCP Eval 是 synthetic environment（非真实第三方 MCP server 全行为）。
- 尚未跑完整统计性的 ALL-vs-Progressive 正式 benchmark（仅 acceptance smoke + deterministic 单元证据）。
- Structured Memory 为 experimental 且默认关闭。

## Docs

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — 详细调用链（Agent Loop / Scheduler / Context / MCP / Trace / Sub-Agent）
- [docs/EVALUATION.md](docs/EVALUATION.md) — 实验记录与证据分类（deterministic vs real-model）
- [docs/RESUME_EVIDENCE.md](docs/RESUME_EVIDENCE.md) — 面试可追溯证据（Claim → Evidence → Commit）

## Tests

```
python -m pytest tests/ -q
465 passed
```

465 项自动化测试，其中包含真实 stdio subprocess 的 MCP transport integration tests。

## License

MIT（基于 [he-yufeng/CoreCoder](https://github.com/he-yufeng/CoreCoder) 二次开发；上游 LICENSE 保留）。
