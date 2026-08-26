# CoreCoder — Resume Evidence

> 本文件仅面向项目作者（简历 / 面试准备），不是面向用户的功能文档。
> 每条 Claim 都要求：可追溯的 Commit、可复现的 Test / Experiment、以及安全 / 不安全的措辞对照。
> 原则：**只说做过的事**；real-model 证据注明样本量；不声称统计显著性；benchmark 数据不进 README/简历主体。

---

## 1. Trace / Observability

| 项 | 内容 |
|---|---|
| **Claim** | 设计并实现隐私优先的 append-only JSONL Agent Trace：事件 schema、agent 树（agent_id / parent_agent_id / parent_tool_call_id）、进程内单调 seq、trace→eval 指标摘要 |
| **Evidence** | `corecoder/trace.py`；`summarize_trace()` 输出 eval 友好指标（trace_complete / tool_calls_by_name / cache-aware cost / compression_by_layer / per_agent / disclosure telemetry） |
| **Commit** | `05fe5f7`（trace 早期）+ 后续多阶段扩展（memory/disclosure 遥测在 `b10fb70`、`4f2d548`） |
| **Test** | tests/test_trace.py（schema 完整性、隐私、并行语义不改变、trace_id 冲突检测） |
| **Safe wording** | "Built a privacy-first JSONL agent trace with tree-structured agent identity and eval-ready summarization" |
| **Unsafe** | "Built an OpenTelemetry-compatible observability platform"（代码不支持 OTel） |

## 2. Conflict-aware Tool Scheduler

| 项 | 内容 |
|---|---|
| **Claim** | 实现三态并发模型（READ_ONLY / RESOURCE_WRITE / EXCLUSIVE）+ 资源重叠检测 + 保序并行调度，并用于真实 eval 遥测 |
| **Evidence** | `agent.py`（`_calls_conflict` / `_build_execution_batches` / `_exec_tools_safely`）；`tools/base.py`（ConcurrencyMode / ResourceRef / filesystem recursive overlap）；per-agent ThreadPoolExecutor（Phase 3E） |
| **Commit** | `da57afc`（scheduler 核心）、`4f2d548`（executor 生命周期） |
| **Test** | tests/test_tool_scheduling.py（21 项冲突矩阵）、tests/test_executor.py（8 项）、tests/test_mcp_resources.py（9 项）；baseline 遥测 44/60 attempts 并行、15/20 任务用过并行 batch |
| **Safe wording** | "Built a conflict-aware tool scheduler with resource-overlap detection and ordered parallel execution" |
| **Unsafe** | "All tool calls run in parallel automatically"（只有无冲突调用进同一 batch） |

## 3. Context Accounting / Engineering

| 项 | 内容 |
|---|---|
| **Claim** | 实现 full-request context accounting（system + messages + tool schemas + reasoning_content），并修复了压缩时破坏 tool-call group 结构导致的 provider 400 |
| **Evidence** | `corecoder/context.py`：`estimate_context_tokens` 全字段估算；50/70/90 三层压缩；`_complete_suffix` 原子 tool-call group；不注入合成 assistant 回合 |
| **Commit** | `be0a3f9`（accounting 修复）、`8be102f`（group structural integrity） |
| **Test** | tests/test_context_accounting.py、tests/test_context_integrity.py（原子 group / 无 dangling / DeepSeek replay 合法性捕获） |
| **Real evidence** | Phase 3E 真实回归：修复后 M10/ALL 不再出现 `reasoning_content` 400（1 run，基建验证） |
| **Safe wording** | "Fixed a provider-visible bug where context compression broke thinking-mode tool-call replay; added structural-integrity tests" |
| **Unsafe** | "Invented a context-compression algorithm"（三层结构来自 Claude Code 思路，见 Attribution） |

## 4. MCP Transport Hardening

| 项 | 内容 |
|---|---|
| **Claim** | 实现并加固 stdio JSON-RPC MCP 客户端：dedicated reader thread、request-id 路由、notification 过滤、超时、typed errors、进程退出传播、`server__tool` namespace |
| **Evidence** | `corecoder/tools/mcp.py`（MCPServer / MCPTool / 错误类型）；deterministic stdio fixture server（tests/fixtures + eval/mcp_fixture_server.py） |
| **Commit** | `2b37a4f`（transport hardening：reader/pending/timeout/typed errors） |
| **Test** | tests/test_mcp_transport.py（13 项真实 subprocess：id 路由、notification、malformed、timeout、exit、cleanup、stderr 隔离、双 server 隔离） |
| **Safe wording** | "Hardened a stdio MCP client with request-id routing, timeouts and typed errors, verified by real subprocess integration tests" |
| **Unsafe** | "Built a production-grade MCP framework"（synthetic 测试环境，未覆盖真实第三方 server 全行为） |

## 5. MCP Progressive Disclosure

| 项 | 内容 |
|---|---|
| **Claim** | 实现 feature-flagged progressive tool disclosure：lexical ToolSearchIndex → initial Top-K → bounded working set → active_tools（system inventory 与 schemas 同源），并验证 50-tool 场景静态上下文显著下降 |
| **Evidence** | `tools/search.py`、`tools/working_set.py`、`tools/search_tools.py`、`agent.py`（`_get_active_tools` / `_initial_retrieval` / `_apply_search_results`）；`CORECODER_TOOL_DISCLOSURE` |
| **Commit** | `b10fb70`（主框架） |
| **Test** | tests/test_tool_search.py（14）+ test_tool_disclosure.py（25：fast path / hidden 隐藏 / 激活后下一轮可见 / working-set 边界与保留 / 隔离 / telemetry） |
| **Real evidence** | 50 MCP @8k：combined static 10,125→3,585（−64.6%，acceptance run 静态重建）；M01/M09/M10 progressive PASS（各 1 run） |
| **Safe wording** | "Built a lexical progressive-disclosure framework that cut 50-tool static tool context by ~65% while keeping core tools always visible" |
| **Unsafe** | "Progressive disclosure reduces end-to-end cost by 51%"（那是单次 run 的 actual-cost 观测，非统计结论）；"semantic retrieval"（纯 lexical） |

## 6. Eval Harness

| 项 | 内容 |
|---|---|
| **Claim** | 建立 Coding（20 任务）与 MCP（M01–M10）两套 deterministic eval：隔离 workdir/trace、结构化解题评分、paired/counterbalanced 运行支持、report schema 2.0 |
| **Evidence** | `eval/runner.py`、`eval/mcp_runner.py`（每 attempt 独立临时 HOME/config，不碰用户真实 mcp.json）、`eval/scoring.py` |
| **Commit** | `6f7b61b`（trace 指标）、`b99b9f4`（MCP benchmark） |
| **Test** | tests/test_eval_metrics.py、test_mcp_eval.py（reference PASS / adversarial FAIL） |
| **Safe wording** | "Built deterministic eval harnesses with judge-reference/adversarial testing" |
| **Unsafe** | "Achieved 100% benchmark pass rate"（那是旧 baseline 的观测，不是本 Harness 的卖点；benchmark 数据不进 README 主体） |

## 7. Structured Memory（negative experiment）

| 项 | 内容 |
|---|---|
| **Claim** | 实现了 bounded pinned structured memory 并做了同 commit paired ablation；结果 NEGATIVE，未在预注册 pressure subset 证明收益，故默认关闭——体现"实验→数据→决策"的方法论 |
| **Evidence** | `corecoder/memory.py`；`eval/results/memory_ablation_same_commit_*.json`（48 attempts） |
| **Commit** | `49f4f95`（实现）；Phase 2C 报告（verdict NEGATIVE） |
| **Test** | tests/test_memory.py（29 项：bounds/merge/压缩生存/隔离/隐私） |
| **Safe wording** | "Ran a pre-registered paired ablation on a memory feature; the experiment showed no success benefit, so the feature is off by default" |
| **Unsafe** | "Improved agent success with structured memory"（数据不支持）；把 NEGATIVE 包装成正结果 |

## 8. DeepSeek hard-collapse bug（problem-solving narrative）

| 项 | 内容 |
|---|---|
| **Claim** | 从真实运行定位并修复 provider-visible bug：hard collapse 注入合成 assistant 回合 + 切散 tool-call group → DeepSeek thinking replay 400 |
| **Evidence** | 本地 capturing-client 复现请求结构；`_complete_suffix` 原子 group 修复；真实回归 1 run 确认 400 消失 |
| **Commit** | `8be102f` |
| **Test** | tests/test_context_integrity.py（8 项，含 captured replay legality） |
| **Safe wording** | "Diagnosed a provider-visible replay bug exposed by a real run, fixed it with structural invariants, and verified the fix end-to-end" |
| **Unsafe** | "Found a bug in DeepSeek's API"（bug 在我们的压缩层，不是 provider） |

---

## 可复现基线

- 全量测试：`python -m pytest tests/ -q` → **465 passed, 0 failed, 0 errors**。
- Commit 链：`49f4f95`（memory）→ `2b37a4f`（MCP transport）→ `b99b9f4`（MCP eval）→ `b10fb70`（progressive）→ `8be102f`/`4f2d548`/`06be19e`（Phase 3E 加固）。
- 未 push（Codex/上游负责发布）。
