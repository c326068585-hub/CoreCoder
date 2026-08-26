# CoreCoder Evaluation

> 本文档记录 CoreCoder Harness 的实验与证据。**明确区分两类证据**：
>
> - **Deterministic evidence**：单元 / 集成测试、本地确定性估算——可复现、无模型成本。
> - **Real-model evidence**：真实 DeepSeek（或历史模型）运行——有模型成本、样本量小、**不声称统计显著性**。

## 1. Coding Eval（eval/tasks，001–020）

20 个 repository-level 任务，覆盖：debugging、跨文件 root-cause、多文件 feature、long-horizon pipeline、context pressure、tool error recovery、test-failure self-repair、兼容性重构、API migration 等。

- Judge：deterministic（结构化维度：functional_correctness / regression_safety / change_scope / test_quality），无 LLM-as-Judge。
- Runner：`eval/runner.py`——每 attempt 独立 workdir + trace 目录（workdir 外），子进程 `python -m corecoder -p <instruction>`，trace 摘要进入 result schema。
- Report：schema 2.0（experiment metadata 含 commit / thinking / effort / budget），`eval/results/` gitignored。

**Baseline（f7147be，真实运行，20 任务 × 3 repeats = 60 runs）**：

| 指标 | 值 |
|---|---|
| Pass | 60/60 |
| valid traces | 60/60（trace_coverage 100%） |
| trace completeness | 100% |
| cost accounting coverage | 100%（exact mode） |
| context compression 触发 | 0（预算充足） |
| scheduler：观察到并行执行 | 44/60 attempts |
| scheduler：使用过并行 batch 的任务 | 15/20 |

## 2. MCP Eval（eval/mcp_tasks，M01–M10）

10 个 deterministic tool-selection 任务（synthetic stdio MCP environment，真实 MCPServer transport，无网络/无 Fake）：

| Task | 挑战 |
|---|---|
| M01 | 单一精确工具选择 |
| M02 | 近邻干扰（order/refund 家族）区分 |
| M03 | 跨 server 同名（github__search vs jira__search） |
| M04 | 两工具链 + 参数依赖（search → get） |
| M05 | 跨 server workflow（PR → ticket） |
| M06 | lexical mismatch（"payment" ↔ query_transactions） |
| M07 | 近重复描述（6 个 customer 工具） |
| M08 | built-in + MCP 混合（读 workspace → MCP 调用） |
| M09 | retrieval-miss / fallback 候选（弱词汇关联） |
| M10 | 50-tool 多阶段压力 |

Judge 全部 deterministic，reference trajectory PASS / adversarial trajectory FAIL 均有测试固化（tests/test_mcp_eval.py）。

## 3. Context Pressure Experiment

同一预算下压力组（task 010/014/015/020）的压缩行为观测（真实运行，诊断用，非正式结论）：

- 6f7b61b（memory 功能前）：24 attempts，18/24 PASS（75%）；压力组 15/21；compressed attempts 10/16（62.5%）vs non-compressed 5/5（100%）。
- 关键机制发现（deterministic）：上下文估算曾只算 content/tool_calls，漏掉 system/schemas/reasoning_content（40k reasoning 仅估 5,071）→ 修复后 8k 预算真实触发压缩。

## 4. Structured Memory Negative Ablation（Phase 2C）

同 commit（49f4f95）paired counterbalanced 实验：48 attempts（24 OFF + 24 ON），8 tasks × 3 repeats × 2 modes，deepseek-v4-flash，budget 8192，thinking enabled / effort high。

**PRIMARY（预注册 vulnerable subset 010/014/015/020，各 12 attempts）**：

| Mode | Pass |
|---|---:|
| OFF | 8/12（66.7%） |
| ON | 7/12（58.3%） |

**Verdict：NEGATIVE。** 配对证据：overall fail→pass 2 vs pass→fail 4；vulnerable 1 vs 2。主要回归：015（1/3→0/3）、016、020；唯一改善 010（+1）。另测得部署侧开销：ON 使 provider prompt-cache hit rate 0.744→0.436（pinned 段每次更新改变前缀），actual cost +35.7%；normalized（all-miss）基本持平。

**结论原样保留（不包装成正结果）**：Structured Memory 未在预注册压力子集证明成功率收益，且引入可归因的 cache 开销 → **默认关闭**（`CORECODER_STRUCTURED_MEMORY=0`）。

## 5. Progressive Acceptance Smoke（Phase 3D-1，真实 DeepSeek v4-flash）

4 attempts（planned=4 断言通过）：M01/progressive **PASS**、M09/progressive **PASS**、M10/all FAIL（基建故障，见下）、M10/progressive **PASS**。

M10 ALL vs Progressive（真实 run）：

| Metric | ALL | Progressive |
|---|---:|---:|
| active tools peak | 50 | 8 |
| tool schema tokens（静态） | 7,492 | 2,456 |
| system inventory（静态） | 2,633 | 1,129 |
| combined static | 10,125 | 3,585 |
| prompt tokens（per LLM call） | 5,018 | 3,185（−36.5%） |
| actual cost | $0.001338 | $0.000654（−51.1%，cache hit 49%→79%） |
| compression | 1× hard_collapse | 0 |
| required chain | ✗（崩溃） | ✓ |
| passed | ✗ | ✓ |

> 注：reduction 数字仅代表该次真实运行的观测 + 确定性静态重建；**不是**正式统计 benchmark。

**Infrastructure finding**：M10/ALL 在 hard_collapse 后出现 DeepSeek Provider 400（`reasoning_content in thinking mode must be passed back`）——合成 assistant 回合 + tool-call group 被切散导致 replay 非法（Phase 3E P0 修复）。

## 6. Phase 3E Regression Run（1 attempt，真实 DeepSeek v4-flash）

修复 hard_collapse 结构完整性后重跑 M10/ALL（budget 8192）：**400 不再出现**（output 无 BadRequestError，errors.count=0）。该次运行因 300s 超时失败（ALL 模式 50 工具 @8k 下 70 次 LLM 调用 / 37 次压缩的循环）——超大静态上下文是 Progressive Disclosure 要解决的场景，与 400 修复无关。§25 目标（provider 不再因 reasoning replay 报 400）达成。

## 7. Deterministic Evidence 清单（可复现，无模型成本）

| 领域 | 测试 |
|---|---|
| Trace | schema/完整性/隐私/并行语义不改变（tests/test_trace.py） |
| Cost accounting | cache-aware 计价、exact/upper_bound 模式（tests/test_cost_accounting.py） |
| Context accounting | 全字段估算、schema 计入、逐层压缩触发（tests/test_context_accounting.py） |
| Tool-call group integrity | 原子 group、无 dangling、DeepSeek replay 合法性（tests/test_context_integrity.py） |
| Scheduler | 冲突矩阵/顺序/统计（tests/test_tool_scheduling.py） |
| MCP transport | 真实 stdio subprocess：id 路由/notification/malformed/timeout/exit/cleanup（tests/test_mcp_transport.py） |
| MCP resources | read/write 冲突、EXCLUSIVE 回退（tests/test_mcp_resources.py） |
| Progressive | ranking/working set/activation/telemetry/isolation（tests/test_tool_search.py + test_tool_disclosure.py） |
| TypeError dispatch | 绑定 vs 内部异常区分（tests/test_tool_dispatch.py） |
| Executor | 单池复用/barrier/cleanup/子代理独立（tests/test_executor.py） |
| MCP Eval | M01–M10 judge reference/adversarial（tests/test_mcp_eval.py） |

`python -m pytest tests/ -q` → **465 passed, 0 failed, 0 errors**。
