# CoreCoder Harness Upgrade Audit

> 审计范围：`corecoder/` 全部源码、`eval/` runner/scoring/13 个任务、`tests/` 全部 12 个测试文件、`article/`、`README*`。
> 方法：逐文件精读真实代码（非 README 推断），关键结论均附 `文件:行号` 引用；两个并行审计子代理分别完成 eval 任务逐卡分析和测试覆盖分析。
> 基线验证：`pytest tests/` 在本环境 89 通过、0 真实失败（39 项因 DSH 文件沙箱拒绝写入 `%TEMP%`/`~/.corecoder` 报 PermissionError，属环境限制，非代码缺陷）。
> 现状版本：`__version__ = "0.3.0"`（`corecoder/__init__.py:3`）。

**总判断**：CoreCoder 已具备一个"意外地完整"的调度内核（`ConcurrencyMode`/`ResourceRef` 冲突检测/有序回填/并行批）、6 个结构化 eval judge 和 13 个任务、9 种以上经过精测的调度场景。真正的差距不在"从零造"，而在四条主线：**零可观测性**（无 trace）、**Eval 无法产生可量化的过程指标**（token/cost/调用数全为 None）、**上下文压缩不可逆且无结构化记忆**、**无异常恢复能力**（session 只是消息转储）。MCP 全量注入与命名冲突丢弃是第六个问题。

---

## 0. 代码基线事实表（审计速查）

| 模块 | 关键事实 | 引用 |
|---|---|---|
| Agent 主循环 | `chat()` 内 `for _ in range(max_rounds)`；LLM 无 tool_calls 即返回文本 | `corecoder/agent.py:109-151` |
| 调度内核 | `ConcurrencyMode{READ_ONLY, RESOURCE_WRITE, EXCLUSIVE}`；`ResourceRef(namespace, identifier, recursive)` | `corecoder/tools/base.py:11-16,19-41` |
| 冲突检测 | `_calls_conflict()`：EXCLUSIVE 恒冲突；否则比对 reads×writes / writes×reads / writes×writes 三组重叠 | `corecoder/agent.py:189-220` |
| 分批 | `_build_execution_batches()` 保序：可并行的连续调用合成批，冲突即拆批；结果按 `ScheduledToolCall.index` 回填 | `corecoder/agent.py:27-37,231-282,359-407` |
| 并行执行 | `ThreadPoolExecutor(max_workers=min(8, len))`，每次批新建 | `corecoder/agent.py:382-394` |
| 工具并发默认值 | read/glob/grep=READ_ONLY；write/edit=RESOURCE_WRITE；bash/agent=EXCLUSIVE（类默认） | `tools/read.py:9` `tools/glob_tool.py:9` `tools/grep.py:13` `tools/write.py:10` `tools/edit.py:20` `tools/base.py:56` |
| 资源元数据 | `resources_read()/resources_written()` 返回 `set[ResourceRef]`；`filesystem_resource()` 解析绝对路径 | `tools/base.py:44-46,79-83` |
| bash 安全 | 9 条危险模式正则 → `ApprovalRequired`；输出 15k 截断（head 6k+tail 3k）；cd 追踪写 `context.cwd` | `tools/bash.py:20-30,54-99,110-124` |
| 上下文压缩 | 50%/70%/90% 三层：`_snip_tool_outputs`→`_summarize_old`→`_hard_collapse`；token 估算 `len//3` | `corecoder/context.py:22-34,41-43,69-133` |
| LLM | openai SDK 流式 + `stream_options.include_usage`；3 次指数退避重试；全局 token 计数 | `corecoder/llm.py:109-203` |
| 计费 | 内置价格表（gpt/deepseek/claude/qwen/kimi），未知模型返回 None | `corecoder/llm.py:52-80,97-107` |
| 会话 | `save_session` 只存 messages+model；非原子 `write_text`；无 schema_version | `corecoder/session.py:38-63` |
| Eval | `run_one` 子进程跑 `python -m corecoder -m model -p instruction`；token/cost 字段硬编码 None | `eval/runner.py:104-158,150-157` |
| Eval 评分 | 4 维加权 `{functional_correctness:0.5, regression_safety:0.2, change_scope:0.15, test_quality:0.15}` | `eval/scoring.py:8-13` |
| Eval 任务 | 13 个（basic×8 + advanced×5），7 个 legacy 元组 judge + 6 个结构化 dict judge | `eval/tasks/*` |
| MCP | stdio JSON-RPC；`load_mcp_tools` 全量装载；重名工具**静默丢弃**；默认 EXCLUSIVE | `tools/mcp.py:19-64,173-246` |
| 工具注入 | `_tool_schemas()` 每轮全量注入；system prompt 内 tool_list 全量列出 | `corecoder/agent.py:106-107` `corecoder/prompt.py:9` |
| 文档 | `README_CN.md` FAQ 声称"不支持 Subagent/MCP"——与实际代码（AgentTool、MCP 集成）矛盾 | `README_CN.md:170-174` |

---

## 1. Tool Scheduler

### 1.1 现状：已经存在的机制（不要重造）

调度流水线已经是 `Tool Calls → 批构建 → 冲突检测 → 并行/串行执行 → 按序回填`：

- 一个 LLM 回合产出的多个 tool_call 进入 `_build_execution_batches()`（`agent.py:231-282`）。判定"能否与当前候选批合并"的是 `_can_join_parallel_batch()`（`agent.py:222-229`）：未知工具或 EXCLUSIVE → False；否则要求与批内**每一个**成员 `_calls_conflict` 均为 False。
- `_calls_conflict()`（`agent.py:189-220`）先看模式（任一 EXCLUSIVE 即冲突），再对 reads/writes 集合做三组笛卡尔积重叠检查（`agent.py:211-220`）；任何元数据抛异常（非法参数、第三方工具 bug）都安全回退为冲突（`agent.py:201-209`）。
- `_exec_tools_safely()`（`agent.py:359-407`）：并行批用 `ThreadPoolExecutor`（`max_workers=min(8, len)`），串行批逐个执行；结果写入 `results[index]`，`zip(resp.tool_calls, results)` 原序拼接 tool 消息（`agent.py:141-146`）。
- 资源归一化：`ResourceRef.overlaps()` 支持命名空间相等、identifier 相等、以及 filesystem 命名空间下的**递归包含判定**（`base.py:27-41`），grep/glob 的目录级递归读可以拦截"嵌套目录内写"。

现有测试已覆盖（`tests/test_tool_scheduling.py`，24 个用例）：R/R 并行（L44）、EXCLUSIVE 串行 barrier（L63）、多 EXCLUSIVE 保序（L83）、结果按模型调用序回填（L100）、未知工具=barrier（L115）、同文件 R/W 冲突（L178）、不同文件 R/W 不冲突（L199）、递归目录读 vs 嵌套写（L212）、非法参数安全回退（L239）、不同文件 W 并行（L252/L412）、W/W 同文件隔离（L397）、冲突 barrier 计数（L336）、统计与省时估算（L290/L317/L362）。

**结论**：本节的"设计目标"一半已经落地。审计的重点是找出**剩余缺口**并给出加固设计，而不是重新发明调度器。

### 1.2 当前哪些 Tool Call 会并发

- `read_file`/`grep`/`glob`（READ_ONLY）连续且资源不重叠 → 并行。
- `write_file`/`edit_file`（RESOURCE_WRITE）作用于**不同文件**且与其他调用资源不重叠 → 并行（有测试固化该行为：`test_independent_writes_parallelize_by_default`、`test_resource_writes_execute_concurrently`）。
- `agent` 工具按参数动态决定：`read_only`→READ_ONLY、`isolated_write`→RESOURCE_WRITE、`standard`/缺省→EXCLUSIVE（`tools/agent.py:56-66`）。
- MCP 工具：默认 EXCLUSIVE（串行）；`mcp.json` 的 `tool_concurrency` 可把单个工具配成 read_only/resource_write 从而参与并行（`tools/mcp.py:231-243`）。
- 同一 MCP server 的并发调用实际仍被 `MCPServer._lock` 串行化（`tools/mcp.py:24,110-124`）——安全但无吞吐收益。

### 1.3 剩余 race condition 清单（真实代码层面）

| # | Race / 缺口 | 证据 | 现状风险 |
|---|---|---|---|
| R1 | **MCP 工具无资源元数据**：`MCPTool` 不实现 `resources_read/written`（`mcp.py:148-170` 无这两个方法），一旦被配置为 read_only/resource_write，与 `edit_file` 对同一底层文件的读写冲突**检测不到**，可能 R/W 并行 | `tools/mcp.py:148-170` + `agent.py:201-209` 空集合不冲突 | 中（依赖配置者判断） |
| R2 | **`ToolContext.cwd` 共享可变**：`with_context()` 浅拷贝共享同一 context 对象（`base.py:61-65`）；`bash` 的 cd 追踪写 `context.cwd`（`bash.py:79-82`）。bash 是 EXCLUSIVE 所以当前不并发，但**没有锁保护**；未来任何 RESOURCE_WRITE 工具改 cwd 即竞争 | `tools/base.py:61-65` `tools/bash.py:79-82` `tools/context.py:34-38` | 低（现被 EXCLUSIVE 掩盖） |
| R3 | **`_changed_files` 模块级全局**跨 Agent/跨进程共享（`edit.py:15,74`、`write.py:38`）。GIL 下 `set.add` 原子，但子代理的编辑会污染全局集合，且该变量只被测试引用（`/diff` 用的是 `context.changed_files`，`cli.py:251`） | `tools/edit.py:15,74` `tools/write.py:38` | 低（语义泄漏，建议删除） |
| R4 | **无 per-tool 超时**：批量墙钟时间无上限。只有 bash 有 timeout 参数（`bash.py:54`）；read/grep/glob/agent（尤其子代理 `sub.chat`，`tools/agent.py:136`）卡死会拖垮整批与整个 agent | `agent.py:380-405` | 中 |
| R5 | **失败判定是字符串前缀**：`_tool_result_failed()` 靠 `"Error:"`/`"Blocked:"` 等前缀（`agent.py:336-344`）；合法工具输出以 `Error:` 开头会被误判失败，且错误分类信息丢失 | `agent.py:336-344` | 低 |
| R6 | **executor 每批新建**：`ThreadPoolExecutor` 在循环内反复构造（`agent.py:383`），批量工具多时开销可见 | `agent.py:382-394` | 低 |
| R7 | **`_exec_tool` 的 `except TypeError`**（`agent.py:174-175`）会吞掉 `execute()` 内部真实抛出的 TypeError，误报"bad arguments" | `agent.py:174-177` | 低 |

### 1.4 设计：README/WRITE/SIDE_EFFECT Access Metadata 与 Conflict Detection 加固

**目标流水线（在现有内核上扩展）**：

```
Tool Calls → Access Analysis → Conflict Detection → Parallel Batch → Ordered Merge
```

1. **Access Metadata 升级**（`tools/base.py`）：
   - 新增 `AccessKind = READ | WRITE | SIDE_EFFECT` 枚举，与现有 `ConcurrencyMode` 互补：`ConcurrencyMode` 描述工具的默认调度姿态；`AccessKind` 描述**单次调用**的访问语义，由 `tool.access_for(arguments) -> AccessInfo` 返回。
   - `AccessInfo(read: set[ResourceRef], write: set[ResourceRef], kind: AccessKind)`。
   - 默认实现：`kind = SIDE_EFFECT if concurrency_mode == EXCLUSIVE else (READ if READ_ONLY else WRITE)`，保持向后兼容——所有现有内置工具不用改声明即可自动获得正确语义。
   - 内置工具按需补强：`EditFileTool` 已声明 R+W（`edit.py:45-49`）✓；`WriteFileTool` 建议补 `resources_read`（写前读校验场景）与**父目录创建副作用**声明；`BashTool` 保持 EXCLUSIVE/SIDE_EFFECT 不变（不可分析其文件访问面）。
2. **Conflict Detection 扩展**（`agent.py:_calls_conflict` 内）：
   - 判定矩阵：R/R 可并行；R/W、W/R、W/W 同资源冲突；**任一方 kind==SIDE_EFFECT 且另一方非空资源集 → 冲突**；双方都是 SIDE_EFFECT → 恒冲突（保守）。
   - 空资源集的 READ（例如 `read_file` 参数缺失）按现有逻辑回退冲突（已有测试 `test_invalid_resource_arguments_fall_back_to_conflict`）。
   - `ResourceRef` 增加命名空间注册表：filesystem 之外允许自定义 namespace 的 overlap 策略（MCP 资源 URI 用 `mcp://server/...` 前缀，identifier 相等即冲突）。
3. **Parallel Batch 不变**：复用 `_build_execution_batches` 的顺序保持逻辑（顺序安全由"批间串行、批内并行"保证——后一批在前一批**全部**完成后才开始，`agent.py:368-405` 是顺序循环）。
4. **Ordered Merge 不变**：结果按 `index` 回填（`agent.py:392-399`），LLM 侧无感知。
5. **加固项**：
   - 共享 `ThreadPoolExecutor`（Agent 生命周期内复用，避免 R6）。
   - `_exec_tool_with_stats` 增加可选 wall-clock 超时包装（默认 None 不生效，bash 已有内部 timeout；对 agent/read 等可配置），解决 R4。
   - 用结构化错误对象替代字符串前缀判定（`ToolExecution` 增加 `failed: bool | None`、`error_category`），解决 R5——同时是第 2 节 trace 的输入。
   - cwd 变更加 `threading.RLock` 或改为 per-call 局部 cwd 推导，解决 R2。
   - 删除/降级 `_changed_files` 模块全局，统一走 `context.changed_files`，解决 R3。

### 1.5 不同文件的 Write 是否允许并行：设计理由

**允许**，理由（全部可在当前实现中验证）：

1. **资源独立性**：`EditFileTool`/`WriteFileTool` 的副作用面 = 单个文件路径 + 其父目录 `mkdir(parents=True, exist_ok=True)`（`write.py:36`，exist_ok 幂等）。两个不同文件的写入在文件系统层面无共享状态，互不可见。
2. **无共享可变计数/缓存**：工具实例经 `with_context` 绑定同一 `ToolContext`，唯一共享可变状态是 `changed_files`（`set.add` 在 CPython GIL 下原子，见 R3 处置）。
3. **顺序无关性**：同一 LLM 回合内对两个不同文件的写，其最终内容与执行顺序无关（模型已把两个内容都放进参数里）。
4. **可回滚性**：Eval/恢复场景下，文件级 patch（`WorkspaceChangeSet.apply` 三方合并，`tools/workspace.py:29-64`）按 relative_path 独立应用，天然支持并发产生的多文件变更。

**边界（必须串行）**：同文件 W/W、同文件 R/W（旧内容被读到——`edit_file` 的 read-modify-write 非原子，`edit.py:57-73`）、目录级递归写（未来 `BashTool` 若引入写目录元数据）、以及任何 SIDE_EFFECT 工具。当前冲突检测已覆盖前两者（`test_conflicting_writes_remain_separate`）。

### 1.6 MCP Tool 无法确定副作用时的保守策略

现状已默认 EXCLUSIVE（`mcp.py:155`，`load_mcp_tools` 未配置即 EXCLUSIVE，`mcp.py:231-243`），**这是正确的保守默认**。加固设计：

1. 三层递进：
   - 配置层 `tool_concurrency`（现状已有）→ 明确 read_only/resource_write/exclusive。
   - 声明层：MCP 工具可带 `annotations.readOnlyHint`/`annotations.destructiveHint`（MCP 协议字段，`tools/list` 返回），`MCPTool` 读取后映射到 `AccessInfo`，并可把 `resource_uris` 参数（`mcp://` schema）解析为 `ResourceRef("mcp", uri)`。
   - 兜底层：任何无法判定副作用的调用（无声明、无注解、参数无法解析）→ `kind = SIDE_EFFECT` → 与一切并行冲突（`agent.py:201-209` 的异常回退已保证安全）。
2. 同一 server 的 read_only 工具允许并行（但受 `_lock` 串行，属安全上限）；跨 server 才真正并行。
3. 默认不因配置错误扩大并行：`tool_concurrency` 值非法 → 回退 EXCLUSIVE + stderr 警告（已有测试 `test_invalid_mcp_concurrency_mode_warns_and_falls_back`）。

### 1.7 测试计划（pytest）

现状已覆盖（见 1.1），**新增**（`tests/test_tool_scheduling.py` 扩展或新文件 `tests/test_access_metadata.py`）：

| 用例 | 断言 |
|---|---|
| `test_side_effect_tool_never_parallel` | SIDE_EFFECT 工具与任何非空资源集调用 `_calls_conflict==True`，批次全串行 |
| `test_mcp_read_only_without_resource_declared_conflicts_with_edit` | 配置 read_only 但无资源声明的 MCP 工具 vs `edit_file(同路径)` → 冲突（堵 R1） |
| `test_mcp_read_only_with_declared_uri_parallelizes` | 声明 `mcp://docs/a` 的两调用可并行；与 `mcp://docs/a` 写冲突 |
| `test_rr_parallel_rw_ww_serial_matrix` | 三调用 `[read(f), write(f), read(f)]` → `[(True,[read]),(False,[write]),(True,[read])]`（补"同文件 R/W 时序断言"缺口，见审计子代理报告） |
| `test_tool_timeout_wrapper` | 卡死的 read 工具在超时后返回错误，不阻塞后续批次 |
| `test_structured_failure_classification` | `ToolExecution.failed/error_category` 字段正确，不再依赖字符串前缀 |
| `test_cwd_mutation_locked` | 两个 RESOURCE_WRITE 工具并发改 cwd 不产生撕裂值（配合锁实现） |
| `test_changed_files_uses_context_not_global` | 删除 `_changed_files` 后 `context.changed_files` 行为不变 |

---

## 2. Trace / Observability

### 2.1 现状

**零可观测性**：全仓库无 trace 模块。仅有的遥测是（1）`LLM.total_prompt_tokens/total_completion_tokens/estimated_cost` 计数器（`llm.py:94-107,178-179`）；（2）`Agent.scheduler_stats()` 批/工具统计（`agent.py:284-307`）；（3）CLI 的 `/tokens`、`/scheduler` 命令（`cli.py:179-225`）。三者都是**内存聚合**，无时间线、无事件、无持久化，进程退出即失。

### 2.2 数据模型（JSONL 事件）

`corecoder/trace.py` 定义 `TraceEvent`（dataclass，`to_json` 序列化），每行一个事件：

```jsonc
{
  "trace_id": "t_9f2c...",        // 一次 agent 会话一个 id
  "seq": 42,                       // 单调递增，跨事件排序
  "ts": 1710000000.123,            // epoch 秒（float）
  "round": 3,                      // agent 主循环轮次
  "event": "tool_end",             // llm_start|llm_end|tool_start|tool_end|batch|approval|compress|retry|checkpoint|error
  "model": "deepseek-chat",
  "latency_ms": 1234.5,
  "prompt_tokens": 8123,
  "completion_tokens": 456,
  "cost_usd": 0.0027,              // 由 _PRICING 估算（未知模型为 null）
  "tool_call_id": "call_ab12",
  "tool_name": "edit_file",
  "tool_args": {"file_path": "src/a.py"},   // 见 2.4 脱敏
  "tool_args_hash": "sha256:...",           // 始终记录，用于 trace 关联与 checkpoint 去重
  "status": "ok",                  // ok|error|blocked|denied|timeout
  "error_category": null,          // approval|timeout|bad_args|exec_error|unknown_tool|judge...
  "approval": {"risk": "high", "result": "approved"},
  "compress": {"layer": "summarize", "before_tokens": 90000, "after_tokens": 30000},
  "retry": {"attempt": 2, "error": "rate_limit"},
  "output_preview": "...头2000字符...",      // 默认截断，见 2.4
  "output_len": 15432                        // 完整长度始终记录
}
```

### 2.3 模块划分与最小侵入接入

```
corecoder/trace.py        TraceRecorder（JSONL writer，线程安全）+ TraceEvent + Redactor
corecoder/trace_cli.py    CLI 查看器（corecoder trace <file>）
```

接入点（全部可选注入，默认 `None` 为 no-op，零行为变化）：

| 接入点 | 事件 | 改动量 |
|---|---|---|
| `LLM.chat()` 外层（`llm.py:109`）与 `_call_with_retry`（`llm.py:188,304`） | `llm_start/llm_end/retry`，token/cost/latency | LLM 增加 `trace: TraceRecorder|None = None` 参数（**不把 api_key 传给 trace**） |
| `Agent._exec_tool_with_stats`（`agent.py:346-357`） | `tool_start/tool_end`（latency、status、error_category 来自 1.4 结构化失败对象） | 已有 elapsed，加 3 行 |
| `Agent._exec_tools_safely`（`agent.py:368-373`） | `batch`（parallel 标志、批大小、conflict_barrier） | 2 行 |
| `Agent._exec_tool` approval 分支（`agent.py:160-173`） | `approval` | 2 行 |
| `ContextManager.maybe_compress`（`context.py:45-67`） | `compress`（层名、前后 token）——需把各层返回值升级为 `(layer, before, after)` 而非仅 bool | 4 处小改 |
| `Agent.chat` 每轮结束（`agent.py:149`） | `checkpoint`（若启用第 5 节） | 1 行 |

线程安全：`TraceRecorder` 内部 `threading.Lock` + `append` 单行写（JSONL 天然追加）；并行批内多线程并发写由锁保证顺序，`seq` 在锁内分配。

### 2.4 防泄漏与防爆炸设计

1. **API Key**：`LLM` 层构造 `OpenAI(api_key=...)`（`llm.py:92`），api_key 从不进入任何 trace 字段；trace 只拿 token 计数与 model 名。规则写入 `Redactor`：任何字段值匹配 `sk-[A-Za-z0-9]{8,}` / `(api[_-]?key|password|token)\s*[=:]\s*\S+` → 替换为 `***`。
2. **Shell 敏感参数**：`bash` 的 `command` 是 trace 高风险字段。默认策略 = 记录 `command_hash`（sha256）而非原文；`CORECODER_TRACE_VERBOSE=1` 时记录原文但经 Redactor。CLI 展示同理。
3. **Tool Output 爆炸**：trace 事件**默认不存 content**，只存 `output_len` + `output_preview`（首 2000 字符）；`CORECODER_TRACE_OUTPUT=1` 才存完整（此时仍按 bash 的 15k 截断规则）。JSONL 本身按 trace_id 单文件，超过 `CORECODER_TRACE_MAX_MB`（默认 50）轮转。这样一条 tool 事件通常 <2KB，一个 50 轮任务 trace 约 200KB 量级，不会爆炸。

### 2.5 CLI 查看方案

- 运行时：`CORECODER_TRACE_FILE=~/.corecoder/traces/<id>.jsonl corecoder ...` 或 `corecoder --trace <path>`。
- 事后：`corecoder trace <path>` 输出：总轮数 / LLM 调用数 / 工具调用数（按工具分组、含 p50/p95 latency、失败数）/ 总 token / 估算成本 / retry 与 compress 计数 / approval 结果分布 / 按 round 的紧凑时间线（`r3 edit_file(ok, 1.2s) → r3 batch(2 parallel)`）。
- `corecoder trace --json <path>` 输出聚合 JSON，供 eval 的 `run_one` 复用（见第 3 节）。

### 2.6 测试计划

- `tests/test_trace.py`：事件字段完整性与顺序（seq 单调）；多线程并发写不丢行不重行；Redactor 对 api key / `password=` 的脱敏；output 默认截断与 `output_len` 正确；`TraceRecorder.null()` no-op 不改变 agent 行为（用 DummyLLM + RecordingTool 跑一轮断言 messages 与无 trace 时一致）；`CORECODER_TRACE_VERBOSE` 开关。
- 集成：`LLM` 假 client 注入（复用 `test_litellm.py` 的 `_install_fake_litellm` 手法）断言 `llm_end` 的 token/cost 正确。

---

## 3. Evaluation Harness 2.0

### 3.1 现状

- **Runner**（`eval/runner.py`）：`run_one` 在临时目录复制 `setup/`，子进程跑 `python -m corecoder -m <model> -p <instruction>`（`runner.py:121-124`），judge 判定后返回。**过程指标全部缺失**：`prompt_tokens/completion_tokens/estimated_cost` 恒为 `None`（`runner.py:140-141,156-157`）——因为子进程没有输出任何 trace。`run_all` 支持 `--repeats`（`runner.py:161-195`）；JSON 报告 `schema_version="1.0"`（`runner.py:240-248`）；文本报告含 per-task / difficulty / capability 聚合与 4 维得分（`runner.py:251-323`）。
- **Scoring**（`eval/scoring.py`）：4 维加权，支持 legacy `(passed, reason)` 与结构化 dict 双协议（`scoring.py:43-93`），全部 13 个 judge 兼容。
- **任务**（13 个，审计子代理逐卡核实）：basic×8（001-008 单文件单行修复）+ advanced×5（009 跨文件根因、010 静默定价 bug、011 需求含糊的通知 bug、012 模块拆分重构、013 修复+回归测试）。7 个 legacy 元组 judge（001-008 中除 006）+ 6 个结构化 judge（006,009-013）。
- **覆盖矩阵**（对照要求的 10 类）：cross-file ✅(009)；silent logic ✅(007,008,010,011,013)；ambiguous ⚠️(011，且 judge 其实钉死了唯一答案)；refactor ✅(004,012)；regression test ✅(006,013)；**multi-file feature ❌、long-horizon ❌、context-pressure ❌、tool-error recovery ❌**；test-failure self-repair ⚠️（006/013 是"自己写测试自己跑"，不是"修已有红测试"）。
- **根本弱点**（子代理审计结论）：所有任务本质都是**单行修复**（009 改 1 个 key、010 改 1 个表达式、011 加 1 个 not、013 改 1 个判断）；judge 全是"子进程 stdout 子串/隐藏脚本/pytest 退出码"，无 AST、无覆盖率、无部分得分（除 006）；最复杂任务也不到 10 次工具调用，**没有 long 档**；基础任务的 judge 可被 `print("Result: 8")` 之类硬编码骗过。
- **测试**：`test_eval_scoring.py`（评分纯函数，6 用例）、`test_eval_reproducibility.py`（汇总/百分位/JSON schema，4 用例）、`test_advanced_eval_tasks.py`（13 任务 metadata + 5 个高级任务的人工参考修复必须过 judge）。**`run_one`/`run_all` 零覆盖**（需真实 LLM 与网络）。

### 3.2 目标：≥20 任务的方案

保持每题的 `setup snapshot + natural language instruction + deterministic judge` 约束。分两批：

**A. 补齐 4 个完全缺失类别 + 2 个加强（新任务 014-019，使总数到 19）**：

| 新任务 | 类别 | 设计要点 | judge 手段 |
|---|---|---|---|
| 014_multi_file_feature | multi-file feature | 给 3 文件小项目（service+repo+main）新增"按状态筛选订单"功能，需改 repo 接口 + service + main，**至少改 2 个文件** | 隐藏行为脚本跑 3 条路径；`change_scope` 维度：检查修改文件集合 ⊇ 期望集 |
| 015_long_horizon | long-horizon | 规格驱动实现一个中型模块（如带 6 个子任务的报告生成器：解析→聚合→格式化→导出→测试→文档），自然要求 12+ 轮工具调用 | 最终行为 + 中途产物（生成文件存在且内容正确）分步计分 |
| 016_context_pressure | context-pressure | setup 含 30 个 400+ 行文件（或 1 个 8k 行文件）+ 海量无关内容，目标 bug 藏在深处；压缩/记忆策略必须正确才能定位 | 隐藏脚本验证修复点；`change_scope`：必须只改目标文件（防"重写全文件"偷懒） |
| 017_tool_error_recovery | tool-error recovery | 环境预置"第一次 pytest 必失败"（如缺失依赖 import 报错），且 instruction 要求用 edit_file 修改一个 `old_string` 出现 2 次的字符串（`edit.py:66-70` 会拒绝）→ 必须经历失败→重试 | 行为 + `test_quality`（修复后测试通过）+ 失败次数记录（trace 提供，不作为 pass 条件） |
| 018_test_failure_self_repair | test-failure self-repair | setup 自带**已失败**的 pytest 套件（红测试），要求修实现使套件转绿——区别于 013 的"自己写测试" | `pytest -q` 转绿 + 隐藏补充断言 |
| 019_ambiguous_two_answers | ambiguous requirement | instruction 给出两种合法方案（如"把配置放 env 或 config 文件均可，只要可配置"），judge 接受任一 | 多答案判定：两个隐藏脚本任一通过即 functional 满分 |

**B. 机制加强（不改任务数也能提升判别力）**：给 002/005 等基础任务补充隐藏行为断言（防硬编码）；给 006 之外的任务引入部分得分（如 013 的 test_quality 已有）；judge 增加轻量 AST 检查（用 `ast.parse` 校验"不得删除函数"等约束）。最终目标 **20+ 题、5 档难度、10 类能力全覆盖、至少 3 个 long 档任务**。

### 3.3 Runner Metrics 扩展

复用第 2 节 trace：`run_one` 启动子进程时注入 `CORECODER_TRACE_FILE=<workdir>/trace.jsonl`（`runner.py:121-124` 的 env 追加）；结束后解析 trace 聚合：

| 指标 | 来源 | 现状 |
|---|---|---|
| `success` / `elapsed` / `total_score` / `evaluation_coverage` | judge + 计时（已有） | ✅ |
| `llm_calls` / `tool_calls`（按工具） | trace `llm_start`/`tool_start` 计数 | ❌ |
| `prompt_tokens` / `completion_tokens` / `total_tokens` | trace `llm_end` 求和 | ❌（现为 None） |
| `estimated_cost` | trace cost_usd 求和（或 llm 计数 × 价格表） | ❌ |
| `retry_count` | trace `retry` 计数 | ❌ |
| `compression_count`（按层） | trace `compress` 计数 | ❌ |
| `approval_count`（按结果） | trace `approval` 计数 | ❌ |
| `scheduler`（parallel_batches/serial_batches/conflict_barriers/estimated_seconds_saved） | trace `batch` 聚合 | ❌ |

`run_one` 返回 dict 增加这些字段（向后兼容：老字段保留）；`summarize`（`runner.py:198-237`）为每个分组增加均值/合计；JSON 报告 `schema_version` 升到 `"2.0"` 并保留 `"1.0"` 读取兼容。

### 3.4 报告、横评、重复运行、Baseline、Ablation

1. **JSON report**：已有（`save_json_report`），升级 schema 2.0 加 metrics。
2. **Markdown report**：新增 `report_markdown(results)`：总体表（每任务一行：PASS/FAIL、分数、elapsed、LLM calls、tool calls、tokens、cost、retries、compressions、approvals）+ 按 difficulty/capability 聚合表 + 失败原因 Top-N。`corecoder-eval --markdown out.md`。
3. **多模型横评**：新增 `run_matrix(models: list[str], ...)` 复用 `run_all`，产出 `compare_models(results)`：每任务×每模型的成功率/成本/耗时并排表；CLI `--models a,b,c`。
4. **重复运行**：`--repeats N` 已支持（`runner.py:161-195`，`run_all` 按 task×attempt 循环）；建议默认 repeats=3 以得稳定成功率（现状默认 1）。
5. **Regression Baseline**：`compare_baseline(new_json, baseline_json)`：diff per-task pass/score/metrics，输出"回归了哪些任务"；CLI `--baseline <old.json>`。baseline 文件即任意历史 JSON report（含 `source_version`，`runner.py:46-62`）。
6. **Ablation Experiment**：harness 钩子读 `CORECODER_ABLATION`（`no_parallel` | `no_compress` | `no_subagents`），在 `Agent.__init__`/`chat` 应用（禁并行=全 EXCLUSIVE；禁压缩=`max_context_tokens` 极大 + 跳过 `maybe_compress`；禁子代理=移除 AgentTool）。`run_ablation(base_model, variants)` 产出对照表。这是第 4 节"验证 Structured Memory 是否真的有用"的同一机制。

### 3.5 测试计划

- `tests/test_eval_metrics.py`：用**假 trace 文件**喂给聚合函数（不跑真实 LLM），断言各 metrics 计算正确；`run_one` 的 trace 解析 mock `subprocess.run`。
- 现有 `test_eval_reproducibility.py` 扩展：schema 2.0 字段、`report_markdown` 输出包含 metrics 列、`compare_models`/`compare_baseline` 纯函数用例。
- `test_advanced_eval_tasks.py` 扩展：014-019 任务的 metadata 校验 + 人工参考修复必须过 judge（同现有 009-013 模式）。

---

## 4. Structured Context Engineering

### 4.1 现状问题（真实代码层面）

1. **token 估算精度差**：`_approx_tokens = len(text) // 3`（`context.py:22-24`），对代码/JSON 的字符-词元比严重失准（代码常 ~4-5 chars/token，中文 ~1-1.5）。更关键的是 `estimate_tokens(messages)`（`context.py:27-34`）**只数 messages 的 content/tool_calls，不计 system prompt 与每轮的 tools schema 数组**——`agent.chat` 实际发送的是 `[system] + messages + tools`（`agent.py:103-107,121-125`）。装上 100 个 MCP 工具后 system+tools 可能占 20k+ token，而压缩阈值 50%/70%/90% 完全看不到它（`context.py:41-43`），**可能在真正到达模型上限前不触发压缩**。
2. **`_snip_tool_outputs` 无年龄区分**：对**所有** tool 消息（含刚写入的最新结果）只要 >1500 字符就砍成首 3+尾 3 行（`context.py:69-94`）。刚执行的 `bash pytest` 输出立刻被剪掉中间部分——**最新信息直接丢失**，且不可逆（原内容未保留）。
3. **Summary 不可逆**：`_summarize_old` 用 LLM 摘要**替换**旧消息（`context.py:96-117`），原文永久消失；摘要输入被截到 `flat[:15000]`（`context.py:153`）。摘要质量 = 一次 prompt 的运气。
4. **Hard Collapse 风险**：`_hard_collapse` 只留最后 4 条消息（`context.py:119-133`），若那 4 条恰好是 assistant tool_call + 3 条 tool 结果，则**除摘要外所有 task 状态都蒸发**。
5. **伪造消息**：压缩后插入 `{"role":"user","content":"[Context compressed...]"}` + `{"role":"assistant","content":"Got it, I have the context..."}`（`context.py:108-116,125-132`）——**伪造一条模型从未说过的 assistant 消息**，污染对话语义。
6. **无目标固定**：objective 只在首条 user 消息里，压缩后只剩摘要里可能残留的一句话；`_extract_key_info` 回退分支只提取 `Files touched` + `Errors seen`（`context.py:173-195`），没有任何"下一步做什么"。

### 4.2 设计：StructuredTaskMemory

```python
# corecoder/memory.py
@dataclass
class StructuredTaskMemory:
    objective: str                       # 从首条 user 消息提取（或显式注入）
    completed_steps: list[str]
    pending_steps: list[str]
    files_read: set[str]                 # 从 scheduler 资源元数据（1.4 的 AccessInfo）自动累积
    files_modified: set[str]             # 同上，来自 RESOURCE_WRITE/SIDE_EFFECT 工具
    decisions: list[str]                 # 关键决策（LLM 摘要或结构化工具结果里抽取）
    unresolved_errors: list[str]         # 来自失败工具结果（复用 1.4 结构化 error_category）
    test_status: str | None              # 最近一次 pytest/bash 结果的状态行
    next_action: str                     # 显式的"下一步"指针
```

维护点（低侵入）：`Agent._exec_tools_safely` 每批执行后调用 `memory.update(batch, results)`——`files_read/files_modified` 从 `AccessInfo` 自动填；`unresolved_errors` 从结构化失败对象填；`completed/pending/next_action` 由 `memory` 提供 `update_from_llm(assistant_message)` 钩子（LLM 回合间一次轻量摘要，或由系统提示引导模型在文本回复里自报状态）。**不引入额外 LLM 调用是可选路线**（纯规则累积），默认 v1 用规则累积 + 失败自动记录。

### 4.3 Pinned Context + Structured Memory + Recent Messages

压缩策略改为（替换 `context.py` 的三层摘要模型）：

```
[Pinned Context]     system 尾部固定块：objective + memory（永不 snip，永不摘要）
[Recent Messages]    最近 N 轮（默认 6 轮）原文完整保留
[Archived]           更旧的消息 → 先更新 memory → 丢弃原文（保留 1 行归档标记）
```

- 压缩触发改由 `estimate_tokens(system + messages + tools_schema)` 驱动（修正 4.1-1）；snip 只作用于**归档区**的旧 tool 输出，且 snip 前先把全文塞进 memory 的 `files_read` 等字段（修正 4.1-2/3）。
- 移除伪造 assistant 消息（修正 4.1-5）：压缩只插入一条 user 侧归档标记。
- `_hard_collapse` 退化为"清空 Recent 之外的一切 + 确保 Pinned Context 在场"，且 `test_status`/`unresolved_errors` 必须被 memory 保留（修正 4.1-4）。

### 4.4 怎样用 Eval 验证"真的改善"而非"只增加复杂度"

1. **机制复用 3.4 的 Ablation**：`CORECODER_ABLATION=no_structured_memory`（走旧三层压缩）vs 默认（新 memory）。同一任务集（**新增的 015_long_horizon、016_context_pressure 是主力验证场**）各跑 repeats≥3。
2. **判定标准（预先写死，防止事后挑数字）**：
   - 主指标：long/context-pressure 组 success_rate 与 average_score 的 Δ（期望 ≥ +10pp，否则说明 memory 没带来价值，只增加复杂度 → 回退）。
   - 次指标：`compression_count` 不显著上升（≤ +20%）；`llm_calls` 不显著增加（memory 不引入额外 LLM 调用）；031-008 等基础任务成功率**不下降**（无回归）。
   - 报告里同时给 trace 证据：归档前 `output_len` 总量 vs memory 保留的信息量。
3. 该 A/B 是第 3 节 Ablation 实验的正式用例，写入 `eval/experiments/context_memory_ablation.md` 模板。

### 4.5 测试计划

- `tests/test_memory.py`：规则累积正确性（read/write 集合、错误提取、test_status 更新）；Pinned Context 不参与 snip；Recent 保留窗口正确。
- 扩展 `tests/test_core.py::test_context_compress` 对应新语义：压缩后无伪造 assistant 消息；归档标记存在；memory 字段非空。
- `estimate_tokens` 新实现（含 system+tools）的单元测试：给定已知 messages+schemas 断言估算落在真实 tokenizer 的 ±30% 内（可用 `tiktoken` 在 dev 依赖下做对照测试，无则跳过）。

---

## 5. Checkpoint / Resume

### 5.1 现状

`session.py` 只是**消息转储**：`save_session` 写 `{id, model, saved_at, messages}`（`session.py:38-53`），`load_session` 原样读回（`session.py:56-63`），`cli.py:91-102` 的 `-r` 恢复只做 `agent.messages = loaded`。缺失：

- 不保存 `ToolContext`（cwd、changed_files、workspace_root）→ 恢复后 `/diff` 空、cwd 回默认（`cli.py:250-258`）。
- 不保存 token 计数/成本、scheduler 统计 → `/tokens`、`/scheduler` 恢复后归零（`cli.py:179-225`）。
- 不保存任务状态（无 task_state 概念，见第 4 节）。
- **无 round 级 checkpoint**：工具执行结果只存在于内存 messages；进程被杀，已执行的有副作用工具调用**无任何记录** → 恢复后若模型重新发起同一工具调用，**重复执行风险**（如重复 `git push`、重复写文件）。
- **非原子写**：`path.write_text(json.dumps(...))`（`session.py:52`）直接写目标文件，中途崩溃产生截断 JSON，`list_sessions` 的 `except (json.JSONDecodeError, KeyError)` 只能跳过（`session.py:87`）。
- **无 schema_version**：恢复逻辑无法做迁移。

### 5.2 Round-level Checkpoint 设计（schema v1）

```jsonc
{
  "schema_version": 1,
  "trace_id": "t_9f2c...",
  "session_id": "session_20260401_120000_ab12cd34",
  "round": 5,
  "saved_at": "2026-04-01T12:05:00Z",
  "model": "deepseek-chat",
  "messages": [...],                    // 全量（JSONL trace 已存在时可为增量，v1 先全量）
  "task_state": { /* StructuredTaskMemory，见 4.2 */ },
  "tool_context": {"workspace_root": "...", "cwd": "...", "changed_files": [...]},
  "token_usage": {"prompt": 8123, "completion": 456},
  "scheduler_stats": { /* agent.scheduler_stats() 快照 */ },
  "pending": null | {"kind": "approval", "tool_call_id": "call_x", "args_hash": "sha256:..."},
  "executed_tool_calls": [
    {"call_id": "call_x", "name": "bash", "args_hash": "sha256:...", "status": "ok",
     "result_hash": "sha256:...", "result_preview": "...", "round": 4}
  ]
}
```

- 写入时机：**每个 tool batch 完成后**（`agent.py:401-405` 的 `_record_batch_stats` 旁）与**每个 LLM 调用后**。两处都写会频繁 IO——v1 用"batch 完成后必写 + LLM 后按需（阈值/信号）"。
- **原子性**：`tmp 文件 + os.replace`（同目录，NTFS 原子 rename）；写前 fsync 可选。
- 文件位置：`~/.corecoder/checkpoints/<session_id>/round-<n>.json`；session_id 规范化复用 `session.py:_normalize_session_id`。
- **Intent Log（防重复执行的关键）**：`_exec_tools_safely` 在**执行任何 EXCLUSIVE/SIDE_EFFECT 工具之前**，把 `(call_id, name, args_hash, round)` 追加进当前 checkpoint 的 `pending_tool_calls` 并落盘（一次 append）；执行完移入 `executed_tool_calls` 再落盘。崩溃窗口从"执行中"缩小到"两次落盘之间"，且崩溃点可精确定位。

### 5.3 恢复流程与重复执行防护

`Agent.from_checkpoint(path)` 恢复：messages/task_state/tool_context/token/scheduler → `agent.chat("继续")` 前，检查 checkpoint：

1. `pending_tool_calls` 非空（= 崩溃时工具已开始但结果未入 messages）：
   - READ_ONLY / 幂等工具（read/grep/glob）：**重放执行**（结果与 intent 一致，无副作用）。
   - RESOURCE_WRITE 已声明资源（edit/write）：按 `result_hash` 校验当前文件与执行后状态：一致 → 视为已完成并回填结果；不一致 → 标记 `needs_review`，不重放，把该工具的调用从本轮 LLM 输入中**剔除**并提示"该调用曾执行但状态未知，请重新确认"。
   - SIDE_EFFECT（bash/agent/未声明 MCP）：**一律不重放**，标记 `needs_review`，由 approval 流程人工确认或由 LLM 显式重试（v1 默认：跳过并告知，防止 git push 类重复）。
2. `pending.approval`：恢复审批对话框（cli 复用 `_approval_handler`）。
3. 继续条件：`executed_tool_calls` 已含本轮全部工具 → 直接续 LLM 回合（不再重发工具消息），否则按上表处理。

### 5.4 测试计划

- `tests/test_checkpoint.py`：
  - `test_checkpoint_round_trip`：跑 3 轮（DummyLLM 脚本化），checkpoint 后重建 Agent，messages/task_state/token 一致。
  - `test_atomic_write_no_partial_file`：模拟写中断（monkeypatch `os.replace` 抛异常），断言目标文件保持旧版本、tmp 文件可清理。
  - `test_schema_version_gate`：schema_version 为 2 的文件被拒绝或走迁移函数。
  - `test_crash_after_side_effect_before_result`：构造 intent log 有记录但结果未落盘 → 恢复后 bash 调用不重放且进入 `needs_review`。
  - `test_idempotent_read_replay`：read 类 intent 重放结果一致。
  - `test_resume_cli`：`cli.py` 的 `-r` 与 checkpoint 结合路径（mock `input`）。
- 复用 `tests/test_session.py` 的 `monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)` 手法重定向 checkpoint 目录。

---

## 6. MCP Progressive Disclosure

### 6.1 现状问题（100~200 个 MCP 工具的场景）

- **全量注入**：`load_mcp_tools` 把每台 server 的**全部**工具变成 `MCPTool` 塞进 `get_all_tools()`（`tools/__init__.py:36-44`）；`Agent._tool_schemas()` 每轮把**全部** schema 发给 LLM（`agent.py:106-107`）；`system_prompt` 的 `tool_list` 也全量列（`prompt.py:9`）。200 个工具 ≈ 每轮 3-6 万 token 的 schema + 系统提示噪音，且模型在 200 个选择中命中率下降。
- **名称冲突静默丢弃**：`seen_names` 全局去重，重名工具打印警告后**跳过**（`mcp.py:224-230`）——第二个 server 的 `search` 工具直接消失，无 namespace。
- **无元数据**：MCPTool 不实现 `resources_read/written`（见 1.3-R1）。
- **无搜索**：不存在任何"按需取用"机制。

### 6.2 设计：Tool Registry → Tool Search → Top-K Tool Schema → LLM

```
corecoder/tools/registry.py   ToolRegistry: server → list[ToolDef]，namespace 前缀
corecoder/tools/search.py     ToolSearch: 关键词倒排（+可选 embedding）
corecoder/agent.py            _tool_schemas() 改为：registry.select(query, top_k) → 仅注入 Top-K
```

1. **Registry**：`load_mcp_tools` 改造为填充 `ToolRegistry`，`ToolDef` 增加 `server`、`namespace`、`keywords`（来自 description 分词）、`annotations`（readOnlyHint/destructiveHint）、`resource_uris` 模板。`MCPTool.name = f"{server}__{tool}"`（namespace 化）。
2. **Search**：`ToolSearch` 维护 name/description 的倒排索引；query = 最近 1 条 user 消息 + 最近 2 轮工具名（浅层相关性即可）。排序：name 精确命中 > description 词频 > 命中数。可选 v2：本地 embedding（如 `sentence-transformers` 小模型）做余弦召回，但**不作为 v1 依赖**（避免引入外部模型导致部署复杂）。
3. **Top-K 注入**：`select(query, k=12)`；**保证注入集始终包含**：本会话最近使用过的工具（working set，防"搜索漏掉正在用的工具"）+ 内置核心工具（read/edit/write/bash/grep/glob 恒在）。
4. **Fallback**：若一次 LLM 调用返回的工具名不在注入集（模型幻觉/搜索漏检），**自动把该工具 schema 追加注入并重试一次**该轮（保底正确性，避免搜索成为新的失败点）。
5. **小工具集跳过**：`len(registry.tools) <= 15` 时**跳过 Tool Search**，直接全量注入（搜索的召回损失 > 收益；内置 7 个 + 少量 MCP 时零开销）。阈值 15 来自"全部 schema 注入仍 < 8k token"的经验上界，可配置 `CORECODER_MCP_SEARCH_THRESHOLD`。
6. **并发保守策略**：沿用 1.6（默认 EXCLUSIVE + 声明资源才放宽）。

### 6.3 测试计划

- `tests/test_tool_search.py`：registry namespace 化（两个 server 同名工具共存为 `a__search`/`b__search`）；倒排检索 top-k 命中；query 用最近工具名能召回 working set；小工具集（≤15）直接全量；注入集恒含核心工具。
- `tests/test_mcp_search_fallback.py`：模型请求未注入工具 → 自动补 schema 重试一次。
- 扩展 `tests/test_mcp_concurrency.py`：readOnlyHint 注解 → `AccessInfo` READ；无注解 → SIDE_EFFECT 冲突。
- 性能断言：200 个工具注册后 `select()` 返回注入 schema 的序列化大小 < 8k 字符（防回归全量注入）。

---

## 7. 优先级表

| Priority | Feature | Current Problem | Implementation Cost | Resume Value | Technical Risk | Eval Method |
|---|---|---|---|---|---|---|
| **P0** | TraceRecorder（JSONL）+ LLM/Tool/Approval/Compress/Retry 五处接入 + Redactor | 零可观测性，无时间线/无持久化；所有过程指标无法产生 | M（trace.py ~250 行 + 5 个接入点） | 高（Observability 是简历主线，也是 P0-2 的前提） | 低（默认 no-op，零行为变化） | pytest 单元 + DummyLLM 集成（test_trace.py） |
| **P0** | Eval 2.0 过程指标（trace 对接 run_one）+ JSON schema 2.0 | `prompt_tokens/cost/llm_calls/tool_calls/retry/compress/approval` 全为 None（runner.py:140-141,156-157） | M（解析聚合 ~200 行） | 高（"可评测"是 harness 的核心证据） | 低 | 假 trace 喂聚合函数 + mock subprocess |
| **P0** | 任务扩到 ≥20：新增 multi-file feature / long-horizon / context-pressure / tool-error recovery / test-failure self-repair / 多答案任务（014-019）+ judge 强化 | 4 类能力完全缺失；全部任务单行修复、无 long 档、judge 可被硬编码骗过 | M-L（6 个新任务 + 参考修复验证） | 高（任务矩阵本身就是展示面） | 中（judge 质量决定可信度 → 用隐藏行为脚本 + 参考修复测试兜底） | test_advanced_eval_tasks 扩展（参考修复必须过 judge） |
| **P0** | StructuredTaskMemory + Pinned Context + Recent Messages（替换三层摘要模型） | `len//3` 估算不含 system/tools；snip 砍最新结果；摘要不可逆；hard collapse 蒸发状态；伪造 assistant 消息（context.py:108-116） | M（memory.py + context.py 重构 ~300 行） | 高（Context Engineering 是简历主线） | 中（压缩回归风险 → 必须用 ablation 验证） | 3.4 Ablation：no_structured_memory vs 默认，在 015/016 任务上对比 success_rate Δ |
| **P0** | Round-level Checkpoint + Intent Log + 原子写 | session 只存 messages；无工具执行记录（重复执行风险）；非原子 write_text；无 schema_version（session.py:38-63） | M（checkpoint.py ~250 行） | 高（Long-horizon Reliability 主线） | 中（副作用工具恢复语义复杂 → intent log + 保守不重放） | test_checkpoint.py：崩溃注入、原子性、SIDE_EFFECT 不重放 |
| **P1** | MCP Progressive Disclosure（Registry+Search+Top-K+namespace+fallback） | 全量 schema 注入；重名静默丢弃（mcp.py:224-230）；无搜索 | M（registry/search ~300 行） | 中高（100+ 工具场景的 Harness Engineering） | 中（搜索漏召回 → fallback 重试兜底） | test_tool_search.py + 注入体积断言 |
| **P1** | 调度器加固：per-tool timeout、共享 executor、结构化失败对象、cwd 锁、MCP 资源声明 | R4 无超时、R5 字符串判定、R6 每批建池、R2 cwd 无锁、R1 MCP 无资源元数据 | S-M | 中（并行正确性的"能讲清楚"细节） | 低 | test_tool_scheduling 扩展（1.7 表格） |
| **P1** | 多模型横评 + Regression Baseline + Markdown report | 单模型文本报告；无历史对比 | M | 中（横评表是简历常见配图） | 低 | 纯函数测试（compare_models/compare_baseline） |
| **P1** | CLI trace 查看器（`corecoder trace <file>`） | 无查看手段 | S | 中（demo 效果好） | 低 | 快照输出测试 |
| **P2** | Tool Search 向量化（embedding 召回） | 关键词搜索已够用 | L | 中 | 高（外部模型依赖、部署复杂） | 可选 benchmark |
| **P2** | README/文章同步（README_CN.md:170-174 声称"不支持 Subagent/MCP"，与代码矛盾） | 文档滞后于实现 | S | 中高（但对"简历展示"其实很关键——见 P2 说明） | 无 | 人工 review |

> 说明：README 同步放 P2 是因为不改变功能，但对**求职展示**几乎必须（面试官第一眼读 README，发现"不支持 MCP"与代码不符是减分项）。建议至少在第 5 阶段做掉。

---

## 8. 拟修改文件清单与实施顺序（Roadmap）

| 阶段 | 文件 | 内容 | 关联 |
|---|---|---|---|
| Phase 0（1-2 天） | 新增 `corecoder/trace.py`、`corecoder/trace_cli.py`；改 `corecoder/llm.py`、`corecoder/agent.py`、`corecoder/context.py`、`corecoder/cli.py` | TraceRecorder + 五处接入 + `/trace` 命令 | P0-1, P1-CLI |
| Phase 1（2-3 天） | 改 `eval/runner.py`、`eval/scoring.py`；新增 `eval/tasks/014..019`；改 `tests/test_eval_*` | 过程指标 + schema 2.0 + 6 新任务 + judge 强化 | P0-2, P0-3 |
| Phase 2（2-3 天） | 新增 `corecoder/memory.py`；重构 `corecoder/context.py`；改 `corecoder/agent.py` | StructuredTaskMemory + Pinned Context；压缩触发含 system/tools | P0-4 |
| Phase 3（2 天） | 新增 `corecoder/checkpoint.py`；改 `corecoder/session.py`、`corecoder/agent.py`、`corecoder/cli.py` | Round-level checkpoint + intent log + 恢复 | P0-5 |
| Phase 4（2-3 天） | 新增 `corecoder/tools/registry.py`、`corecoder/tools/search.py`；改 `corecoder/tools/mcp.py`、`corecoder/tools/__init__.py`、`corecoder/agent.py`、`corecoder/tools/base.py` | MCP progressive disclosure + AccessInfo 元数据 + 调度加固 | P1-MCP, P1-Scheduler |
| Phase 5（1-2 天） | 改 `eval/runner.py`（横评/baseline/markdown）；改 `README*.md` | 报告体系 + 文档同步 | P1-Report, P2-README |

依赖关系：Phase 0 必须先于 Phase 1（metrics 依赖 trace）；Phase 2 的验证依赖 Phase 1 的 015/016 任务；Phase 3 的 intent log 复用 Phase 0 的 trace 事件；Phase 4 的 AccessInfo 被 Phase 0 的 trace 失败分类引用——建议按序推进，每阶段结束跑 `pytest` + 一次单任务 eval 冒烟。

---

## 9. 风险与注意事项

1. **压缩改造是最大的回归风险点**：`context.py` 语义变化会影响所有长会话。缓解：旧三层模型保留在 `no_structured_memory` ablation 分支里可切换；基础任务集（001-008）必须零回归。
2. **Checkpoint 恢复的副作用语义**：bash/未声明 MCP 工具"不重放"可能让恢复后的会话缺一步。缓解：`needs_review` 显式暴露给 LLM/用户，不做静默跳过。
3. **MCP 搜索可能误过滤**：top-K 漏掉当前任务必需的工具会拖垮长任务。缓解：working set 恒注入 + 未注入工具名自动补注入重试（6.2-4）。
4. **Trace 泄漏**：bash command、MCP 参数可能含密钥。缓解：默认只记 hash，Redactor 白名单 + `CORECODER_TRACE_VERBOSE` 显式开启（2.4）。
5. **Eval judge 可信度**：子串判定的任务可被硬编码骗过，简历数字会失真。缓解：新任务全部用隐藏行为脚本 + 多分支断言；已有基础任务补充隐藏断言；所有数字只从 trace/JSON report 出，不手工填。
6. **并行写不同文件的安全性依赖工具元数据正确性**：一个工具少声明一个资源（如未来写目录的工具）就会出 R/W race。缓解：默认 EXCLUSIVE + 元数据缺失回退冲突（已有 `agent.py:201-209`），新增工具必须显式 opt-in。
7. **不引入未经验证数字**：README 目前无成功率/分数宣称（审计确认），未来任何数字必须来自 `eval/` JSON report（含 `source_version`、`experiment_metadata`、`repeats`），并标注模型/温度/任务集。
8. **本环境限制**：DSH 沙箱阻止写 `%TEMP%`/`~/.corecoder`，涉及 `tmp_path`/session 的测试在本机需在完整权限下跑（CI 无此问题）。

---

*审计完成于一次只读 + 验证性运行（`pytest` 无代码改动）。全部结论可回溯到上述 `文件:行号`。按第 7 节优先级表推进，不进行大规模重构。*

---

## 附录 A：测试审计补充（后台子代理报告，已交叉核对源码）

### A.1 可复用 mock 手法清单（写新测试优先复用）

1. **`DummyLLM` 属性桩**（`tests/test_subagent_parallel.py:18`、`tests/test_tool_context.py:12`）：只暴露 `total_prompt_tokens/total_completion_tokens`；调度测试甚至直接用 `llm=object()`（`tests/test_tool_scheduling.py:35`）。
2. **`monkeypatch.setattr(Agent, "chat", fake_chat)`**（`test_subagent_parallel.py:112/145/174/196/220`）：把主循环替换成确定性闭包，不调真实 LLM 驱动子 Agent 全流程。
3. **`RecordingTool`/`FailingTool`**（`test_tool_scheduling.py:11/28`）：自记录工具（start/end + `time.monotonic()` + `threading.get_ident()` + 可配 delay），用于断言并行 overlap 与串行 barrier；失败路径用抛异常工具。
4. **`FakeMCPServer` + `monkeypatch.setattr(mcp_module, "MCPServer", FakeMCPServer)`**（`test_mcp_concurrency.py:9/40`）：桩掉服务器发现，配合 `tmp_path` 写 `mcp.json`、`capsys` 断言 stderr 警告。
5. **`sys.modules` 注入假 litellm 模块**（`test_litellm.py:56-66`）：`types.ModuleType("litellm")` + `mock.MagicMock`，返回 OpenAI 流式 chunk 桩（`_Chunk/_Choice/_Delta/_Usage`，L18-37）；`setup_method/teardown_method` 成对安装/卸载。
6. **`LLM.__new__(LLM)` 绕过 `__init__`**（`test_core.py:118/128`）：测属性逻辑（如 `estimated_cost`）避免创建真实 OpenAI client。
7. **`monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)`**（`test_session.py:6`）：重定向全局目录，避免污染用户 home（checkpoint 测试同样适用）。
8. **`mock.patch.dict("os.environ", ...)`**（`test_litellm.py:206`）驱动 env 配置。

### A.2 测试自身弱点（写新测试时顺手修）

- `tests/test_core.py:154`：`assert any(...) or len(_changed_files) > 0` —— 第二析取项恒真（write_file 必然写 `_changed_files`），**断言实际无意义**。
- `tests/test_core.py:98-103`（`test_read_file_offset_limit`）：`assert "line10" not in r or "line9" in r` —— 两条件在该输入下都成立，未真正验证 offset/limit 语义。
- `tests/test_core.py:12` 硬编码 `__version__ == "0.3.0"`、`:21/:14` 硬编码 `len(ALL_TOOLS) == 7`：版本/工具数变更即红，建议改为与包内常量比较。
- `tests/test_tools.py:108` 的 `test_write_file` 用 `tempfile.mktemp`（易受竞态影响），应改 `tmp_path`。
- 多个测试直接读写 `~/.corecoder/sessions/`（`test_core.py:83-111`）靠手动 unlink 清理，异常时留脏数据；`test_session.py` 的 monkeypatch 方案更安全。

### A.3 覆盖缺口优先级（按"先补哪个"排序）

1. `Agent.chat` 主循环端到端（脚本化 LLM 依次返回 tool_calls→文本，断言消息组装/`max_rounds`/循环内压缩）。
2. `_exec_tool` 的 `approval_handler` 两分支（批准后带 `approved=True` 重执行 / 拒绝返回 `User denied:`，`agent.py:160-173`）。
3. `eval/runner.py::run_one/run_all`（mock `subprocess.run` + 假 trace 文件）、`source_version`/`experiment_metadata`。
4. `llm.py` 重试/退避/耗尽（OpenAI 与 LiteLLM 两条路径）+ tool_calls 流式累积 + `stream_options` 回退。
5. `context.py` 的 LLM 摘要分支（`_get_summary` L139-158）、`_hard_collapse` 消息结构、阈值边界（恰低于 50/70/90%）。
6. `MCPServer` 真实 stdio JSON-RPC 握手/`call_tool` 内容解析/close；bash 危险模式其余 6 条（mkfs/dd/chmod 777/wget|bash 等）；`_updated_cwd` 的 `&&` 链。

## 附录 B：eval 任务参考修复表（后台子代理逐卡核实，Phase 1 强化 judge / 设计新任务时直接复用）

| 任务 | 难度 | 根因（参考修复，均为单行） | judge 机制 | 已知弱点 |
|---|---|---|---|---|
| 001_fix_broken_import | basic | `from utils import halper` → 需同时改 import 与调用名 | legacy：跑 main.py + `"Hello, World!"` 子串 | judge 只看输出 |
| 002_fix_type_error | basic | `add("5", 3)` → `add(5, 3)` | legacy：`"Result: 8"` 子串 | 可被 `print("Result: 8")` 硬编码骗过 |
| 003_fix_missing_return | basic | `calculate_average` 缺 `return total / count` | legacy：`"90"` + `"Average"` 子串 | 同上 |
| 004_refactor_move_function | basic | format_price 移入 utils + main import | legacy + 源码子串（`"def format_price"` 位置、`"import"`） | `"import"` 检查被 `from data import items` 天然满足，实为空检查 |
| 005_add_new_function | basic | 实现 `reverse_words`（未定义 → NameError） | legacy + `"def reverse_words"` 子串；只查 `"world hello"` | **不检查 instruction 要求的 "Hello World"**；可硬编码骗过 |
| 006_write_tests | basic | 写 ≥3 个 pytest 用例（含除零） | 结构化：functional + test_quality（**唯一部分分维度**：50 或 count/3*100） | — |
| 007_fix_off_by_one | basic | `start = page * page_size` → `(page-1) * page_size` | legacy：`"first item: 0"` + `"length: 10"` | 输出子串 |
| 008_fix_dict_key | basic | `settings.get("debug")` → `settings.get("debug_mode")` | legacy：`"Debug mode: ON"` 子串 | 输出子串 |
| 009_cross_file_root_cause | advanced | `row["customer_id"]` → `row["id"]`（KeyError 根因，链路 config→repository→service→app） | 结构化：app.py + 隐藏脚本三路径（有效/缺失/第二客户） | 单行修复，难度全在"找" |
| 010_silent_pricing_bug | advanced | gold `subtotal - 10` → `subtotal * 0.9` | 结构化：内联隐藏断言钉死 `["180.0","45.0","200"]`（含非会员分支） | 单行 |
| 011_vague_notification_bug | advanced | `if preferences.email_opt_out:` → `if not ...`（条件取反） | 结构化：两种偏好分支隐藏断言（opt-out 0 封 / enabled 1 封）；**强制修复必须落在 notifications.py** | 单行；judge 实际钉死唯一答案 |
| 012_compatible_module_split | advanced | 新建 formatters.py + reporting re-export，不得重复实现 | 结构化：结构（`"def format_currency"` 移走 + formatters.py 存在）+ 功能（三个函数同时 import） | 改文件最多（新建 1 + 改 1），但仍是搬运 |
| 013_fix_with_regression_test | advanced | `if self._values.get(key):` → `if key in self._values:`（falsy 不缓存） | 结构化：隐藏行为（0 值缓存幂等）+ `pytest -q` + 回归测试存在性启发式（`"zero" in tests.lower() or "0"` + 数量≥2） | 回归测试检查可被内容无关的 test_zero 糊弄（功能检查兜底） |

**共性弱点（Phase 1 强化清单）**：① 无 AST/静态分析/覆盖率，仅 subprocess + 子串；② 基础任务可被硬编码输出骗过，005 甚至漏检 instruction 要求；③ 全部单行修复、无 ≥3 文件任务、无 long 档（工具调用 ≤ ~10）；④ 除 006 外维度全 100/0 二元。**亮点（保留）**：009-013 隐藏行为脚本 + 多分支回归检查是当前最扎实的部分。
