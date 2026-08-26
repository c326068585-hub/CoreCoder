# CoreCoder Architecture

> 本文档给出各子系统的**真实调用链**（以当前代码为准，HEAD `06be19e`）。
> 面向想理解实现细节的读者；README 是概览，本文是细节。

## 1. Agent Loop

```
Agent.chat(user_input)                          corecoder/agent.py
  ├─ self.task_objective = user_input           （Progressive 模式的 initial retrieval query 来源）
  ├─ _initial_retrieval()                       （仅 progressive；从 task objective 做 Top-K 种子）
  ├─ _refresh_active_tools()                    （重建 active_tools + system prompt）
  ├─ _maybe_compress()                          （进循环前先压缩一次）
  └─ for round in range(max_rounds=50):
       ├─ _refresh_active_tools()               （progressive：working-set eviction 在 round 边界执行）
       ├─ llm.chat(messages=_full_messages(), tools=_tool_schemas())
       ├─ if no tool_calls: return content      （Agent 结束）
       ├─ messages.append(resp.message)         （含 tool_calls + reasoning_content）
       ├─ _exec_tools_safely(resp.tool_calls)   （调度 + 执行）
       │    ├─ _build_execution_batches()       （保序分组，conflict barrier）
       │    └─ 每 batch：submit → wait all → next
       ├─ append tool results（按模型原始顺序）
       └─ _maybe_compress()                     （大输出后压缩）
```

要点：

- 一次 assistant 响应可以携带**多个 tool_calls**（并行 batch 的基础）。
- 结果按 `ScheduledToolCall.index` 回填，模型看到的顺序与它发出的顺序一致。
- `chat()` 的 `finally` 关闭 per-agent executor；REPL 复用 Agent 时下次惰性重建。

## 2. Tool Scheduler

```
ConcurrencyMode: READ_ONLY | RESOURCE_WRITE | EXCLUSIVE      tools/base.py
ResourceRef(namespace, identifier, recursive)                 tools/base.py
  overlaps(): 同 namespace + (identifier 相等 或 filesystem 递归包含)

_build_execution_batches(tool_calls)                          agent.py
  ├─ _can_join_parallel_batch(tc, batch)      非 EXCLUSIVE 且与 batch 内全部无冲突
  ├─ EXCLUSIVE / unknown tool                 → 单独 serial batch（barrier）
  └─ 非独占但有冲突                           → 开启新候选 batch，标记 conflict_barrier

_exec_tools_safely()                                          agent.py
  ├─ effective_parallel = batch.parallel and len(calls) > 1
  ├─ pool = self._get_executor()              per-agent ThreadPoolExecutor(max_workers=8)
  ├─ as_completed → results[index] = result   （保序回填）
  └─ 串行 batch 直接执行
```

冲突判定 `_calls_conflict`：

1. 任一方 EXCLUSIVE → 冲突。
2. 否则比较资源集合：`writes×reads`、`reads×writes`、`writes×writes` 任一 overlap → 冲突。
3. 资源元数据解析异常 → 保守冲突。
4. `read×read` 与不同资源 → 不冲突，可并行。

工具侧资源声明（built-in）：

- `read_file` / `glob` / `grep`：READ_ONLY + `resources_read`（目录类带 `recursive=True`）。
- `write_file` / `edit_file`：RESOURCE_WRITE + `resources_written`。
- `bash`：EXCLUSIVE（无资源声明，保守）。
- `agent`：按 action/mode 动态模式（read_only → READ_ONLY；isolated_write → RESOURCE_WRITE；standard → EXCLUSIVE）。

MCP 侧：默认 EXCLUSIVE；`tool_concurrency` 可显式声明 read_only/resource_write；`tool_resources` 提供参数派生的资源（`{"namespace": "filesystem", "argument": "path"}`）。任一声明资源无法解析（缺参 / malformed / 异常）→ 该调用降级 EXCLUSIVE。

## 3. Context Lifecycle

```
estimate_context_tokens(messages, system_prompt, tools)       context.py
  message_tokens   （每字段计入，含 reasoning_content）
  + system_tokens  （system prompt，含 active tool inventory）
  + tool_schema_tokens（该轮实际发送的 active tool schemas）
  = estimated_context_tokens

maybe_compress() 阈值（基于 max_context_tokens 的完整估算，逐层重估）:
  50% → _snip_tool_outputs()      （截断 >1500 字符的 tool 输出为头尾行）
  70% → _summarize_old()          （LLM summary，保留完整 tool-call groups）
  90% → _hard_collapse()          （应急：保留有界完整 groups + summary）
```

**Tool-call group structural integrity**（Phase 3E 修复）：

- `_complete_suffix(messages, max)`：保留的 tail **永不从 tool result 开始**——向后扩展到其 assistant(tool_calls) 回合；group（assistant + 全部 tool results）整组保留或整组删除。
- 压缩后不注入合成 assistant 消息：会话结构为 `[user summary, ...完整 groups]`，对 OpenAI 与 DeepSeek thinking-mode 都是合法 replay。
- `reasoning_content` 原样保留在 assistant 消息上；**不进入** flatten/summary/Trace/memory。

## 4. MCP Progressive Disclosure

```
Agent.__init__(tool_disclosure="progressive")
  ├─ source_tools += SearchToolsTool()
  ├─ _setup_progressive_disclosure()
  │    ├─ _mcp_tools = [t for t in tools if has server_name]
  │    ├─ ToolSearchIndex().add_all(mcp_tools)
  │    ├─ MCPWorkingSet(max_size)
  │    └─ fast path：MCP-only static overhead ≤ max_context × ratio → 全部激活
  └─ active_tools = _get_active_tools()

_get_active_tools()          progressive: builtins(7) + search_tools + working_set MCP
                             all:         self.tools（全部）

_initial_retrieval()         仅 chat 开头一次；index.search(task_objective, top_k)
search_tools(query, limit)   工具本身无副作用；Agent._apply_search_results 把 last_results 加入 working set
                             下一轮 _refresh_active_tools 后 schemas 真实包含
```

- Registry（`tools/registry.py`）：built-in 用原名（implicit namespace），MCP 用 `server__tool`（sanitize 到 `[A-Za-z0-9_-]`）；同 server 内重名工具确定性 first-wins + 显式警告。
- Lexical 排序（`tools/search.py`）：camelCase/snake 分词 → 轻量复数 stem → query 停用词过滤 → name/description/property 加权 + 保守 substring bonus → 插入序 tie-break。
- Working set（`tools/working_set.py`）：单调 recency 戳；eviction 只在 round 边界（used 优先、最久未激活先出）；Agent-local，子代理独立。

## 5. MCP Transport

```
MCPServer (stdio JSON-RPC 2.0)                              tools/mcp.py
  ├─ 启动 subprocess；dedicated stdout reader thread
  ├─ reader: readline → json.loads
  │    ├─ 有 id     → pending.pop(id) → queue.put(response)
  │    ├─ 无 id     → notification：丢弃并计数
  │    ├─ 非法 JSON → 唤醒全部 pending（MCPProtocolError）
  │    └─ EOF       → 唤醒全部 pending（MCPProcessError）
  ├─ _request(): 写锁内分配 id + 注册 pending + 写行；queue.get(timeout) → 超时抛 MCPTimeoutError
  └─ close(): 幂等；terminate/kill + join reader；唤醒 pending
```

Typed errors：`MCPError` → `MCPTimeoutError` / `MCPProtocolError` / `MCPProcessError`；`MCPTool.execute` 在边界转成可区分的 Agent 可见错误串（内部保持 typed，供 trace/test 区分）。

## 6. Trace

```
TraceRecorder (append-only JSONL)                          trace.py
  事件: agent_start/end · round_start/end · llm_start/end · batch_start/end
        tool_start/end · approval · context_compress · memory_update
        tool_search · working_set_update · error
  seq: 进程内 lock-monotonic；trace_id/agent_id/parent_agent_id/parent_tool_call_id

summarize_trace() → eval 友好指标
  trace_complete（root agent_start ∧ agent_end）
  tool_calls_by_name · tokens · cost（cache-aware）· compression_by_layer
  disclosure telemetry：tool_search_calls（真实 search_tools 执行数）
        / mcp_initial_retrieval_count / mcp_working_set_peak / mcp_tools_activated
```

隐私：默认 `CORECODER_TRACE_CONTENT` 关闭 → 只记 hash（content_hash / args_hash）；打开时仅 redacted preview（≤2KB），`reasoning_content` 永不记录。

## 7. Sub-Agent

```
AgentTool.execute(mode=...)                                tools/agent.py
  read_only      → 只给 READ_ONLY 工具；child() context（不共享 changed_files）
  standard       → 排除 agent/search_tools；child(share_changes=True)
  isolated_write → IsolatedWorkspace（临时 worktree）→ patch 交回主 agent 审批

子 Agent：独立 working set、独立 executor、独立 memory；
trace 共享同一 recorder（不同 agent_id，parent 链接）。
```

## 8. Tool Dispatch（Phase 3E）

```
_exec_tool(tc)
  ├─ 解析工具：progressive 只从 active_tools；all 从 self.tools
  ├─ _bind_arguments(tool, args)         inspect.signature(...).bind(**args)
  │     绑定失败 → "Error: bad arguments ..."
  └─ tool.execute(**args)
       ├─ ApprovalRequired → handler / deny
       ├─ 内部 TypeError   → "Error executing ..."（不再误分类为 bad arguments）
       └─ 其他异常         → "Error executing ..."
```
