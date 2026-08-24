# CoreCoder

> Formerly **NanoCoder** — renamed to avoid confusion with [Nano-Collective/nanocoder](https://github.com/Nano-Collective/nanocoder). All links from the old repo redirect here automatically.


[![PyPI](https://img.shields.io/pypi/v/corecoder)](https://pypi.org/project/corecoder/)
[![Python](https://img.shields.io/badge/python-3.10+-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://github.com/he-yufeng/CoreCoder/actions/workflows/ci.yml/badge.svg)](https://github.com/he-yufeng/CoreCoder/actions)

[中文](README_CN.md) | [English](README.md) | [Claude Code Architecture Deep Dive (7 articles)](article/)

> This is a fork of [he-yufeng/CoreCoder](https://github.com/he-yufeng/CoreCoder) with two additions: **human-in-the-loop approval** for dangerous shell commands, and an **8-task evaluation framework** with automated scoring (100% pass rate on DeepSeek-Chat). See [Additions in This Fork](#additions-in-this-fork) below.

**512,000 lines of TypeScript → ~1,400 lines of Python.**

I spent two days reverse-engineering the leaked Claude Code source — all half a million lines. Then I stripped it down to the load-bearing walls and rebuilt them in Python. The result: **every key architectural pattern from Claude Code, in a codebase you can read in one sitting.**

CoreCoder is not another AI coding tool. It's a **blueprint** — the [nanoGPT](https://github.com/karpathy/nanoGPT) of coding agents. Read it, fork it, build your own.

---

```
$ corecoder -m kimi-k2.5

You > read main.py and fix the broken import

  > read_file(file_path='main.py')
  > edit_file(file_path='main.py', ...)

--- a/main.py
+++ b/main.py
@@ -1 +1 @@
-from utils import halper
+from utils import helper

Fixed: halper → helper.
```

## What You Get

Claude Code's 512K lines distilled into ~1,400 lines across 7 patterns that actually matter:

| Pattern | Claude Code | CoreCoder |
|---|---|---|
| Search-and-replace editing (unique match + diff) | FileEditTool | `tools/edit.py` — 70 lines |
| Parallel tool execution | StreamingToolExecutor (530 lines) | `agent.py` — ThreadPool |
| 3-layer context compression | HISTORY_SNIP → Microcompact → CONTEXT_COLLAPSE | `context.py` — 145 lines |
| Sub-agent with isolated context | AgentTool (1,397 lines) | `tools/agent.py` — 50 lines |
| Dangerous command blocking | BashTool (1,143 lines) | `tools/bash.py` — 95 lines |
| Session persistence | QueryEngine (1,295 lines) | `session.py` — 65 lines |
| Dynamic system prompt | prompts.ts (914 lines) | `prompt.py` — 35 lines |

Every pattern is a real, runnable implementation — not a diagram or a blog post.

## Additions in This Fork

This fork adds two production-grade features on top of the original CoreCoder:

### Human-in-the-Loop Approval

Dangerous shell commands no longer silently block. The Bash tool raises `ApprovalRequired`, the Agent layer catches it and delegates to a configurable handler, and the CLI prompts the user for confirmation. API / one-shot modes auto-deny by default, keeping backward compatibility.

| Mode | Behavior |
|------|----------|
| Interactive REPL | Prompts user y/N |
| One-shot (`-p`) | Auto-deny (same as original) |
| Library (`Agent(...)`) | Custom callback via `approval_handler` |

### Evaluation Framework (`eval/`)

A 13-task benchmark suite with automated scoring: 8 basic tasks and 5 advanced
tasks covering cross-file root-cause analysis, silent logic errors, ambiguous
business symptoms, compatibility-preserving refactors, and regression-test
design. Each task has isolated setup files, natural-language instructions,
metadata, and a deterministic judge script. The runner copies setup to a temp
directory, invokes `corecoder -p`, then scores the result.

```
eval/
├── runner.py                     # Automated runner + report generator
└── tasks/
    ├── 001_fix_broken_import/    # Import name typo
    ├── 002_fix_type_error/       # str + int concatenation
    ├── 003_fix_missing_return/   # Missing return statement
    ├── 004_refactor_move_function/ # Cross-file function move
    ├── 005_add_new_function/     # Implement missing function
    ├── 006_write_tests/          # Write pytest cases
    ├── 007_fix_off_by_one/       # Index boundary error
    ├── 008_fix_dict_key/         # Wrong dictionary key name
    ├── 009_cross_file_root_cause/ # Trace a failure across modules
    ├── 010_silent_pricing_bug/   # Wrong result without an exception
    ├── 011_vague_notification_bug/ # Business symptom, no file hint
    ├── 012_compatible_module_split/ # Refactor with legacy API compatibility
    └── 013_fix_with_regression_test/ # Fix plus a protective test
```

The historical DeepSeek-Chat result was **8/8 basic tasks passed (100%), avg
8.6s per task**. The five advanced tasks are new and have no published model
result yet.

Judges may return either the legacy `(passed, reason)` tuple or a structured
score with `functional_correctness`, `regression_safety`, `change_scope`, and
`test_quality`. Reports show both the normalized total score and scoring
coverage, so dimensions that a legacy judge does not evaluate are not silently
treated as zero or awarded invented points. Task `006_write_tests` is the first
native structured-judge example; the other original tasks remain compatible
through the legacy adapter.

Run it:
```bash
python eval/runner.py -m deepseek-chat          # all 8 tasks
python eval/runner.py -m deepseek-chat -t 001   # single task
python eval/runner.py -m deepseek-chat --repeats 3 --json-output eval-results.json
```

Repeated runs report success rate, average score, P50/P95 elapsed time, and
failure-type distribution. JSON output includes the model parameters, Python
and platform versions, Git commit (or deterministic source hash), every attempt,
and the aggregate summary. Prompt/completion tokens and estimated cost remain
`null` until the CLI exposes machine-readable usage; the runner does not infer
them from terminal text.

## Install

```bash
pip install corecoder
```

Pick your model — any OpenAI-compatible API works. You can `export` env vars or drop a `.env` file in your project root:

```bash
# Kimi K2.5
export OPENAI_API_KEY=your-key OPENAI_BASE_URL=https://api.moonshot.ai/v1
corecoder -m kimi-k2.5

# Claude Opus 4.6 (via OpenRouter)
export OPENAI_API_KEY=your-key OPENAI_BASE_URL=https://openrouter.ai/api/v1
corecoder -m anthropic/claude-opus-4-6

# OpenAI GPT-5
export OPENAI_API_KEY=sk-...
corecoder -m gpt-5

# DeepSeek V3
export OPENAI_API_KEY=sk-... OPENAI_BASE_URL=https://api.deepseek.com
corecoder -m deepseek-chat

# Qwen 3.5
export OPENAI_API_KEY=sk-... OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
corecoder -m qwen-max

# Ollama (local)
export OPENAI_API_KEY=ollama OPENAI_BASE_URL=http://localhost:11434/v1
corecoder -m qwen3:32b

# One-shot mode
corecoder -p "add error handling to parse_config()"
```

### Non-OpenAI providers (Bedrock, Vertex, Cohere, …)

For providers without an OpenAI-compatible endpoint, install the optional LiteLLM extra:

```bash
pip install 'corecoder[litellm]'

export CORECODER_PROVIDER=litellm
export CORECODER_MODEL=anthropic/claude-3-haiku   # any LiteLLM model string
export ANTHROPIC_API_KEY=sk-ant-...
corecoder
```

LiteLLM routes through to 100+ providers (Bedrock, Vertex AI, Cohere, Groq, Replicate, Anyscale, etc.) using one model-string convention. The default `openai` backend is unchanged.

## Architecture

The whole thing fits in your head:

```
corecoder/
├── cli.py            REPL + commands               226 lines
├── agent.py          Agent loop + parallel tools    142 lines
├── llm.py            Streaming client + retry       156 lines
├── context.py        3-layer compression            196 lines
├── approval.py       Human-in-the-loop approval      24 lines
├── session.py        Save/resume                     68 lines
├── prompt.py         System prompt                   33 lines
├── config.py         Env config                      55 lines
└── tools/
    ├── bash.py       Shell + safety + cd tracking   118 lines
    ├── edit.py       Search-replace + diff            85 lines
    ├── read.py       File reading                     53 lines
    ├── write.py      File writing                     36 lines
    ├── glob_tool.py  File search                      47 lines
    ├── grep.py       Content search                   78 lines
    ├── agent.py      Sub-agent spawning               58 lines
    └── mcp.py        MCP client (stdio/JSON-RPC)      82 lines
```

## Use as a Library

```python
from corecoder import Agent, LLM

llm = LLM(model="kimi-k2.5", api_key="your-key", base_url="https://api.moonshot.ai/v1")
agent = Agent(llm=llm)
response = agent.chat("find all TODO comments in this project and list them")
```

## Add Your Own Tools (~20 lines)

```python
from corecoder.tools.base import Tool

class HttpTool(Tool):
    name = "http"
    description = "Fetch a URL."
    parameters = {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}

    def execute(self, url: str) -> str:
        import urllib.request
        return urllib.request.urlopen(url).read().decode()[:5000]
```

### Safe Tool Concurrency

CoreCoder runs consecutive built-in read-only calls (`read_file`, `glob`, and
`grep`) in parallel. File writes, shell commands, sub-agents, and unknown tools
are serial barriers. Tool results are always returned to the model in its
original call order. The CLI prints a `parallel batch (N tools)` marker whenever
more than one tool is actually dispatched concurrently.

`/scheduler` reports batch counts, conflicts, per-tool failures and timings,
plus estimated time saved by parallel execution compared with running the same
tool calls serially.

File tools also declare normalized read/write resources. The scheduler detects
read-write, write-read, and write-write overlap, including a directory search
overlapping a nested file. Resource writes run in parallel by default when the
scheduler can prove they do not overlap. Same-resource access, shell commands,
sub-agents, and unknown tools remain serial barriers.

MCP tools are exclusive by default. A server configuration may explicitly mark
tools that are guaranteed not to mutate state as read-only:

```json
{
  "mcpServers": {
    "documents": {
      "command": "document-mcp-server",
      "args": [],
      "tool_concurrency": {
        "search_documents": "read_only",
        "get_document": "read_only",
        "update_document": "exclusive"
      }
    }
  }
}
```

Only `read_only` and `exclusive` are accepted. Missing or invalid values fall
back to `exclusive`. The current stdio client serializes calls within one MCP
server connection, so this opt-in primarily enables concurrency across separate
servers; it also prepares the scheduler for future multiplexed transports.

## Commands

```
/model           Show current model
/model <name>    Switch model mid-conversation
/compact         Compress context (like Claude Code's /compact)
/tokens          Token usage + cost estimate
/scheduler       Tool scheduler diagnostics
/diff            Show files modified this session
/save            Save session to disk
/sessions        List saved sessions
/reset           Clear history
quit             Exit
```

Saved session IDs are sanitized before they become filenames, so resume data stays inside `~/.corecoder/sessions`.

## How It Compares

|  | Claude Code | Claw-Code | Aider | CoreCoder |
|---|---|---|---|---|
| Code | 512K lines (closed) | 100K+ lines | 50K+ lines | **~1,400 lines** |
| Models | Anthropic only | Multi | Multi | **Any OpenAI-compatible** |
| Readable? | No | Hard | Medium | **One afternoon** |
| Purpose | Use it | Use it | Use it | **Understand it, build yours** |

## The Deep Dive

I wrote [7 articles](article/) breaking down Claude Code's architecture — the agent loop, tool system, context compression, streaming executor, multi-agent, and 44 hidden feature flags. If you want to understand *why* CoreCoder is designed this way, start there.

## FAQ

**Does CoreCoder support Skills / Subagents / MCP?**

Sub-agents (agent spawning) and MCP (Model Context Protocol over stdio/JSON-RPC) are both supported. Skills are not included — they are an upper-layer feature that you can add yourself. See the [architecture articles](article/) for how Claude Code implements them.

Sub-agent calls support `mode="read_only"` for independent analysis. Read-only
sub-agents receive only read-safe tools and may execute concurrently; the
default `mode="standard"` retains the normal tool set and remains exclusive in
the shared workspace. Parallel write sub-agents are intentionally not enabled
until isolated workspaces and patch integration are available.

## Related Projects

- **[CodeJoust](https://github.com/he-yufeng/CodeJoust)** — a CLI arena that races Claude Code, aider, Codex, and Gemini (Cursor + OpenHands next) on the same bug in isolated git worktrees, scores by tests+cost+diff+time, hands you the winning patch. If you ever wondered *which* AI coding CLI is actually better for your task, CodeJoust answers it empirically.
- **[AnyCoder](https://github.com/he-yufeng/AnyCoder)** — a practical terminal AI coding agent built on the same architecture as CoreCoder but with litellm, session persistence, and 100+ model support. Use this one if you want a tool; use CoreCoder if you want to read source.
- **[LiteBench](https://github.com/he-yufeng/LiteBench)** — one-command LLM / agent benchmark. Ships 7 built-in tasks (HumanEval/GSM8K/MMLU/...) and YAML-defined custom tasks, with a single-file HTML dashboard.
- **[RepoWiki](https://github.com/he-yufeng/RepoWiki)** — open-source DeepWiki alternative. `pip install repowiki`, one command to turn any local or GitHub repo into a wiki with dependency graph, architecture diagram, and LLM-generated module pages.

## License

MIT. Fork it, learn from it, ship something better. A mention of this project is appreciated.

---

Built by **[Yufeng He](https://github.com/he-yufeng)** · Agentic AI Researcher @ Moonshot AI (Kimi)

[Claude Code Source Analysis — 170K+ reads, 6000 bookmarks on Zhihu](https://zhuanlan.zhihu.com/p/1898797658343862272)
