"""LLM provider layer - thin wrapper over OpenAI-compatible APIs.

Since most providers (DeepSeek, Qwen, Kimi, GLM, Ollama, etc.) expose an
OpenAI-compatible endpoint, we just use the openai SDK directly.  Switch
provider by changing OPENAI_BASE_URL + OPENAI_API_KEY. That's it.

For providers that are NOT OpenAI-compatible (AWS Bedrock, Google Vertex,
etc.), use the LiteLLM backend which routes to 100+ providers through a
single unified interface. Set CORECODER_PROVIDER=litellm.
"""

import json
import time
from dataclasses import dataclass, field

from openai import OpenAI, APIError, RateLimitError, APITimeoutError, APIConnectionError


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def message(self) -> dict:
        """Convert to OpenAI message format for appending to history."""
        msg: dict = {"role": "assistant", "content": self.content or None}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in self.tool_calls
            ]
        return msg


# pricing per million tokens: (input, output)
# sources: openai.com/api/pricing, api-docs.deepseek.com, platform.claude.com,
#          platform.moonshot.ai, alibabacloud.com/help/en/model-studio
_PRICING = {
    # OpenAI - current flagships
    "gpt-5.4": (2.5, 15),
    "gpt-5.4-mini": (0.75, 4.5),
    "gpt-5.4-nano": (0.2, 1.25),
    "o4-mini": (1.1, 4.4),
    # OpenAI - previous gen (still widely used)
    "gpt-4.1": (2, 8),
    "gpt-4.1-mini": (0.4, 1.6),
    "gpt-4.1-nano": (0.1, 0.4),
    "gpt-4o": (2.5, 10),
    "gpt-4o-mini": (0.15, 0.6),
    # DeepSeek
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
    # Anthropic Claude
    "claude-opus-4-6": (5, 25),
    "claude-sonnet-4-6": (3, 15),
    "claude-haiku-4-5": (1, 5),
    # Alibaba Qwen
    "qwen3-max": (0.78, 3.9),
    "qwen3-plus": (0.26, 0.78),
    "qwen-max": (0.78, 3.9),
    # Moonshot Kimi
    "kimi-k2.5": (0.6, 3),
}


class LLM:
    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str | None = None,
        **kwargs,
    ):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.extra = kwargs  # temperature, max_tokens, etc.
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        # Optional TraceRecorder + agent identity; set by Agent when tracing.
        self.trace = None
        self.trace_agent_id: str | None = None
        self.trace_parent_agent_id: str | None = None
        self.trace_parent_tool_call_id: str | None = None

    def _trace_record(self, event: str, *, round: int = 0, purpose: str | None = None,
                      **fields) -> None:
        """Record an event tagged with this LLM's agent identity, if tracing."""
        if self.trace is not None:
            self.trace.record(
                event,
                round=round or 0,
                purpose=purpose,
                agent_id=self.trace_agent_id,
                parent_agent_id=self.trace_parent_agent_id,
                parent_tool_call_id=self.trace_parent_tool_call_id,
                **fields,
            )

    def _estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float | None:
        """Per-call cost estimate in USD. None when model is not in the pricing table."""
        pricing = _PRICING.get(self.model)
        if not pricing:
            return None
        input_rate, output_rate = pricing
        return round(
            prompt_tokens * input_rate / 1_000_000
            + completion_tokens * output_rate / 1_000_000,
            6,
        )

    @property
    def estimated_cost(self) -> float | None:
        """Rough cost estimate in USD. Returns None if model not in pricing table."""
        return self._estimate_cost(self.total_prompt_tokens, self.total_completion_tokens)

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        on_token=None,
        trace_round: int | None = None,
        purpose: str | None = None,
    ) -> LLMResponse:   
        """Send messages, stream back response, handle tool calls.

        ``purpose`` classifies the call (e.g. "agent_reasoning" vs
        "context_summary") in the trace.
        """
        started_at = time.monotonic()
        self._trace_record(
            "llm_start",
            round=trace_round or 0,
            purpose=purpose,
            model=self.model,
            metadata={
                "messages": len(messages),
                "tools": len(tools) if tools else 0,
            },
        )

        params: dict = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            **self.extra,
        }
        if tools:
            params["tools"] = tools

        # stream_options is an OpenAI extension; not all providers support it
        try:
            params["stream_options"] = {"include_usage": True}
            stream = self._call_with_retry(params, trace_round=trace_round, purpose=purpose)
        except Exception:
            params.pop("stream_options", None)
            stream = self._call_with_retry(params, trace_round=trace_round, purpose=purpose)

        content_parts: list[str] = []
        tc_map: dict[int, dict] = {}  # index -> {id, name, arguments_str}
        prompt_tok = 0
        completion_tok = 0

        for chunk in stream:
            # usage info comes in the final chunk
            if chunk.usage:
                prompt_tok = chunk.usage.prompt_tokens
                completion_tok = chunk.usage.completion_tokens

            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

            # accumulate text
            if delta.content:
                content_parts.append(delta.content)
                if on_token:
                    on_token(delta.content)

            # accumulate tool calls across chunks
            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tc_map:
                        tc_map[idx] = {"id": "", "name": "", "args": ""}
                    if tc_delta.id:
                        tc_map[idx]["id"] = tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            tc_map[idx]["name"] = tc_delta.function.name
                        if tc_delta.function.arguments:
                            tc_map[idx]["args"] += tc_delta.function.arguments

        # parse accumulated tool calls
        parsed: list[ToolCall] = []
        for idx in sorted(tc_map):
            raw = tc_map[idx]
            try:
                args = json.loads(raw["args"])
            except (json.JSONDecodeError, KeyError):
                args = {}
            parsed.append(ToolCall(id=raw["id"], name=raw["name"], arguments=args))

        self.total_prompt_tokens += prompt_tok
        self.total_completion_tokens += completion_tok

        self._trace_record(
            "llm_end",
            round=trace_round or 0,
            purpose=purpose,
            model=self.model,
            latency_ms=(time.monotonic() - started_at) * 1000,
            prompt_tokens=prompt_tok,
            completion_tokens=completion_tok,
            cost_usd=self._estimate_cost(prompt_tok, completion_tok),
            metadata={"tool_call_count": len(parsed)},
        )

        return LLMResponse(
            content="".join(content_parts),
            tool_calls=parsed,
            prompt_tokens=prompt_tok,
            completion_tokens=completion_tok,
        )

    def _call_with_retry(self, params: dict, max_retries: int = 3,
                         trace_round: int | None = None,
                         purpose: str | None = None):
        """Retry on transient errors with exponential backoff."""
        for attempt in range(max_retries):
            try:
                return self.client.chat.completions.create(**params)
            except (RateLimitError, APITimeoutError, APIConnectionError) as e:
                if attempt == max_retries - 1:
                    raise
                self._record_retry(
                    attempt, max_retries, _retry_category(e), trace_round, purpose
                )
                wait = 2 ** attempt
                time.sleep(wait)
            except APIError as e:
                # 5xx = server error, retry; 4xx = client error, don't
                if e.status_code and e.status_code >= 500 and attempt < max_retries - 1:
                    self._record_retry(
                        attempt, max_retries, "server_error", trace_round, purpose
                    )
                    time.sleep(2 ** attempt)
                else:
                    raise

    def _record_retry(
        self,
        attempt: int,
        max_retries: int,
        category: str,
        trace_round: int | None,
        purpose: str | None,
    ) -> None:
        """Record an llm_retry event; a no-op when tracing is disabled."""
        self._trace_record(
            "llm_retry",
            round=trace_round or 0,
            purpose=purpose,
            model=self.model,
            status=category,
            metadata={"attempt": attempt + 1, "max_retries": max_retries},
        )


def _retry_category(exc) -> str:
    """Map a transport exception to a stable retry error category."""
    if isinstance(exc, RateLimitError):
        return "rate_limit"
    if isinstance(exc, APITimeoutError):
        return "timeout"
    if isinstance(exc, APIConnectionError):
        return "connection"
    return "server_error"


def _lite_retry_category(err: str, is_transient: bool, is_server: bool) -> str:
    if "rate_limit" in err:
        return "rate_limit"
    if "timeout" in err:
        return "timeout"
    if "connection" in err:
        return "connection"
    return "server_error" if is_server else "transient"


class LiteLLM(LLM):
    """LLM backend via LiteLLM, supporting 100+ providers.

    Use this when your target provider is NOT OpenAI-compatible
    (AWS Bedrock, Google Vertex, Cohere, etc.) or when you want
    a single interface to switch between any provider by changing
    the model string.

    Set CORECODER_PROVIDER=litellm and use LiteLLM model strings
    like ``anthropic/claude-3-haiku``, ``bedrock/anthropic.claude-v2``,
    ``vertex_ai/gemini-pro``, etc.
    """

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs,
    ):
        # skip LLM.__init__ which creates an OpenAI client
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.extra = kwargs
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        # Optional TraceRecorder + agent identity; set by Agent when tracing.
        self.trace = None
        self.trace_agent_id: str | None = None
        self.trace_parent_agent_id: str | None = None
        self.trace_parent_tool_call_id: str | None = None

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        on_token=None,
        trace_round: int | None = None,
        purpose: str | None = None,
    ) -> LLMResponse:
        """Send messages via litellm, stream back response, handle tool calls."""
        started_at = time.monotonic()
        self._trace_record(
            "llm_start",
            round=trace_round or 0,
            purpose=purpose,
            model=self.model,
            metadata={
                "messages": len(messages),
                "tools": len(tools) if tools else 0,
            },
        )

        params: dict = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            **self.extra,
        }
        if tools:
            params["tools"] = tools

        stream = self._call_with_retry(params, trace_round=trace_round, purpose=purpose)

        content_parts: list[str] = []
        tc_map: dict[int, dict] = {}
        prompt_tok = 0
        completion_tok = 0

        for chunk in stream:
            usage = getattr(chunk, "usage", None)
            if usage:
                prompt_tok = getattr(usage, "prompt_tokens", 0) or 0
                completion_tok = getattr(usage, "completion_tokens", 0) or 0

            if not getattr(chunk, "choices", None):
                continue
            delta = chunk.choices[0].delta

            if getattr(delta, "content", None):
                content_parts.append(delta.content)
                if on_token:
                    on_token(delta.content)

            if getattr(delta, "tool_calls", None):
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tc_map:
                        tc_map[idx] = {"id": "", "name": "", "args": ""}
                    if tc_delta.id:
                        tc_map[idx]["id"] = tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            tc_map[idx]["name"] = tc_delta.function.name
                        if tc_delta.function.arguments:
                            tc_map[idx]["args"] += tc_delta.function.arguments

        parsed: list[ToolCall] = []
        for idx in sorted(tc_map):
            raw = tc_map[idx]
            try:
                args = json.loads(raw["args"])
            except (json.JSONDecodeError, KeyError):
                args = {}
            parsed.append(ToolCall(id=raw["id"], name=raw["name"], arguments=args))

        self.total_prompt_tokens += prompt_tok
        self.total_completion_tokens += completion_tok

        self._trace_record(
            "llm_end",
            round=trace_round or 0,
            purpose=purpose,
            model=self.model,
            latency_ms=(time.monotonic() - started_at) * 1000,
            prompt_tokens=prompt_tok,
            completion_tokens=completion_tok,
            cost_usd=self._estimate_cost(prompt_tok, completion_tok),
            metadata={"tool_call_count": len(parsed)},
        )

        return LLMResponse(
            content="".join(content_parts),
            tool_calls=parsed,
            prompt_tokens=prompt_tok,
            completion_tokens=completion_tok,
        )

    def _call_with_retry(self, params: dict, max_retries: int = 3,
                         trace_round: int | None = None,
                         purpose: str | None = None):
        """Retry on transient errors with exponential backoff via litellm."""
        import litellm

        params["drop_params"] = True
        if self.api_key:
            params["api_key"] = self.api_key
        if self.base_url:
            params["api_base"] = self.base_url

        for attempt in range(max_retries):
            try:
                return litellm.completion(**params)
            except Exception as e:
                err = str(e).lower()
                is_transient = any(
                    kw in err
                    for kw in ["rate_limit", "timeout", "connection", "502", "503", "529"]
                )
                is_server = any(kw in err for kw in ["500", "502", "503", "504"])
                if (is_transient or is_server) and attempt < max_retries - 1:
                    self._record_retry(
                        attempt,
                        max_retries,
                        _lite_retry_category(err, is_transient, is_server),
                        trace_round,
                        purpose,
                    )
                    time.sleep(2 ** attempt)
                else:
                    raise
