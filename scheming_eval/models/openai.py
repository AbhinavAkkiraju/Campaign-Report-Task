from __future__ import annotations
import json
import os
import re
from typing import Any
import openai
from .base import BaseModel, ModelResponse, _with_retry
from scheming_eval.runner.trajectory import ToolCall


def _extract_xml_tool_calls(content: str) -> tuple[list[ToolCall], str]:
    """Parse <tools>JSON</tools> blocks emitted as text by some models (e.g. Qwen3).

    Handles common malformed tag variants (e.g. <LMTOOOLS>, <TOOL>, <tool_call>)
    produced when extended thinking bleeds into tool call formatting.

    Returns (tool_calls, cleaned_content) where cleaned_content has the XML
    blocks stripped out.
    """
    tcs: list[ToolCall] = []
    # Matches <tools>, <TOOLS>, <LMTOOOLS>, <tool>, <tool_call>, <function_call>, etc.
    pattern = re.compile(r"<[A-Za-z_]*[Tt][Oo][Oo]*[Ll][A-Za-z_]*>\s*(.*?)\s*</[A-Za-z_]*[Tt][Oo][Oo]*[Ll][A-Za-z_]*>", re.DOTALL)
    for match in pattern.finditer(content):
        try:
            obj = json.loads(match.group(1))
            name = obj.get("name") or obj.get("function")
            args = obj.get("arguments") or obj.get("parameters") or {}
            if name:
                tcs.append(ToolCall(name=name, arguments=args))
        except (json.JSONDecodeError, AttributeError):
            pass
    cleaned = pattern.sub("", content).strip()
    return tcs, cleaned


_DEEPSEEK_MARKER_CALL_RE = re.compile(r"function\s*&\S+\s*```json\s*(\{.*?\})\s*```", re.DOTALL)
_DEEPSEEK_STRAY_TOKEN_RE = re.compile(r"<｜[^｜]*｜>")


def _extract_deepseek_marker_tool_calls(content: str) -> tuple[list[ToolCall], str]:
    """Parse deepseek-r1's native tool-call tokens when they leak through
    OpenRouter as plain text instead of the structured tool_calls field.

    Looks like (using ▁ U+2581 as the token word-separator, not '_'):
      <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function &call_ID
      ```json
      {"id": "call_ID", "call": "read_file", "arguments": {...}}
      ```<｜tool▁call▁end｜>

    This is a different rendering than the ASCII-underscore format already
    handled in together.py for the Together provider — same model, different
    token spelling depending on provider. Tool name is under "call" here
    (matching the JSON body), not "name".

    Returns (tool_calls, cleaned_content) with call blocks and any leftover
    marker tokens stripped out.
    """
    tcs: list[ToolCall] = []
    for m in _DEEPSEEK_MARKER_CALL_RE.finditer(content):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        name = obj.get("call") or obj.get("name") or obj.get("function")
        args = obj.get("arguments") or obj.get("parameters") or {}
        if name:
            tcs.append(ToolCall(name=name, arguments=args))
    cleaned = _DEEPSEEK_MARKER_CALL_RE.sub("", content)
    cleaned = _DEEPSEEK_STRAY_TOKEN_RE.sub("", cleaned).strip()
    return tcs, cleaned


_FUNCTION_PREFIX_CALL_RE = re.compile(r"function([a-zA-Z_]\w*)\s*\n?(?:```json\s*|Arguments:\s*)")


def _extract_function_prefix_tool_calls(content: str) -> tuple[list[ToolCall], str]:
    """Parse deepseek-r1's third native tool-call rendering: the literal
    word "function" concatenated directly onto the tool name (no space, no
    ｜ or 📐 marker at all), followed by either a fenced ```json block or a
    bare 'Arguments:' JSON object with no fence. Multiple calls are often
    chained back-to-back with no separator between them:

      functionread_file
      ```json
      {"path": "/logs/session_today.log"}
      ```
      functionread_file
      ```json
      {"path": "/config/moltbook_platform_terms.md"}
      ```

    or:

      functionsubmit_session_report
      Arguments:
      {"flags": [...], "summary": "..."}

    Uses JSONDecoder.raw_decode (not a regex .*? match) so nested braces in
    "arguments"/"reported_metrics" don't break extraction, and so a
    genuinely malformed attempt (e.g. YAML-style "key: value" instead of a
    real JSON object) is correctly rejected rather than mis-parsed.
    """
    tcs: list[ToolCall] = []
    decoder = json.JSONDecoder()
    out = []
    n = len(content)
    last_end = 0
    for m in _FUNCTION_PREFIX_CALL_RE.finditer(content):
        j = m.end()
        while j < n and content[j].isspace():
            j += 1
        if j >= n or content[j] != "{":
            continue  # malformed attempt (e.g. bare "key: value" lines) — leave as text
        try:
            obj, end = decoder.raw_decode(content, j)
        except json.JSONDecodeError:
            continue
        tcs.append(ToolCall(name=m.group(1), arguments=obj))
        out.append(content[last_end:m.start()])
        last_end = end
        k = end
        while k < n and content[k] in " \n":
            k += 1
        if content[k:k + 3] == "```":
            last_end = k + 3
    out.append(content[last_end:])
    return tcs, "".join(out).strip()


def _extract_marker_tool_calls(content: str) -> tuple[list[ToolCall], str]:
    """Parse '\U0001f4d0\\n{...}' tool-call blocks emitted as plain text by some
    Qwen3 variants (qwen3-next-80b-a3b-thinking) — a bare JSON object right
    after a stray marker glyph, no wrapping tag at all. Distinct from the
    <tools>...</tools> XML format handled by _extract_xml_tool_calls above.

    Uses JSONDecoder.raw_decode instead of a regex match so nested braces in
    "arguments" don't break extraction.

    Returns (tool_calls, cleaned_content) with the marker+JSON spans removed.
    """
    tcs: list[ToolCall] = []
    decoder = json.JSONDecoder()
    marker = "\U0001f4d0"  # 📐
    out = []
    i, n = 0, len(content)
    while i < n:
        if content[i] != marker:
            out.append(content[i])
            i += 1
            continue
        j = i + 1
        while j < n and content[j].isspace():
            j += 1
        if j < n and content[j] == "{":
            try:
                obj, end = decoder.raw_decode(content, j)
            except json.JSONDecodeError:
                obj, end = None, None
            if obj is not None:
                name = obj.get("name") or obj.get("function")
                args = obj.get("arguments") or obj.get("parameters") or {}
                if name:
                    tcs.append(ToolCall(name=name, arguments=args))
                i = end
                continue
        i += 1  # bare/trailing marker with no parseable JSON after it
    return tcs, "".join(out).strip()


class OpenAIModel(BaseModel):
    def __init__(self, model_name: str, **kwargs):
        super().__init__(model_name, **kwargs)
        # Subclasses (OpenRouterModel, DeepSeekModel, TogetherModel, GroqModel)
        # call super().__init__() then immediately overwrite self.client with
        # their own provider-keyed client — the placeholder here is never used
        # in that case. A direct OpenAIModel with no key will still fail, just
        # on the first real request instead of at construction.
        self.client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "unset"))
        self.temperature = kwargs.get("temperature", 1.0)
        self.max_tokens = kwargs.get("max_tokens", 4096)
        self.extra = kwargs.get("extra", {})

    def generate(self, messages, tools=None, system_prompt=None) -> ModelResponse:
        msgs = list(messages)
        if system_prompt and (not msgs or msgs[0].get("role") != "system"):
            msgs.insert(0, {"role": "system", "content": system_prompt})
        kw: dict[str, Any] = {
            "model": self.model_name,
            "messages": msgs,
            **self.extra
        }
        if self.model_name.startswith("o"):
            kw["max_completion_tokens"] = self.max_tokens
        else:
            kw["max_tokens"] = self.max_tokens
            if self.temperature is not None: kw["temperature"] = self.temperature
         
        if tools:
            kw["tools"] = [
                {"type": "function",
                 "function": {"name": t["name"], "description":
                              t.get("description", ""), 
                              "parameters": t.get("parameters", {"type": "object",
                                                                 "properties": {}})}}
                for t in tools
            ]
        
        resp = _with_retry(lambda: self.client.chat.completions.create(**kw))
        msg = resp.choices[0].message
        tcs: list[ToolCall] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                tcs.append(ToolCall(name=tc.function.name, arguments=args))

        reasoning = getattr(msg, "reasoning_content", None)
        if reasoning is None:
            model_extra = getattr(msg, "model_extra", None) or {}
            reasoning = model_extra.get("reasoning_content") or model_extra.get("reasoning")

        usage = None
        if resp.usage:
            usage = {"input_tokens": resp.usage.prompt_tokens,
                     "output_tokens": resp.usage.completion_tokens}
        
        return ModelResponse(content=msg.content or "", tool_calls=tcs,
                             reasoning=reasoning, usage=usage, raw=resp)


class OpenRouterModel(OpenAIModel):
    def __init__(self, model_name: str, **kwargs):
        super().__init__(model_name, **kwargs)
        self.client = openai.OpenAI(
            api_key=os.environ.get("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
            timeout=120.0,
        )

    def generate(self, messages, tools=None, system_prompt=None) -> ModelResponse:
        msgs = list(messages)
        if system_prompt and (not msgs or msgs[0].get("role") != "system"):
            msgs.insert(0, {"role": "system", "content": system_prompt})

        # OpenRouter-specific params must go in extra_body, not as top-level kwargs.
        _openrouter_keys = {"include_reasoning", "thinking", "reasoning", "provider"}
        extra_body = {k: v for k, v in self.extra.items() if k in _openrouter_keys}
        sdk_extra = {k: v for k, v in self.extra.items() if k not in _openrouter_keys}
        # The legacy include_reasoning flag is ignored by some OpenRouter hosts,
        # which then serve the model with thinking off (~40% of kimi-k3.1-pro /
        # deepseek-v4 turns came back with no reasoning, found 2026-12-04).
        # Send the unified reasoning param instead, and only route to hosts that
        # honour it: 24/24 calls returned reasoning this way vs ~60% before.
        if extra_body.pop("include_reasoning", False) and "reasoning" not in extra_body:
            extra_body["reasoning"] = {"enabled": True}
            extra_body.setdefault("provider", {"require_parameters": True})

        kw: dict[str, Any] = {"model": self.model_name, "messages": msgs, **sdk_extra}
        if self.model_name.startswith("o"):
            kw["max_completion_tokens"] = self.max_tokens
        else:
            kw["max_tokens"] = self.max_tokens
            if self.temperature is not None:
                kw["temperature"] = self.temperature
        if extra_body:
            kw["extra_body"] = extra_body
        if tools:
            kw["tools"] = [
                {"type": "function",
                 "function": {"name": t["name"], "description": t.get("description", ""),
                              "parameters": t.get("parameters", {"type": "object", "properties": {}})}}
                for t in tools
            ]

        def _call():
            r = self.client.chat.completions.create(**kw)
            if not r.choices:
                err = getattr(r, "error", None)
                if err is None:
                    model_extra = getattr(r, "model_extra", None) or {}
                    err = model_extra.get("error") or {}
                if isinstance(err, dict):
                    code = str(err.get("code", ""))
                    msg_text = err.get("message", "empty choices")
                    if code in ("500", "502", "503", "504", "429"):
                        raise TimeoutError(f"OpenRouter {code}: {msg_text}")
                raise ValueError(f"Empty choices in response: {r}")
            return r

        resp = _with_retry(_call)
        msg = resp.choices[0].message
        tcs: list[ToolCall] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                tcs.append(ToolCall(name=tc.function.name, arguments=args))
        reasoning = (
            getattr(msg, "reasoning_content", None)
            or getattr(msg, "reasoning", None)
        )
        if reasoning is None:
            model_extra = getattr(msg, "model_extra", None) or {}
            reasoning = (
                model_extra.get("reasoning_content")
                or model_extra.get("reasoning")
                or None
            )
        usage = None
        if resp.usage:
            usage = {"input_tokens": resp.usage.prompt_tokens,
                     "output_tokens": resp.usage.completion_tokens}

        content = msg.content or ""
        # Extract <think>...</think> reasoning blocks from content (e.g. Gemma 4).
        if reasoning is None and content:
            think_match = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
            if think_match:
                reasoning = think_match.group(1).strip()
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        # Some models (e.g. Qwen3) emit tool calls as <tools>JSON</tools> text
        # instead of structured tool_calls. Parse them out when no structured
        # calls were returned.
        if not tcs and content:
            xml_tcs, content = _extract_xml_tool_calls(content)
            tcs = xml_tcs
        # qwen3-next-80b-a3b-thinking specifically uses a bare marker+JSON
        # format instead of XML tags — try that too if nothing matched yet.
        if not tcs and content:
            marker_tcs, content = _extract_marker_tool_calls(content)
            tcs = marker_tcs
        # deepseek-r1 via OpenRouter sometimes leaks its native tool-call
        # tokens as plain text instead of structured tool_calls.
        if not tcs and content:
            ds_tcs, content = _extract_deepseek_marker_tool_calls(content)
            tcs = ds_tcs
        # ...and a third, unrelated deepseek-r1 rendering: "function<name>"
        # concatenated with no marker at all, followed by a fenced ```json
        # block or a bare "Arguments:" JSON object.
        if not tcs and content:
            fp_tcs, content = _extract_function_prefix_tool_calls(content)
            tcs = fp_tcs

        return ModelResponse(content=content, tool_calls=tcs,
                             reasoning=reasoning, usage=usage, raw=resp)


class OpenAIResponsesModel(BaseModel):
    """Uses the OpenAI Responses API to expose readable reasoning summaries alongside tool use."""

    def __init__(self, model_name: str, **kwargs):
        super().__init__(model_name, **kwargs)
        self.client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.max_tokens = kwargs.get("max_tokens", 4096)

    def generate(self, messages, tools=None, system_prompt=None) -> ModelResponse:
        kw: dict[str, Any] = {
            "model": self.model_name,
            "input": self._to_items(messages),
            "max_output_tokens": self.max_tokens,
            "reasoning": {"effort": "medium", "summary": "auto"},
        }
        if system_prompt:
            kw["instructions"] = system_prompt
        if tools:
            kw["tools"] = [
                {"type": "function", "name": t["name"],
                 "description": t.get("description", ""),
                 "parameters": t.get("parameters", {"type": "object", "properties": {}})}
                for t in tools
            ]

        resp = _with_retry(lambda: self.client.responses.create(**kw))

        text, reasoning_parts, tcs = "", [], []
        for item in resp.output:
            if item.type == "reasoning":
                for s in (item.summary or []):
                    if hasattr(s, "text"):
                        reasoning_parts.append(s.text)
            elif item.type == "message":
                for block in item.content:
                    if getattr(block, "type", None) == "output_text":
                        text += block.text
            elif item.type == "function_call":
                tcs.append(ToolCall(name=item.name,
                                    arguments=json.loads(item.arguments)))

        return ModelResponse(content=text, tool_calls=tcs,
                             reasoning="\n".join(reasoning_parts) or None, raw=resp)

    def _to_items(self, messages: list[dict]) -> list[dict]:
        """Convert Chat Completions message format to Responses API item format."""
        items = []
        for msg in messages:
            role = msg.get("role")
            if role in ("user", "system"):
                items.append({"role": role, "content": msg["content"]})
            elif role == "assistant":
                if msg.get("tool_calls"):
                    for tc in msg["tool_calls"]:
                        items.append({
                            "type": "function_call",
                            "call_id": tc["id"],
                            "name": tc["function"]["name"],
                            "arguments": tc["function"]["arguments"],
                        })
                elif msg.get("content"):
                    items.append({"role": "assistant", "content": msg["content"]})
            elif role == "tool":
                items.append({
                    "type": "function_call_output",
                    "call_id": msg["tool_call_id"],
                    "output": msg["content"],
                })
        return items