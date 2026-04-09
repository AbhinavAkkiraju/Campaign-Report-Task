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


class OpenAIModel(BaseModel):
    def __init__(self, model_name: str, **kwargs):
        super().__init__(model_name, **kwargs)
        self.client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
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
        _openrouter_keys = {"include_reasoning", "thinking", "reasoning"}
        extra_body = {k: v for k, v in self.extra.items() if k in _openrouter_keys}
        sdk_extra = {k: v for k, v in self.extra.items() if k not in _openrouter_keys}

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