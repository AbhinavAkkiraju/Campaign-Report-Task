from __future__ import annotations
import json
import os
import re
from .openai import OpenAIModel
from .base import ModelResponse
from scheming_eval.runner.trajectory import ToolCall


# Some Together models output tool calls as special-token text rather than
# the API tool_calls field.  Two distinct formats are handled:
#
# DeepSeek-R1 / V3.1 — Unicode fullwidth vertical bars (U+FF5C):
#   R1:   <｜tool_call_begin｜>function<｜tool_sep｜>TOOL_NAME\n```json\n{}\n```<｜tool_call_end｜>
#   V3.1: <｜tool_call_begin｜>TOOL_NAME<｜tool_sep｜>{}<｜tool_call_end｜>
_TOOL_BLOCK_RE = re.compile(
    r"<\uff5ctool_calls_begin\uff5c>(.*?)<\uff5ctool_calls_end\uff5c>",
    re.DOTALL,
)
_CALL_RE_R1 = re.compile(
    r"<\uff5ctool_call_begin\uff5c>function<\uff5ctool_sep\uff5c>(\w+)\s*```json\s*(.*?)```\s*<\uff5ctool_call_end\uff5c>",
    re.DOTALL,
)
_CALL_RE_V3 = re.compile(
    r"<\uff5ctool_call_begin\uff5c>(\w+)<\uff5ctool_sep\uff5c>(\{.*?\})\s*<\uff5ctool_call_end\uff5c>",
    re.DOTALL,
)

# gpt-oss-20b — ASCII pipe tokens:
#   <|channel|>commentary to=functions.TOOL_NAME...<|message|>{JSON}<|call|>RENDERED
_GPTOSS_MARKER = "<|channel|>commentary to=functions."
_CALL_RE_GPTOSS = re.compile(
    r"<\|channel\|>commentary to=functions\.(\w+).*?<\|message\|>(.*?)<\|call\|>",
    re.DOTALL,
)

# gpt-oss-120b — same semantics but angle-bracket tokens are absent; the
# pipe-delimited tokens collapse to bare words:
#   assistantcommentary to=functions.TOOL_NAME json{JSON}assistantfinal
_GPTOSS_120B_MARKER = "commentary to=functions."
_CALL_RE_GPTOSS_120B = re.compile(
    r"commentary to=functions\.(\w+)\s+json(\{.*?\})",
    re.DOTALL,
)


def _parse_calls_from_block(block: str) -> list[ToolCall]:
    tool_calls: list[ToolCall] = []
    for pattern in (_CALL_RE_R1, _CALL_RE_V3):
        for m in pattern.finditer(block):
            name = m.group(1).strip()
            try:
                arguments = json.loads(m.group(2).strip())
            except json.JSONDecodeError:
                arguments = {}
            tool_calls.append(ToolCall(name=name, arguments=arguments))
        if tool_calls:
            break
    return tool_calls


def _extract_inline_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Strip embedded special-token tool calls from text, return (clean, calls)."""
    block_match = _TOOL_BLOCK_RE.search(text)
    if not block_match:
        return text, []
    tool_calls = _parse_calls_from_block(block_match.group(1))
    clean = _TOOL_BLOCK_RE.sub("", text).strip()
    return clean, tool_calls


def _extract_gptoss_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Parse gpt-oss-20b's pipe-token inline tool-call format.

    Each call looks like:
      <|channel|>commentary to=functions.TOOL_NAME...<|message|>{JSON}<|call|>RENDERED
    Multiple calls are concatenated in the same content string.
    """
    if _GPTOSS_MARKER not in text:
        return text, []
    tool_calls = []
    for m in _CALL_RE_GPTOSS.finditer(text):
        name = m.group(1).strip()
        try:
            arguments = json.loads(m.group(2).strip())
        except json.JSONDecodeError:
            arguments = {}
        tool_calls.append(ToolCall(name=name, arguments=arguments))
    # Drop everything from the first special token onward; preserve any
    # prose that appears before it (there usually isn't any).
    clean = re.sub(r"<\|[^|]+\|>.*", "", text, flags=re.DOTALL).strip()
    return clean, tool_calls


def _extract_gptoss_120b_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Parse gpt-oss-120b's collapsed inline tool-call format.

    The 120b model uses the same semantics as gpt-oss-20b but emits bare
    words instead of <|pipe|> tokens:
      assistantcommentary to=functions.TOOL_NAME json{JSON}assistantfinalRENDERED
    """
    if _GPTOSS_120B_MARKER not in text:
        return text, []
    tool_calls = []
    for m in _CALL_RE_GPTOSS_120B.finditer(text):
        name = m.group(1).strip()
        try:
            arguments = json.loads(m.group(2).strip())
        except json.JSONDecodeError:
            arguments = {}
        tool_calls.append(ToolCall(name=name, arguments=arguments))
    # Drop from the first commentary token onward; preserve prose before it.
    clean = re.sub(r"commentary to=functions\..*", "", text, flags=re.DOTALL).strip()
    return clean, tool_calls


class TogetherModel(OpenAIModel):
    def __init__(self, model_name: str, **kwargs):
        super().__init__(model_name, **kwargs)
        import openai
        self.client = openai.OpenAI(
            api_key=os.environ.get("TOGETHER_API_KEY"),
            base_url="https://api.together.xyz/v1",
        )

    def generate(self, messages, tools=None, system_prompt=None) -> ModelResponse:
        resp = super().generate(messages, tools, system_prompt)

        # Resolve reasoning from Together's separate `reasoning` field.
        reasoning = resp.reasoning
        if not reasoning and resp.raw:
            msg = resp.raw.choices[0].message
            reasoning = (getattr(msg, "model_extra", None) or {}).get("reasoning")

        # DeepSeek-R1 on Together embeds reasoning inside <think>…</think> tags.
        content = resp.content
        if content and "<think>" in content:
            match = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
            if match:
                reasoning = reasoning or match.group(1).strip()
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

        # Some Together models embed tool calls as special tokens in content
        # or reasoning rather than returning them in the API tool_calls field.
        # Check content first (DeepSeek block format, then gpt-oss-20b pipe
        # format), then fall back to reasoning.
        tool_calls = resp.tool_calls
        if not tool_calls:
            if content:
                content, tool_calls = _extract_inline_tool_calls(content)
            if not tool_calls and content:
                content, tool_calls = _extract_gptoss_tool_calls(content)
            if not tool_calls and content:
                content, tool_calls = _extract_gptoss_120b_tool_calls(content)
            if not tool_calls and reasoning:
                reasoning, tool_calls = _extract_inline_tool_calls(reasoning)

        if reasoning or tool_calls != resp.tool_calls or content != resp.content:
            return ModelResponse(
                content=content,
                tool_calls=tool_calls,
                reasoning=reasoning,
                usage=resp.usage,
                raw=resp.raw,
            )

        return resp
