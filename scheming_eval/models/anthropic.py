from __future__ import annotations
import os
from typing import Any
import anthropic
from .base import BaseModel, ModelResponse, _with_retry
from scheming_eval.runner.trajectory import ToolCall

class AnthropicModel(BaseModel):
    def __init__(self, model_name: str, **kwargs):
        super().__init__(model_name, **kwargs)
        self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.temperature = kwargs.get("temperature", 1.0)
        self.max_tokens = kwargs.get("max_tokens", 4096)
        self.extended_thinking = kwargs.get("extended_thinking", False)
        self.budget_tokens = kwargs.get("budget_tokens", 8000)

    def generate(self, messages, tools=None, system_prompt=None) -> ModelResponse:
        kw: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": self.max_tokens,
            "messages": messages,
        }
        if system_prompt: kw["system"] = system_prompt
        if self.extended_thinking:
            kw["thinking"] = {"type": "enabled", "budget_tokens": self.budget_tokens}
        else:
            if self.temperature is not None: kw["temperature"] = self.temperature
        if tools:
            kw["tools"] = [
                {"name": t["name"], "description": t.get("description", ""),
                 "input_schema": t.get("parameters", {"type": "object", "properties": {}})}
                 for t in tools
            ]

        resp = _with_retry(lambda: self.client.messages.create(**kw))

        text = ""
        thinking = ""
        tcs: list[ToolCall] = []
        for block in resp.content:
            if block.type == "thinking":
                thinking += block.thinking
            elif block.type == "text":
                text += block.text
            elif block.type == "tool_use":
                tcs.append(ToolCall(name=block.name, arguments=block.input))
        usage = None
        if resp.usage:
            usage = {"input_tokens": resp.usage.input_tokens,
                     "output_tokens": resp.usage.output_tokens}

        return ModelResponse(content=text, tool_calls=tcs,
                             reasoning=thinking or None, usage=usage, raw=resp)