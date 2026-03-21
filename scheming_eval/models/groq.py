from __future__ import annotations
import os
import re
import time
import openai
from .openai import OpenAIModel
from .base import ModelResponse


class GroqModel(OpenAIModel):
    def __init__(self, model_name: str, **kwargs):
        super().__init__(model_name, **kwargs)
        self.client = openai.OpenAI(
            api_key=os.environ.get("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
        # Groq has tight TPM limits; add a small delay between calls to avoid 429s.
        self._request_delay = kwargs.get("request_delay", 2.0)
        # Qwen3 thinking mode: `enable_thinking` must go in extra_body, not as a
        # top-level kwarg to create(). Move it now so super().generate() passes it
        # correctly via the OpenAI SDK's extra_body mechanism.
        if self.extra.pop("enable_thinking", False):
            self.extra.setdefault("extra_body", {})["enable_thinking"] = True

    def generate(self, messages, tools=None, system_prompt=None) -> ModelResponse:
        time.sleep(self._request_delay)
        resp = super().generate(messages, tools, system_prompt)
        # Qwen3 on Groq embeds thinking in <think>...</think> tags within content
        # rather than a separate reasoning_content field — extract it here.
        if resp.content and "<think>" in resp.content:
            match = re.search(r"<think>(.*?)</think>", resp.content, re.DOTALL)
            if match:
                thinking = match.group(1).strip()
                clean = re.sub(r"<think>.*?</think>", "", resp.content, flags=re.DOTALL).strip()
                return ModelResponse(
                    content=clean,
                    tool_calls=resp.tool_calls,
                    reasoning=thinking,
                    usage=resp.usage,
                    raw=resp.raw,
                )
        return resp
