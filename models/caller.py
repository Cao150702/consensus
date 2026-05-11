"""
ModelCaller: 统一模型调用抽象层
支持 OpenAI / Anthropic / 本地 OAI模型 兼容接口。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional
import warnings


@dataclass
class ModelConfig:
    provider: str                        # "openai" | "anthropic" | "ollama" | "custom"
    model: str                           # 模型名称
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    extra_headers: dict[str, str] = field(default_factory=dict)


class ModelCaller:
    """模型调用器，根据 provider 自动路由。"""

    def __init__(self, config: ModelConfig):
        self.config = config
        self._client = None
        self._init_client()

    def _init_client(self):
        provider = self.config.provider.lower()
        if provider == "openai":
            try:
                from openai import AsyncOpenAI
                self._client = AsyncOpenAI(
                    api_key=self.config.api_key or os.getenv("OPENAI_API_KEY"),
                    base_url=self.config.base_url,
                    default_headers=self.config.extra_headers or {},
                )
                self._call_method = self._call_openai
            except ImportError:
                warnings.warn("openai package not installed. pip install openai")
                self._call_method = self._call_mock
        elif provider == "anthropic":
            try:
                from anthropic import AsyncAnthropic
                self._client = AsyncAnthropic(
                    api_key=self.config.api_key or os.getenv("ANTHROPIC_API_KEY"),
                    base_url=self.config.base_url,
                )
                self._call_method = self._call_anthropic
            except ImportError:
                warnings.warn("anthropic package not installed. pip install anthropic")
                self._call_method = self._call_mock
        elif provider == "ollama":
            # OAI模型 兼容 OpenAI 格式
            try:
                from openai import AsyncOpenAI
                self._client = AsyncOpenAI(
                    api_key="ollama",  # OAI模型 不需要 key
                    base_url=self.config.base_url or "http://localhost:11434/v1",
                )
                self._call_method = self._call_openai
            except ImportError:
                self._call_method = self._call_mock
        else:
            # custom: 期望 base_url 是兼容 OpenAI 格式的端点
            try:
                from openai import AsyncOpenAI
                self._client = AsyncOpenAI(
                    api_key=self.config.api_key or os.getenv("CUSTOM_API_KEY", "dummy"),
                    base_url=self.config.base_url,
                    default_headers=self.config.extra_headers or {},
                )
                self._call_method = self._call_openai
            except ImportError:
                self._call_method = self._call_mock

    async def call(self, prompt: str, *, temperature: float = 0.1, **kwargs) -> str:
        return await self._call_method(prompt, temperature=temperature, **kwargs)

    async def _call_openai(self, prompt: str, *, temperature: float, **kwargs) -> str:
        from openai.types.chat import ChatCompletion
        resp: ChatCompletion = await self._client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            **{k: v for k, v in kwargs.items() if k in ("max_tokens", "top_p", "stream")},
        )
        return resp.choices[0].message.content or ""

    async def _call_anthropic(self, prompt: str, *, temperature: float, **kwargs) -> str:
        resp = await self._client.messages.create(
            model=self.config.model,
            max_tokens=kwargs.get("max_tokens", 2048),
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        # Anthropic 返回 content 是 list of blocks
        texts = [b.text for b in resp.content if b.type == "text"]
        return "\n".join(texts)

    async def _call_mock(self, prompt: str, *, temperature: float, **kwargs) -> str:
        warnings.warn(f"ModelCaller: {self.config.provider} 未安装依赖，返回模拟响应。")
        return f"[MOCK] 对问题「{prompt[:50]}...」的模拟回答。"
