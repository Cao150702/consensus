"""
ModelCaller: 统一模型调用抽象层
支持 OpenAI / Anthropic / 本地 OAI模型 兼容接口。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    provider: str                        # "openai" | "anthropic" | "ollama" | "custom" | "mock"
    model: str                           # 模型名称
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    extra_headers: dict[str, str] = field(default_factory=dict)


class ModelCaller:
    """模型调用器，根据 provider 自动路由。"""

    def __init__(self, config: ModelConfig):
        self.config = config
        self._client = None
        self._initialization_error = None
        self._call_method = self._call_unavailable
        try:
            self._init_client()
        except ImportError:
            self._initialization_error = "模型 SDK 未安装，请安装所选 provider 的依赖。"
        except Exception as exc:
            # SDK 错误可能包含凭据或请求内容，不将其原文写入结果。
            self._initialization_error = f"模型客户端初始化失败（{type(exc).__name__}），请检查配置。"

    @property
    def is_mock(self) -> bool:
        return self.config.provider.lower() == "mock"

    def _init_client(self):
        provider = self.config.provider.lower()
        if provider == "mock":
            self._call_method = self._call_mock
            return
        if provider not in {"openai", "anthropic", "ollama", "custom"}:
            self._initialization_error = "不支持的模型 provider。"
            return
        if provider == "custom" and not self.config.base_url:
            self._initialization_error = "custom provider 必须显式配置 base_url。"
            return
        if provider == "openai":
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(
                api_key=self.config.api_key or os.getenv("OPENAI_API_KEY"),
                base_url=self.config.base_url,
                default_headers=self.config.extra_headers or {},
            )
            self._call_method = self._call_openai
        elif provider == "anthropic":
            from anthropic import AsyncAnthropic
            self._client = AsyncAnthropic(
                api_key=self.config.api_key or os.getenv("ANTHROPIC_API_KEY"),
                base_url=self.config.base_url,
            )
            self._call_method = self._call_anthropic
        elif provider == "ollama":
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(
                api_key="ollama",
                base_url=self.config.base_url or "http://localhost:11434/v1",
            )
            self._call_method = self._call_openai
        else:
            # custom: 期望 base_url 是兼容 OpenAI 格式的端点
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(
                api_key=self.config.api_key or os.getenv("CUSTOM_API_KEY", "dummy"),
                base_url=self.config.base_url,
                default_headers=self.config.extra_headers or {},
            )
            self._call_method = self._call_openai

    async def call(self, prompt: str, *, temperature: float = 0.1, **kwargs) -> str:
        return await self._call_method(prompt, temperature=temperature, **kwargs)

    async def _call_openai(self, prompt: str, *, temperature: float, **kwargs) -> str:
        resp = await self._client.chat.completions.create(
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
        return f"[MOCK] 对问题「{prompt[:50]}...」的模拟回答。"

    async def _call_unavailable(self, prompt: str, *, temperature: float, **kwargs) -> str:
        raise RuntimeError(self._initialization_error or "模型客户端不可用。")
