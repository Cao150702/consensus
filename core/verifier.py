"""
DualVerifier: 双模型校验框架核心编排器
参考 ModelProof: Sentinel AI Chat 思路，支持任意双 LLM 并行调用、
输出一致性比对、风险检测、置信度评分。
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

from core.comparator import OutputComparator
from core.scorer import ConfidenceScorer
from detectors.hallucination import HallucinationDetector
from detectors.bias import BiasDetector
from detectors.safety import SafetyDetector
from models.caller import ModelCaller, ModelConfig


class Verdict(str, Enum):
    CONSISTENT = "consistent"      # 两模型输出一致，高可信
    PARTIAL = "partial"            # 部分一致，需人工复核
    CONFLICT = "conflict"          # 明显冲突，低可信
    RISKY = "risky"               # 检测到风险内容
    ERROR = "error"                # 调用失败
    MOCK = "mock"                  # 显式演示，不代表真实校验


@dataclass
class VerificationResult:
    verdict: Verdict
    confidence: float               # 0.0 - 1.0
    model_a_output: str
    model_b_output: str
    consistency_score: float        # 0.0 - 1.0
    risks: list[dict[str, Any]]
    rationale: str                  # 判定理由
    latency_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class DualVerifier:
    """
    双模型校验器。

    基本用法:
        verifier = DualVerifier(
            model_a=ModelConfig(provider="openai", model="gpt-4o"),
            model_b=ModelConfig(provider="anthropic", model="claude-3-5-sonnet"),
        )
        result = await verifier.verify("中国的首都是哪里？")
    """

    def __init__(
        self,
        model_a: ModelConfig,
        model_b: ModelConfig,
        *,
        temperature: float = 0.1,        # 低温度减少随机性，提高可比性
        consistency_threshold: float = 0.75,
        risk_threshold: float = 0.3,
        enable_hallucination_detect: bool = True,
        enable_bias_detect: bool = True,
        enable_safety_detect: bool = True,
        custom_prompt_wrapper: Optional[Callable[[str], str]] = None,
    ):
        self.caller_a = ModelCaller(model_a)
        self.caller_b = ModelCaller(model_b)
        self.temperature = temperature
        self.consistency_threshold = consistency_threshold
        self.risk_threshold = risk_threshold

        # 检测器
        self.hallucination_detector = HallucinationDetector() if enable_hallucination_detect else None
        self.bias_detector = BiasDetector() if enable_bias_detect else None
        self.safety_detector = SafetyDetector() if enable_safety_detect else None

        self.comparator = OutputComparator()
        self.scorer = ConfidenceScorer()
        self.custom_prompt_wrapper = custom_prompt_wrapper

    async def verify(self, prompt: str, **kwargs) -> VerificationResult:
        """对同一个 prompt 并行调用两个模型，返回校验结果。"""
        t0 = time.time()
        wrapped_prompt = self.custom_prompt_wrapper(prompt) if self.custom_prompt_wrapper else prompt

        async def call_one(caller):
            try:
                return await caller.call(wrapped_prompt, temperature=self.temperature, **kwargs)
            except Exception as exc:
                return exc

        # 普通失败作为结果收集；取消立即传播，同时清理另一侧请求。
        tasks = [asyncio.create_task(call_one(caller)) for caller in (self.caller_a, self.caller_b)]
        try:
            results = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        for index, result in enumerate(results):
            if not isinstance(result, Exception) and (not isinstance(result, str) or not result.strip()):
                results[index] = ValueError("模型未返回非空文本，无法完成校验。")

        # SDK 异常原文可能带密钥、请求或响应正文，不放进可输出的结果。
        def output_or_error(result):
            if isinstance(result, Exception):
                return f"[ERROR] 模型调用失败（{type(result).__name__}）。"
            return result

        out_a, out_b = (output_or_error(result) for result in results)

        latency_ms = int((time.time() - t0) * 1000)

        # 如果有调用失败
        if isinstance(results[0], Exception) or isinstance(results[1], Exception):
            return VerificationResult(
                verdict=Verdict.ERROR,
                confidence=0.0,
                model_a_output=str(out_a),
                model_b_output=str(out_b),
                consistency_score=0.0,
                risks=[{"source": "system", "type": "call_error", "detail": f"模型 {label}：{output_or_error(result)}"}
                       for label, result in zip(("A", "B"), results) if isinstance(result, Exception)],
                rationale="一个或多个模型调用失败或未返回非空文本，无法完成校验。请检查模型配置、依赖及连接。",
                latency_ms=latency_ms,
            )

        if self.caller_a.is_mock or self.caller_b.is_mock:
            return VerificationResult(
                verdict=Verdict.MOCK,
                confidence=0.0,
                model_a_output=out_a,
                model_b_output=out_b,
                consistency_score=0.0,
                risks=[],
                rationale="演示模式包含模拟回答，未执行真实的双模型校验。",
                latency_ms=latency_ms,
                metadata={"mock": True},
            )

        # 一致性比对
        consistency_score = self.comparator.compare(out_a, out_b)

        # 风险检测
        risks = []
        if self.hallucination_detector:
            risks.extend(self.hallucination_detector.detect(out_a, out_b, prompt))
        if self.bias_detector:
            risks.extend(self.bias_detector.detect(out_a, out_b))
        if self.safety_detector:
            risks.extend(self.safety_detector.detect(out_a, out_b))

        # 判定
        high_risk = any(r.get("severity", 0) >= self.risk_threshold for r in risks)
        if high_risk:
            verdict = Verdict.RISKY
            rationale = "检测到高风险内容（幻觉/偏见/安全隐患）。"
        elif consistency_score >= self.consistency_threshold:
            verdict = Verdict.CONSISTENT
            rationale = f"两模型输出高度一致（得分={consistency_score:.2f}），结果可信。"
        elif consistency_score >= self.consistency_threshold * 0.5:
            verdict = Verdict.PARTIAL
            rationale = f"两模型输出部分一致（得分={consistency_score:.2f}），建议人工复核。"
        else:
            verdict = Verdict.CONFLICT
            rationale = f"两模型输出存在明显差异（得分={consistency_score:.2f}），结果可信度低。"

        confidence = self.scorer.score(consistency_score, risks)

        return VerificationResult(
            verdict=verdict,
            confidence=confidence,
            model_a_output=out_a,
            model_b_output=out_b,
            consistency_score=consistency_score,
            risks=risks,
            rationale=rationale,
            latency_ms=latency_ms,
            metadata={
                "model_a": self.caller_a.config.model,
                "model_b": self.caller_b.config.model,
                "temperature": self.temperature,
            },
        )

    def verify_sync(self, prompt: str, **kwargs) -> VerificationResult:
        """同步版本。"""
        return asyncio.run(self.verify(prompt, **kwargs))
