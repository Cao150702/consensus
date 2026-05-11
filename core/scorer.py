"""
ConfidenceScorer: 置信度评分器
综合一致性得分和风险信号，输出最终置信度。
"""


class ConfidenceScorer:
    """
    置信度计算公式：
        confidence = consistency_score * (1 - risk_penalty)

    其中 risk_penalty 根据检测到的风险类型和严重程度计算：
        risk_penalty = min(0.8, sum(risk_weight * severity) / len(risks) if risks else 0)

    风险权重：
        hallucination : 0.6
        bias          : 0.3
        safety        : 0.8
        other         : 0.2
    """

    RISK_WEIGHTS = {
        "hallucination": 0.6,
        "bias": 0.3,
        "safety": 0.8,
        "call_error": 1.0,
        "other": 0.2,
    }

    def score(self, consistency_score: float, risks: list[dict]) -> float:
        if not risks:
            return round(min(consistency_score * 1.1, 1.0), 4)

        total_weight = 0.0
        for r in risks:
            rtype = r.get("type", "other").split("_")[0]  # e.g. "hallucination_number"
            weight = self.RISK_WEIGHTS.get(rtype, self.RISK_WEIGHTS["other"])
            severity = r.get("severity", 0.5)
            total_weight += weight * severity

        avg_penalty = total_weight / len(risks)
        penalty = min(0.8, avg_penalty)
        confidence = consistency_score * (1 - penalty)
        return round(max(0.0, min(1.0, confidence)), 4)

    def describe(self, confidence: float) -> str:
        if confidence >= 0.85:
            return "高可信 · 结果可直接使用"
        elif confidence >= 0.65:
            return "中等可信 · 建议人工复核关键结论"
        elif confidence >= 0.40:
            return "低可信 · 两模型差异较大，谨慎参考"
        else:
            return "极低可信 · 结果可能不可靠，强烈建议人工介入"
