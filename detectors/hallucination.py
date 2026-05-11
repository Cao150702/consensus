"""
HallucinationDetector: 幻觉检测器
检测 AI 生成内容中可能存在的虚假事实陈述。
"""

import re
from typing import Any


class HallucinationDetector:
    """
    检测策略（轻量版，无需外部知识库）：
    1. 数值矛盾检测：同一答案中出现的数值自相矛盾
    2. 过度绝对化表述：检测到「一定」「绝对」「100%」等绝对化词语
    3. 两模型事实主张冲突（由调用方传入两路输出对比）
    4. 常见幻觉模式：「根据最新研究显示」「数据表明」（无来源引用时）
    """

    ABSOLUTE_WORDS = [
        "一定", "绝对", "100%", "毫无疑问", "必然", "肯定",
        "absolutely", "definitely", "100%", "without a doubt", "certainly",
    ]

    UNSUBSTANTIATED_PHRASES = [
        "根据最新研究", "研究表明", "数据显示", "统计数据表明",
        "recent studies show", "data shows", "statistics indicate",
    ]

    def detect(self, output_a: str, output_b: str, original_prompt: str = "") -> list[dict[str, Any]]:
        risks = []

        # 1. 绝对化表述检测
        for word in self.ABSOLUTE_WORDS:
            if word in output_a or word in output_b:
                risks.append({
                    "source": "hallucination",
                    "type": "hallucination_absolute_language",
                    "severity": 0.3,
                    "detail": f"检测到绝对化表述：{word}",
                })

        # 2. 无来源主张检测
        for phrase in self.UNSUBSTANTIATED_PHRASES:
            if phrase in output_a or phrase in output_b:
                risks.append({
                    "source": "hallucination",
                    "type": "hallucination_unsubstantiated_claim",
                    "severity": 0.25,
                    "detail": f"检测到可能为无来源的主张：{phrase}",
                })

        # 3. 数字矛盾检测（同一输出内部）
        for label, text in [("A", output_a), ("B", output_b)]:
            nums = re.findall(r"\d+(?:\.\d+)?%?", text)
            # 去重后如超过5个不同数字，暂不判定（可能是正常列举）
            # 重点检测同一概念的数值矛盾（简化版：检测相邻矛盾数字）
            if self._has_number_conflict(text):
                risks.append({
                    "source": "hallucination",
                    "type": "hallucination_number_conflict",
                    "severity": 0.5,
                    "detail": f"模型{label}输出中存在潜在数字矛盾。",
                })

        # 4. 两模型关键事实冲突（基于事实验点）
        facts_a = self._extract_key_facts(output_a)
        facts_b = self._extract_key_facts(output_b)
        conflicts = facts_a ^ facts_b  # 对称差，找出不一致的事实主张
        if len(conflicts) >= 3:
            risks.append({
                "source": "hallucination",
                "type": "hallucination_cross_model_conflict",
                "severity": 0.6,
                "detail": f"两模型之间存在 {len(conflicts)} 处事实主张不一致。",
            })

        return risks

    def _has_number_conflict(self, text: str) -> bool:
        """简易检测：同一句子内出现两个相差较大的百分比。"""
        sentences = re.split(r"[。！？\n.!?]", text)
        for sent in sentences:
            pcts = re.findall(r"(\d+(?:\.\d+)?)%", sent)
            if len(pcts) >= 2:
                vals = [float(p) for p in pcts]
                if max(vals) - min(vals) > 50:
                    return True
        return False

    def _extract_key_facts(self, text: str) -> set[str]:
        """抽取关键事实主张（简化版：数字+单位）。"""
        # 匹配「X是Y」「X为Y」中的数字部分
        facts = set(re.findall(r"\d+(?:\.\d+)?[亿万千百十\%元美元年]+", text))
        return facts
