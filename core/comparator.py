"""
OutputComparator: 输出一致性比对器
使用多种策略衡量两段文本的一致性。
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher


class OutputComparator:
    """
    支持三种比对策略：
    1. exact_match    — 精确匹配（归一化后）
    2. semantic_sim   — 语义相似度（基于 token 重叠 + 编辑距离）
    3. factual_check  — 事实验点抽取 + 对比
    """

    def compare(self, text_a: str, text_b: str, strategy: str = "hybrid") -> float:
        """
        返回 0.0~1.0 的一致性得分。
        strategy: "exact" | "semantic" | "factual" | "hybrid"
        """
        if strategy == "exact":
            return self._exact_similarity(text_a, text_b)
        elif strategy == "semantic":
            return self._semantic_similarity(text_a, text_b)
        elif strategy == "factual":
            return self._factual_consistency(text_a, text_b)
        elif strategy == "hybrid":
            e = self._exact_similarity(text_a, text_b)
            s = self._semantic_similarity(text_a, text_b)
            f = self._factual_consistency(text_a, text_b)
            # 加权平均，语义为主
            return 0.2 * e + 0.5 * s + 0.3 * f
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def _normalize(self, text: str) -> str:
        import string
        t = text.lower().strip()
        t = re.sub(r"\s+", " ", t)
        # 移除所有中英文标点（含中文引号）
        chinese_punct = "，。！？、；：（）【】《》\u201c\u201d\u2018\u2019"
        all_punct = string.punctuation + chinese_punct
        t = t.translate(str.maketrans("", "", all_punct))
        return t

    def _exact_similarity(self, a: str, b: str) -> float:
        na, nb = self._normalize(a), self._normalize(b)
        if not na and not nb:
            return 1.0
        if not na or not nb:
            return 0.0
        return SequenceMatcher(None, na, nb).ratio()

    def _semantic_similarity(self, a: str, b: str) -> float:
        """基于 token 集合 Jaccard 相似度 + 长度惩罚。"""
        tokens_a = set(self._normalize(a).split())
        tokens_b = set(self._normalize(b).split())
        if not tokens_a and not tokens_b:
            return 1.0
        intersection = tokens_a & tokens_b
        union = tokens_a | tokens_b
        if not union:
            return 1.0
        jaccard = len(intersection) / len(union)

        # 长度惩罚：防止一个极短一个极长却得高分
        len_a, len_b = len(tokens_a), len(tokens_b)
        len_ratio = min(len_a, len_b) / max(len_a, len_b, 1)
        penalty = 0.5 + 0.5 * len_ratio  # 长度差越大，惩罚越重

        return jaccard * penalty

    def _factual_consistency(self, a: str, b: str) -> float:
        """
        简易事实验点对比：
        1. 抽取数字（价格、年份、数量等）
        2. 抽取带「是/为/等于」的判断句
        3. 对比关键点是否一致
        """
        facts_a = self._extract_facts(a)
        facts_b = self._extract_facts(b)
        if not facts_a and not facts_b:
            return 1.0  # 都无明确事实陈述，不扣分
        if not facts_a or not facts_b:
            return 0.3  # 一个有事实另一个没有，低分

        # 数字对比
        nums_a = set(facts_a["numbers"])
        nums_b = set(facts_b["numbers"])
        num_score = 1.0
        if nums_a or nums_b:
            common = nums_a & nums_b
            all_nums = nums_a | nums_b
            num_score = len(common) / len(all_nums) if all_nums else 1.0

        # 关键词判断句对比
        keys_a = set(facts_a["key_claims"])
        keys_b = set(facts_b["key_claims"])
        claim_score = 1.0
        if keys_a or keys_b:
            common_c = keys_a & keys_b
            all_claims = keys_a | keys_b
            claim_score = len(common_c) / len(all_claims) if all_claims else 1.0

        return 0.6 * num_score + 0.4 * claim_score

    def _extract_facts(self, text: str) -> dict:
        numbers = re.findall(r"\d+(?:\.\d+)?", text)
        # 简单抽取「X是Y」「X为Y」句式
        claims = re.findall(r"[\u4e00-\u9fff]+\s*(?:是|为|等于)\s*[\u4e00-\u9fff\d]+", text)
        return {"numbers": numbers, "key_claims": claims}
