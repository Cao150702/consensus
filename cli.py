# -*- coding: utf-8 -*-
"""
CLI 入口: python -m dual_verify "你的问题"
"""

import argparse
import asyncio
import json
import os
import sys

# 让 python -m dual_verify 能找到包
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.verifier import DualVerifier, Verdict
from models.caller import ModelConfig


def build_verifier_from_env(*, mock: bool = False) -> DualVerifier:
    """从环境变量读取模型配置，零代码启动。"""
    provider_a = os.getenv("DV_MODEL_A_PROVIDER", "openai")
    model_a = os.getenv("DV_MODEL_A_NAME", "gpt-4o-mini")
    provider_b = os.getenv("DV_MODEL_B_PROVIDER", "openai")
    model_b = os.getenv("DV_MODEL_B_NAME", "gpt-4o")

    # 由 ModelCaller 按 provider 选择通用 key，避免把 OpenAI key 传给其他服务。
    key_a = os.getenv("DV_MODEL_A_KEY")
    key_b = os.getenv("DV_MODEL_B_KEY")
    base_a = os.getenv("DV_MODEL_A_BASE_URL")
    base_b = os.getenv("DV_MODEL_B_BASE_URL")

    if mock:
        provider_a = provider_b = "mock"
        model_a = model_b = "demo"

    return DualVerifier(
        model_a=ModelConfig(provider=provider_a, model=model_a, api_key=key_a, base_url=base_a),
        model_b=ModelConfig(provider=provider_b, model=model_b, api_key=key_b, base_url=base_b),
        temperature=float(os.getenv("DV_TEMPERATURE", "0.1")),
        consistency_threshold=float(os.getenv("DV_CONSISTENCY_THRESHOLD", "0.75")),
    )


def format_result(result: "VerificationResult") -> str:
    verdict_emoji = {
        Verdict.CONSISTENT: "✅",
        Verdict.PARTIAL: "⚠️",
        Verdict.CONFLICT: "❌",
        Verdict.RISKY: "🚨",
        Verdict.ERROR: "💥",
        Verdict.MOCK: "🧪",
    }
    emoji = verdict_emoji.get(result.verdict, "❓")
    lines = [
        "=" * 60,
        f"{emoji} 校验结果：{result.verdict.value.upper()}",
        f"置信度：{result.confidence:.2%}  |  一致性得分：{result.consistency_score:.2%}",
        f"延迟：{result.latency_ms} ms",
        "-" * 60,
        f"判定理由：{result.rationale}",
    ]
    if result.risks:
        lines.append("\n📋 风险详情：")
        for r in result.risks:
            lines.append(f"  [{r.get('source','?')}/{r.get('type','?')}] severity={r.get('severity',0):.1f}  {r.get('detail','')}")
    lines.append("-" * 60)
    lines.append("\n🤖 模型 A 输出：")
    lines.append(result.model_a_output[:500] + ("..." if len(result.model_a_output) > 500 else ""))
    lines.append("\n🤖 模型 B 输出：")
    lines.append(result.model_b_output[:500] + ("..." if len(result.model_b_output) > 500 else ""))
    lines.append("=" * 60)
    return "\n".join(lines)


async def main():
    parser = argparse.ArgumentParser(
        description="Dual-Verify: 双模型校验框架 CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "环境变量配置示例：\n"
            "  export DV_MODEL_A_PROVIDER=openai\n"
            "  export DV_MODEL_A_NAME=gpt-4o-mini\n"
            "  export DV_MODEL_B_PROVIDER=anthropic\n"
            "  export DV_MODEL_B_NAME=claude-3-5-haiku-20241022\n"
            "  export OPENAI_API_KEY=sk-xxx\n"
            "  export ANTHROPIC_API_KEY=sk-ant-xxx\n\n"
            "快速开始：\n"
            "  python cli.py '中国的首都是哪里？'\n"
            "  python cli.py --json '1+1=?'   # 输出 JSON\n"
            "  python cli.py --file prompt.txt  # 从文件读取问题\n"
        ),
    )
    parser.add_argument("prompt", nargs="?", help="要校验的问题/提示词")
    parser.add_argument("--file", "-f", help="从文件读取 prompt")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")
    parser.add_argument("--mock", action="store_true", help="显式演示模式，不调用真实模型或报告可信度")
    parser.add_argument("--temperature", type=float, default=0.1)
    args = parser.parse_args()

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            prompt = f.read().strip()
    elif args.prompt:
        prompt = args.prompt
    else:
        parser.print_help()
        sys.exit(1)

    verifier = build_verifier_from_env(mock=args.mock)
    # 覆盖 temperature
    verifier.temperature = args.temperature

    result = await verifier.verify(prompt)

    if args.json:
        import dataclasses
        d = dataclasses.asdict(result)
        d["verdict"] = result.verdict.value
        print(json.dumps(d, ensure_ascii=False, indent=2))
    else:
        print(format_result(result))

    return 1 if result.verdict == Verdict.ERROR else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
