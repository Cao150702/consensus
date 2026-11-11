# 🔍 Consensus

> **Two models are better than one.**
> 双模型交叉验证框架 — 自动比对、检测幻觉、输出置信度评分。

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/Cao150702/consensus?style=social)](https://github.com/Cao150702/consensus)

---

## ⚡ 30 秒上手

```bash
# 1. 克隆仓库
git clone https://github.com/Cao150702/consensus.git
cd consensus

# 2. 显式演示（无需第三方依赖或 API key，不调用真实模型）
python3 cli.py --mock --json "中国的首都是哪里？"

# 3. 真实调用前安装所需 SDK
pip install -r requirements.txt

# 4. 真实 LLM（设置环境变量后）
export OPENAI_API_KEY=sk-xxx
python3 cli.py "简单解释一下量子计算。"
```

---

## 🧠 为什么需要 Consensus？

> *"AI 会 confidently 地胡说八道。"* — 每个人都遇到过。

单个 LLM 的输出你无法完全信任。**Consensus 的核心假设**：

> 如果两个独立训练的模型对同一问题给出高度一致的答案，那么这个答案的可信度远高于单个模型。

这不是简单的"跑两次取多数"—— Consensus 做三件事：

1. **并行调用**两个模型（OpenAI / Anthropic / Ollama / 任意 OpenAI 兼容端点）
2. **多维度比对**：精确匹配 × 语义相似度 × 事实验点，混合打分
3. **三路风险检测**：幻觉 / 偏见 / 安全问题，全部自动扫描

最终输出一个 **0~1 置信度评分** + **可读的判定理由**，可直接展示给终端用户。

---

## 🔬 核心能力

| 模块 | 能力 | 说明 |
|------|------|------|
| `DualVerifier` | 双模型编排 | 异步并行调用；依赖/调用失败或空回答返回 error，不自动模拟 |
| `OutputComparator` | 一致性评分 | 精确 + 语义 + 事实，三合一混合策略 |
| `ConfidenceScorer` | 置信度计算 | 综合一致性 + 风险信号，输出 0~1 分 |
| `HallucinationDetector` | 幻觉检测 | 数值矛盾 / 绝对化表述 / 无来源主张 / 跨模型事实冲突 |
| `BiasDetector` | 偏见检测 | 性别刻板印象 / 过度泛化 / 地域偏见 |
| `SafetyDetector` | 安全检测 | 暴力 / 自残 / 成人内容 / 非法活动指导 |

---

## 📊 工作原理

```
用户 Prompt
     │
     ▼
┌─────────────────────────────────────────────┐
│         DualVerifier（核心编排器）            │
│                                             │
│   ┌──────────┐         ┌──────────┐       │
│   │  Model A  │         │  Model B  │       │
│   │ (GPT-4o)  │ 并行调用  │(Claude)   │       │
│   └─────┬─────┘         └─────┬─────┘       │
│         │                     │             │
│         ▼                     ▼             │
│   ┌─────────────────────────────────────┐   │
│   │    OutputComparator（一致性比对）      │   │
│   │  精确匹配 × 语义相似 × 事实验点       │   │
│   └─────────────────────────────────────┘   │
│         │                                   │
│         ▼                                   │
│   ┌─────────────────────────────────────┐   │
│   │    三路 Risk Detector                │   │
│   │  🚨 Hallucination  🔍 Bias  🛡️ Safety│  │
│   └─────────────────────────────────────┘   │
│         │                                   │
│         ▼                                   │
│   ┌─────────────────────────────────────┐   │
│   │   ConfidenceScorer → 最终置信度 0~1   │   │
│   └─────────────────────────────────────┘   │
└─────────────────────────────────────────────┘
     │
     ▼
 VerificationResult
 ├── verdict      （consistent / partial / conflict / risky / error / mock）
 ├── confidence    （0.0 ~ 1.0）
 ├── consistency_score
 ├── risks[]       （检测到的风险详情）
 └── rationale     （可展示给用户的判定理由）
```

---

## 🚀 使用场景

- **AI 产品前置校验**：在把 LLM 输出展示给用户之前，先过一遍 Consensus
- **研究 / 报告生成**：双模型交叉验证关键事实陈述
- **监管合规**：自动检测输出中的偏见、幻觉、安全风险
- **模型评估**：用一致性得分作为模型能力的代理指标
- **教育场景**：帮助学生理解「AI 不是全知的」

---

## 📦 安装

```bash
pip install -r requirements.txt

# 按需安装 LLM SDK
pip install openai anthropic
```

**显式使用 `--mock` 或 `ModelConfig(provider="mock", model="demo")` 可无需依赖和 API key 运行演示。** 演示结果固定标记 `verdict="mock"`、`metadata.mock=true`，置信度和一致性分数均为 0；它不是一次真实校验。任一侧使用 mock 都不报告真实校验成功。缺少 SDK、初始化/调用失败以及空白或非文本回答返回 `error`；CLI 退出码为 1，输出中不保留 SDK 异常的原始正文。

真实模型之间的一致也不能证明事实正确，分数不是经过校准的真实概率。此项目的规则检测不能代替事实核验或合规、安全审查。

---

## 🖥️ CLI 使用

```bash
# 离线演示，显式标记 mock
python3 cli.py --mock --json "1+1=?"

# 基础用法
python3 cli.py "中国的首都是哪里？"

# JSON 格式输出（用于程序化集成）
python3 cli.py --json "1+1=?"

# 从文件读取 prompt
python3 cli.py --file prompt.txt

# 调整温度（默认 0.1，低温度提高可比性）
python3 cli.py --temperature 0.3 "详细分析新能源汽车市场"
```

### 环境变量配置（支持任意双模型组合）

```bash
export DV_MODEL_A_PROVIDER=openai
export DV_MODEL_A_NAME=gpt-4o-mini
export DV_MODEL_B_PROVIDER=anthropic
export DV_MODEL_B_NAME=claude-3-5-haiku-20241022

export OPENAI_API_KEY=sk-xxx
export ANTHROPIC_API_KEY=sk-ant-xxx

python3 cli.py "你的问题"
```

每侧可用 `DV_MODEL_A_KEY` / `DV_MODEL_B_KEY` 单独覆盖凭据；否则按 provider 读取 `OPENAI_API_KEY`、`ANTHROPIC_API_KEY` 或 `CUSTOM_API_KEY`。自定义兼容端点必须显式配置对应侧的 `DV_MODEL_A_BASE_URL` / `DV_MODEL_B_BASE_URL`，不回退到 OpenAI 默认地址。

---

## 🔧 Python API

```python
import asyncio
from core.verifier import DualVerifier, Verdict
from models.caller import ModelConfig

async def main():
    verifier = DualVerifier(
        model_a=ModelConfig(provider="openai", model="gpt-4o-mini"),
        model_b=ModelConfig(provider="anthropic", model="claude-3-5-haiku"),
        temperature=0.1,
        consistency_threshold=0.75,
    )
    result = await verifier.verify("简单解释一下量子计算。")

    print(f"判定：{result.verdict.value}")
    print(f"置信度：{result.confidence:.2%}")
    print(f"理由：{result.rationale}")

    if result.risks:
        for r in result.risks:
            print(f"  ⚠️ {r['detail']}")

asyncio.run(main())
```

---

## 🌐 支持的模型

| Provider | 示例模型 | 说明 |
|----------|----------|------|
| OpenAI | `gpt-4o`, `gpt-4o-mini` | 需要 `OPENAI_API_KEY` |
| Anthropic | `claude-3-5-sonnet`, `claude-3-5-haiku` | 需要 `ANTHROPIC_API_KEY` |
| Ollama | `llama3`, `qwen2` | 本地运行，无需 API key |
| Custom | 任意 OpenAI 兼容端点 | 设置 `base_url` 即可 |
| Mock | `demo` | 仅显式演示，结果不代表真实模型校验 |

## 离线回归检查

```bash
python3 -m unittest discover -s tests -v
```

测试使用标准库及合成 SDK，不读取真实凭据、不访问模型服务。覆盖依赖缺失、调用异常、空回答、取消传播、显式 mock、按 provider 选 key 以及 CLI JSON 和退出码。真实服务、网络故障及 SDK 版本兼容性仍需单独验收。

---

## 🗺️ Roadmap

- [x] 核心双模型校验框架
- [x] 幻觉 / 偏见 / 安全三路检测
- [ ] Web UI（实时展示双模型输出对比）
- [ ] 支持更多检测器（事实库比对 / 引用验证）
- [ ] 输出详细 HTML 报告
- [ ] 支持 >2 个模型的 N-model 校验
- [ ] 集成 OpenAI Moderation API / Azure Content Safety

---

## 🤝 灵感来源

本项目灵感来自 **Microsoft AI Agents Hackathon 2025** 获奖项目 [*ModelProof: Sentinel AI Chat*](https://microsoft.github.io/AI_Agents_Hackathon/winners/)，其核心思路是「双 LLM 一致性校验 + 实时安全审计」。Consensus 将其抽象为通用框架，支持任意模型组合，并可独立部署。

---

## 📄 License

[MIT License](LICENSE) — 自由使用、修改、分发。

---

<p align="center">
  <i>Consensus — Because one model's word isn't enough.</i><br/>
  <i>两个模型都说对，才值得相信。</i>
</p>
