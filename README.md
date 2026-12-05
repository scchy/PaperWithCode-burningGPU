# PaperWithCode-burningGPU 🔥

中文 | [English](./README_EN.md)

[![GitHub stars](https://img.shields.io/github/stars/scchy/PaperWithCode-burningGPU?style=social)](https://github.com/scchy/PaperWithCode-burningGPU/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/scchy/PaperWithCode-burningGPU?style=social)](https://github.com/scchy/PaperWithCode-burningGPU/network/members)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![smoke-test](https://github.com/scchy/PaperWithCode-burningGPU/actions/workflows/smoke.yml/badge.svg)](https://github.com/scchy/PaperWithCode-burningGPU/actions/workflows/smoke.yml)
[![Python](https://img.shields.io/badge/python-3.8%2B-brightgreen)]()
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)]()

> **经典与前沿 Paper 的最小粒度复现**：每篇论文只提炼核心思想，配上可以直接跑的极简代码与详细笔记，帮助你在最短时间内真正读懂一篇论文。
>
> Minimal-granularity reproductions of classic and cutting-edge deep learning papers — core idea distilled, minimal runnable code, and detailed notes for each paper.

---

## 📖 目录

- [为什么选择本仓库](#-为什么选择本仓库)
- [复现列表](#-复现列表)
- [快速开始](#-快速开始)
- [项目结构](#-项目结构)
- [Roadmap](#-roadmap)
- [如何贡献](#-如何贡献)
- [License](#-license)

## 🌟 为什么选择本仓库

- **最小粒度复现**：剥离官方仓库的工程复杂度，只保留论文核心机制，代码量小、可读性强。
- **笔记 + 代码双管齐下**：每篇论文配有结构化的阅读笔记（动机 → 方法 → 实验 → 思考），先懂思想再看实现。
- **即开即用**：依赖少、单文件为主，几分钟即可跑通，适合学习、面试和快速原型。
- **持续更新**：持续跟踪时序预测、序列建模、元学习、持续学习等方向的新论文。

## 📑 复现列表

| 状态 | 领域 | Paper | Note & Code |
| :--: | :--: | ----- | ----------- |
| ✅ | 时空预测 | [STGCN: Spatio-Temporal Graph Convolutional Networks for Traffic Forecasting](https://arxiv.org/pdf/1709.04875v4.pdf) | [note & code](./STGCN) |
| ✅ | 持续学习 | [MAS: Memory Aware Synapses](https://arxiv.org/pdf/1711.09601.pdf) | [note & code](./MAS) |
| ✅ | 时序分析 | [TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis](https://openreview.net/pdf?id=ju_Uqw384Oq) | [note & code](./TimesNet) |
| ✅ | 元学习 | [MAML: Model-Agnostic Meta-Learning for Fast Adaptation](https://arxiv.org/pdf/1703.03400.pdf) | [note & code](./MAML) |
| 🚧 | 自监督 | [SSL @NeurIPS 2023 Workshop: PatchTST_PITS](https://sslneurips23.github.io/paper_pdfs/paper_29.pdf) | [note & code](./PatchTST_PITS) |
| ✅ | 时序预测 | [iTransformer: Inverted Transformers for Time Series Forecasting](https://arxiv.org/pdf/2310.06625.pdf) | [note & code](./iTransformer) |
| ✅ | 序列建模 | [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/pdf/2312.00752.pdf) | [note & code](./Mamba) |
| ✅ | 序列建模 | [Mamba-2: Transformers are SSMs (SSD)](https://arxiv.org/abs/2405.21060) | [note & code](./Mamba2) |
| ✅ | 频域预测 | [FreDF: Learning to Forecast in Frequency Domain](https://arxiv.org/pdf/2402.02399) | [note & code](./FreDF) · [iTF 示例](./iTransformer/iTransformer_prime.ipynb) |
| ✅ | 注意力机制 | [Differential Transformer](https://arxiv.org/pdf/2410.05258) | [note & code](./DifferentialTransformer) · [iTF 示例](./iTransformer/iTransformer_prime.ipynb) |
| ✅ | 持续学习 | [Loss of Plasticity in Deep Continual Learning](https://www.nature.com/articles/s41586-024-07711-7) | [note & code](./Loss_of_plasticity_in_deep_continual_learning) |
| ✅ | 序列建模 | [TTT: Learning to (Learn at Test Time)](https://arxiv.org/abs/2407.04620) | [note & code](./TTT) |
| ✅ | 强化学习 | [Decision Transformer / Trajectory Transformer](https://sites.google.com/berkeley.edu/decision-transformer) | [note & code](./DecisionTransformer_and_TT) |
| ✅ | 决策优化 | [DFF: Decision-Focused Fine-tuning for Smarter Predict-then-Optimize](https://arxiv.org/html/2501.01874v1) | [note & code](./DFF) |
| ✅ | 网络结构 | [KAN: Kolmogorov-Arnold Networks](https://arxiv.org/abs/2404.19756) | [code](./KAN/kan.py) |
| ✅ | NLP 基础 | word2vec | [code](./word2vec/word2vec.ipynb) |
| 🚧 | 语音转换 | myPP (WenZhou2Putong) | [note & code](./myPP) |

## 🚀 快速开始

```bash
git clone https://github.com/scchy/PaperWithCode-burningGPU.git
cd PaperWithCode-burningGPU
pip install -r requirements.txt   # torch / einops / transformers / cvxpy 等
```

然后进入感兴趣的论文目录，按各自 README 运行示例（多数为单文件 `*.py` 或 `*.ipynb`）。
所有单文件 demo 都已纳入 CI smoke test（见 [smoke.yml](./.github/workflows/smoke.yml)），保证随时可跑。

## 📂 项目结构

```text
PaperWithCode-burningGPU/
├── STGCN/                                  # 时空图卷积网络（交通预测）
├── MAS/                                    # 记忆感知突触（持续学习）
├── TimesNet/                               # TimesNet（时序分析，含 checkpoints）
├── MAML/                                   # 模型无关元学习
├── PatchTST_PITS/                          # 自监督时序（NeurIPS'23 Workshop）
├── iTransformer/                           # iTransformer 及其变体示例
├── Mamba/                                  # Mamba（选择性状态空间模型）
├── Mamba2/                                 # Mamba-2（SSD，结构化状态空间对偶）
├── FreDF/                                  # 频域预测损失
├── DifferentialTransformer/                # Differential Attention
├── Loss_of_plasticity_in_deep_continual_learning/  # CBP 持续反向传播
├── TTT/                                    # Test-Time Training 层
├── DecisionTransformer_and_TT/             # 离线强化学习的序列建模
├── DFF/                                    # 决策导向微调（predict-then-optimize）
├── KAN/                                    # Kolmogorov-Arnold Networks
├── word2vec/                               # word2vec 基础
└── myPP/                                   # 方言转普通话（实验性）
```

## 🗺 Roadmap

- [x] Mamba 完整复现与笔记补全
- [x] 为单文件 demo 补充依赖清单（`requirements.txt`）
- [x] 英文版 README，降低国际读者门槛
- [ ] 持续跟踪序列建模与时序分析方向的新论文
- [x] CI：对核心 demo 跑 smoke test（含 Mamba 训练/推理等价性断言）

## 🤝 如何贡献

欢迎任何形式的贡献：

1. **修正与补充**：笔记勘误、代码注释、实验结果复现。
2. **新增复现**：提交最小粒度复现（note + code），保持与本仓库同样的风格。
3. **提 Issue**：想看哪篇论文的复现，直接开 Issue 提名。

提交 PR 前请确保：代码可运行、只包含核心逻辑、笔记结构清晰（动机 → 方法 → 实验 → 思考）。

## 📄 License

[MIT](LICENSE)

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=scchy/PaperWithCode-burningGPU&type=Date)](https://star-history.com/#scchy/PaperWithCode-burningGPU&Date)

如果这个仓库对你有帮助，欢迎点个 ⭐ 支持一下！
