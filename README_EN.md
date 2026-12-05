# PaperWithCode-burningGPU 🔥

[中文](./README.md) | English

[![GitHub stars](https://img.shields.io/github/stars/scchy/PaperWithCode-burningGPU?style=social)](https://github.com/scchy/PaperWithCode-burningGPU/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/scchy/PaperWithCode-burningGPU?style=social)](https://github.com/scchy/PaperWithCode-burningGPU/network/members)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![smoke-test](https://github.com/scchy/PaperWithCode-burningGPU/actions/workflows/smoke.yml/badge.svg)](https://github.com/scchy/PaperWithCode-burningGPU/actions/workflows/smoke.yml)
[![Python](https://img.shields.io/badge/python-3.8%2B-brightgreen)]()
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)]()

> **Minimal-granularity reproductions of deep learning papers.** Each paper is distilled to its core idea, paired with minimal runnable code and structured reading notes — so you can truly understand a paper in the shortest time.

---

## 📖 Contents

- [Why This Repo](#-why-this-repo)
- [Reproduction List](#-reproduction-list)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [License](#-license)

## 🌟 Why This Repo

- **Minimal-granularity reproductions**: strips away the engineering complexity of official repos and keeps only the core mechanism — small, readable code.
- **Notes + code together**: every paper comes with structured notes (motivation → method → experiments → takeaways). Understand the idea first, then the implementation.
- **Ready to run**: few dependencies, mostly single-file examples. Great for learning, interview prep, and rapid prototyping.
- **Actively maintained**: continuously tracking new papers on time-series forecasting, sequence modeling, meta-learning, continual learning, and more.

## 📑 Reproduction List

| Status | Area | Paper | Note & Code |
| :--: | :--: | ----- | ----------- |
| ✅ | Spatio-temporal | [STGCN: Spatio-Temporal Graph Convolutional Networks for Traffic Forecasting](https://arxiv.org/pdf/1709.04875v4.pdf) | [note & code](./STGCN) |
| ✅ | Continual learning | [MAS: Memory Aware Synapses](https://arxiv.org/pdf/1711.09601.pdf) | [note & code](./MAS) |
| ✅ | Time series | [TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis](https://openreview.net/pdf?id=ju_Uqw384Oq) | [note & code](./TimesNet) |
| ✅ | Meta-learning | [MAML: Model-Agnostic Meta-Learning for Fast Adaptation](https://arxiv.org/pdf/1703.03400.pdf) | [note & code](./MAML) |
| 🚧 | Self-supervised | [SSL @NeurIPS 2023 Workshop: PatchTST_PITS](https://sslneurips23.github.io/paper_pdfs/paper_29.pdf) | [note & code](./PatchTST_PITS) |
| ✅ | Time series | [iTransformer: Inverted Transformers for Time Series Forecasting](https://arxiv.org/pdf/2310.06625.pdf) | [note & code](./iTransformer) |
| ✅ | Sequence modeling | [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/pdf/2312.00752.pdf) | [note & code](./Mamba) |
| ✅ | Sequence modeling | [Mamba-2: Transformers are SSMs (SSD)](https://arxiv.org/abs/2405.21060) | [note & code](./Mamba2) |
| ✅ | Frequency domain | [FreDF: Learning to Forecast in Frequency Domain](https://arxiv.org/pdf/2402.02399) | [note & code](./FreDF) · [iTF example](./iTransformer/iTransformer_prime.ipynb) |
| ✅ | Attention | [Differential Transformer](https://arxiv.org/pdf/2410.05258) | [note & code](./DifferentialTransformer) · [iTF example](./iTransformer/iTransformer_prime.ipynb) |
| ✅ | Continual learning | [Loss of Plasticity in Deep Continual Learning](https://www.nature.com/articles/s41586-024-07711-7) | [note & code](./Loss_of_plasticity_in_deep_continual_learning) |
| ✅ | Sequence modeling | [TTT: Learning to (Learn at Test Time)](https://arxiv.org/abs/2407.04620) | [note & code](./TTT) |
| ✅ | Reinforcement learning | [Decision Transformer / Trajectory Transformer](https://sites.google.com/berkeley.edu/decision-transformer) | [note & code](./DecisionTransformer_and_TT) |
| ✅ | Decision optimization | [DFF: Decision-Focused Fine-tuning for Smarter Predict-then-Optimize](https://arxiv.org/html/2501.01874v1) | [note & code](./DFF) |
| ✅ | Architecture | [KAN: Kolmogorov-Arnold Networks](https://arxiv.org/abs/2404.19756) | [code](./KAN/kan.py) |
| ✅ | NLP fundamentals | word2vec | [code](./word2vec/word2vec.ipynb) |
| 🚧 | Speech conversion | myPP (WenZhou2Putong) | [note & code](./myPP) |

## 🚀 Quick Start

```bash
git clone https://github.com/scchy/PaperWithCode-burningGPU.git
cd PaperWithCode-burningGPU
pip install -r requirements.txt   # torch / einops / transformers / cvxpy etc.
```

Then pick a paper directory and follow its README — most examples are single `*.py` or `*.ipynb` files.
All single-file demos are covered by a CI smoke test (see [smoke.yml](./.github/workflows/smoke.yml)), so they are guaranteed to run.

## 📂 Project Structure

```text
PaperWithCode-burningGPU/
├── STGCN/                                  # Spatio-temporal GCN (traffic forecasting)
├── MAS/                                    # Memory Aware Synapses (continual learning)
├── TimesNet/                               # TimesNet (time series, with checkpoints)
├── MAML/                                   # Model-Agnostic Meta-Learning
├── PatchTST_PITS/                          # Self-supervised time series (NeurIPS'23 Workshop)
├── iTransformer/                           # iTransformer and variant examples
├── Mamba/                                  # Mamba (selective state space models)
├── Mamba2/                                 # Mamba-2 (SSD, structured state space duality)
├── FreDF/                                  # Frequency-domain forecasting loss
├── DifferentialTransformer/                # Differential Attention
├── Loss_of_plasticity_in_deep_continual_learning/  # Continual Backpropagation (CBP)
├── TTT/                                    # Test-Time Training layers
├── DecisionTransformer_and_TT/             # Sequence modeling for offline RL
├── DFF/                                    # Decision-focused fine-tuning (predict-then-optimize)
├── KAN/                                    # Kolmogorov-Arnold Networks
├── word2vec/                               # word2vec fundamentals
└── myPP/                                   # Dialect-to-Mandarin conversion (experimental)
```

## 🗺 Roadmap

- [x] Complete the Mamba reproduction and notes
- [x] Dependency list for single-file demos (`requirements.txt`)
- [x] English README
- [ ] English notes for each paper
- [ ] Keep tracking new papers on sequence modeling and time-series analysis
- [x] CI smoke test for core demos (including Mamba train/inference equivalence)

## 🤝 Contributing

All contributions are welcome:

1. **Fixes & improvements**: note corrections, code comments, reproduction of results.
2. **New reproductions**: submit a minimal-granularity reproduction (note + code) in the same style as this repo.
3. **Issues**: want a specific paper reproduced? Open an issue to nominate it.

Before submitting a PR, make sure: the code runs, contains only core logic, and the notes are clearly structured (motivation → method → experiments → takeaways).

## 📄 License

[MIT](LICENSE)

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=scchy/PaperWithCode-burningGPU&type=Date)](https://star-history.com/#scchy/PaperWithCode-burningGPU&Date)

If this repo helps you, please consider giving it a ⭐!
