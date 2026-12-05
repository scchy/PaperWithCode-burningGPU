# Mamba: Linear-Time Sequence Modeling with Selective State Spaces

中文 | [English](./README_EN.md)

- Paper Link: [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/pdf/2312.00752.pdf)
- Author's code: [https://github.com/state-spaces/mamba](https://github.com/state-spaces/mamba)

## 1- Summary

Transformer 的注意力机制在长序列上是 $O(L^2)$ 的复杂度，且推理时无法通过 KV-cache 以外的方式压缩状态。
Mamba 的出发点：找到一个兼具 **线性复杂度** 与 **Transformer 级性能** 的序列模型。

Mamba（Selective State Space Model, S6）：
- 在 SSM（State Space Model, S4 系）的基础上，让 SSM 参数 $\Delta, B, C$ 随输入变化（selective），从而具备「基于内容的记忆筛选能力」。
- 由于参数随输入变化，无法再用卷积加速，于是改用 **hardware-aware selective scan**（并行前缀扫描）实现 $O(L)$ 复杂度。
- 长上下文下性能显著优于 Mamba 类纯 SSM 之外的结构难以企及（见论文 Table），序列越长预测困惑度越低。

## 2- Introduction

背景：
- 1st. 序列建模的两大主流：RNN（有状态、线性复杂度，但表达能力弱、难以并行）与 Transformer（强表达，但 $O(L^2)$）。
- 2ed. S4 系模型用「连续时间系统离散化」得到线性复杂度的序列模型，但参数是输入无关的（LTI），对离散、信息密集的序列（如文本）建模能力受限。

Contributions:
- 1st. **Selective SSM（S6）**：让 $B, C, \Delta$ 成为输入的函数，模型可以「选择」哪些信息进入隐藏状态、哪些忽略。
- 2ed. **Selective scan**：hardware-aware 的并行实现，在 GPU 上达到接近理论极限的吞吐。
- 3rd. 在语言、基因组、音频等任务上，训练与推理都达到与 Transformer 可比或更优的水平，且上下文线性扩展。

## 3- Method

### 3.1 SSM 与离散化

连续系统：$h'(t) = A h(t) + B x(t),\ y(t) = C h(t)$。

零阶保持（ZOH）离散化（步长 $\Delta$）：
$$\bar{A} = \exp(\Delta A),\quad \bar{B} = (\Delta A)^{-1}(\exp(\Delta A) - I)\Delta B \approx \Delta B$$

递推形式：$h_t = \bar{A} h_{t-1} + \bar{B} x_t,\quad y_t = C h_t$。

### 3.2 Selective（输入相关参数）

核心改变：$B, C, \Delta$ 不再固定，而是由当前输入 $x_t$ 经线性层得到：
- $B = fc_2(x)$，$C = fc_3(x)$，$\Delta = softplus(fc_1(x))$
- 这让模型在每个时间步可以「重写」状态转移规律，相当于给 SSM 加上了注意力般的输入筛选能力，但保持了 $O(L)$ 复杂度。

代价：$\bar{A}, \bar{B}$ 随时间步变化，无法用固定卷积核加速，只能顺序扫描——论文用 GPU kernel 上的并行 scan 解决效率问题。

### 3.3 Mamba Block 结构

```
x -> RMSNorm -> in_proj(2*d_model) -> causal conv1d -> SiLU
             -> S6 (selective scan) -> SiLU
x -> SiLU(D(x))                          (residual/gating branch)
x_out = out_proj(x_ssm * x_residual)
```

对应本仓库两个实现：

- `code/mamba.py` — 教学版：S6 的离散化与递推全部用 `einsum` 显式展开，逐步对应论文公式。
  ```python
  dA = torch.exp(torch.einsum('bld,dn->bldn', delta, A))   # A̅ = exp(ΔA)
  dB = torch.einsum('bld,bln->bldn', delta, B)             # B̅ ≈ ΔB
  h  = einsum('bldn,bldn->bldn', dA, h) + x[...,None] * dB # h_t = A̅h_{t-1} + B̅x_t
  y  = einsum('bln,bldn->bld', C, h)                       # y_t = C h_t
  ```
- `code/mamba_simple.py` — 工程版：对齐官方 `mamba_ssm/modules/mamba_simple.py`，
  - `in_proj` 一次矩阵乘法完成投影（`BLH -> HBL` 的转置技巧避免额外 reshape）；
  - S4D 实数初始化：$A = -\{1,2,\dots,N\}$ 的对数参数化（`A_log`）保证状态衰减稳定；
  - `dt` 的 bias 初始化为 softplus 逆函数，使初始 $\Delta \in [\Delta_{min}, \Delta_{max}]$ 均匀分布；
  - 纯 PyTorch 的参考 selective scan（`_selective_scan`）+ 自回归单步推理（`step`），方便与 fused kernel 版本对照调试。

### 3.4 运行

```bash
cd code
python mamba.py         # 教学版: (256, 100, 8) -> (256, 100, 8)
python mamba_simple.py  # 工程版: (2, 16, 64)  -> (2, 16, 64)
```

依赖：`torch`、`einops`。

## 4- Experiments / 对比要点

- 长序列任务上（如论文中的 32K 上下文评测），Mamba 的困惑度随上下文长度持续下降；纯 SSM 之外的 RNN 在长上下文下难以利用额外信息（与 TTT 论文中的观察一致）。
- 推理：推理时单 token 只需保存 $h$（$(d_{inner}, d_{state})$ 维）与卷积窗口，内存 $O(1)$；Transformer 需要 $O(L)$ 的 KV-cache。

## 5- Conclusion and Future Work

Mamba 证明：把 SSM 的参数变成输入相关的函数后，线性复杂度的序列模型可以在最密集的模态（语言）上逼近甚至超越 Transformer。
Future Work:
- 混合架构（Mamba + 局部注意力）在工程上更常见，值得对比实验。
- selective scan 的自定义 kernel 实现（参考官方 `selective_scan_cuda`）。
