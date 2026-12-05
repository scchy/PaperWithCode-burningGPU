# Mamba-2: Transformers are SSMs (Structured State Space Duality)

中文 | [English](./README_EN.md)

- Paper Link: [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060) (ICML 2024)
- Author's code: [https://github.com/state-spaces/mamba](https://github.com/state-spaces/mamba)（`mamba_ssm/modules/mamba2.py`）
- 前置阅读：[Mamba (S6)](../Mamba/README.md)

## 1- Summary

Mamba-1 (S6) 的选择性参数让 SSM 有了基于内容的记忆筛选能力，但选择性 scan 是**顺序核**，难以吃满以 matmul（tensor core）为主的现代加速器。
Mamba-2 的出发点：**证明选择性 SSM 与线性注意力在数学上是对偶的**，从而让 SSM 的训练也能写成矩阵乘并行。

- 提出 **SSD (Structured State Space Duality)** 框架：SSM 的递推形式 ↔ 线性注意力的矩阵形式，两者是同一个**结构化半可分离矩阵 (semiseparable matrix)** 的不同块分解；
- 由此得到 **chunked SSD 算法**：序列切块，块内用矩阵形式（matmul 并行），块间用递归传状态——兼具 RNN 的 $O(1)$ 状态与注意力的并行训练；
- 基于该核的 **Mamba-2** 架构：参数化更简化（$A$ 为每头标量、$B/C$ 跨头共享），论文报告核心层比 Mamba-1 快 **2–8×**，语言建模保持与 Transformer 竞争力，且状态可比 Mamba-1 大 8×。

## 2- Introduction

背景：
- 1st. Mamba-1 用 hardware-aware selective scan 解决了「参数随输入变化后无法卷积加速」的问题，但 scan 本质是顺序的，与 matmul 为主的 GPU 生态不匹配；
- 2ed. 另一大家族——线性注意力（RetNet、RWKV、Gated Attention、TTT 等）——训练时可写成 matmul，但它们与 SSM 的关系此前没有被系统刻画。

Contributions:
- 1st. **理论**：建立 SSM 与注意力变体的统一对偶框架，连接两者的是结构化半可分离矩阵的不同分解方式；
- 2ed. **算法**：SSD chunked 算法（块内 matmul + 块间递归），比 Mamba-1 的选择性 scan 快 2–8×；
- 3rd. **架构**：Mamba-2 block，简化 SSD 参数化后训练吞吐提升、语言建模与同规模 Transformer 相当，并支撑大 8× 的状态。

## 3- Method

### 3.1 从 S6 到 SSD：标量化参数

对偶成立的前提是把 S6 的参数进一步结构化：

- $A$ 退化为**每头一个标量**：$A = a \cdot I$（Mamba-1 是 $(d_{inner}, N)$ 稠密矩阵）；
- $B, C$ **跨头共享**（`ngroups` 分组，默认 1，类比注意力的 MQA/GQA）；
- 丢掉 ZOH 的 $1/a$ 修正因子：$\bar{B} \approx \Delta B$。

递推形式（SSD 核，每头独立、$p$ = headdim）：

$$h_t = \exp(\Delta_t a)\, h_{t-1} + \Delta_t B_t \otimes x_t, \qquad y_t = C_t^\top h_t$$

### 3.2 对偶形式：SSM = 带衰减 mask 的线性注意力

把递推按时间展开，令 $S_t = \sum_{u \le t} \Delta_u a$（对数衰减的累积和）：

$$y_i = \sum_{j \le i} \underbrace{(C_i^\top B_j)}_{QK^\top} \cdot \underbrace{\exp(S_i - S_j)}_{衰减\, mask} \cdot \Delta_j\, x_j$$

写成矩阵形式：

$$Y = (M \circ C B^\top)\, X \quad\Longleftrightarrow\quad \text{linear attention: } y = ((QK^\top) \circ M)\, V$$

- $Q = C$，$K = B$，$V = \Delta \circ X$，$M$ 是「下三角 × 衰减」的结构化 mask；
- Mamba-1 只能递归（顺序 scan）；Mamba-2 的矩阵形式可以整段 matmul——这就是标题「Transformers are SSMs」的含义：**同一个序列变换层，两种等价算法**；
- 论文把对角项 $j = i$ 单独拆出（对应 D-skip），本仓库实现统一放进 mask，数值等价（`code/ssd.py` 用 float64 断言到 1e-15）。

### 3.3 Chunked SSD：块内 matmul + 块间递归

整段矩阵形式的 mask 是 $O(L^2)$ 内存；实际算法按 `chunk_size` 分块（论文附录 Algorithm 2）：

```text
for each chunk:                              # 块长 Lc
    S = cumsum(Δ·a)   within chunk           # (b, Lc, h) 块内累积对数衰减
 ① y_inter  = exp(S) · (C · G)              # 上一块传来的状态 G 的贡献（递归侧）
 ② y_intra  = (M ∘ CBᵀ) · (Δ∘X)             # 块内 masked matmul（注意力侧）
 ③ G ← exp(S_end)·G + Σⱼ exp(S_end−Sⱼ)·Δⱼ·Bⱼ·xⱼ   # 更新状态传给下一块
```

- 状态仍是 $O(N)$（RNN 侧），训练主干全是 matmul（注意力侧）；
- 训练用矩阵形式、推理用递归形式，两头数值等价——与 Mamba-1 的 train/inference 等价性同款思想，但 Mamba-2 把「矩阵形式」显式拿到了训练里。

### 3.4 Mamba-2 Block：与 Mamba-1 的差异

| | Mamba-1 (S6) | Mamba-2 (SSD) |
|---|---|---|
| $A$ | $(d_{inner}, N)$ 稠密，S4D 实数初始化 | 每头标量 $a$，$\log(\text{Uniform}(1,16))$ 初始化 |
| $B, C$ | 每通道独立（post-conv 的 `x_proj`） | 跨头共享 `ngroups` 组，**与 x 一起过因果卷积** |
| $\Delta$ | 低秩投影（`dt_rank`） | 每头一个标量（`dt_bias` + softplus） |
| 训练核 | selective scan（顺序） | chunked SSD（块内 matmul） |
| 门控 | $y \cdot \mathrm{SiLU}(z)$ | $\mathrm{RMSNorm}(y) \cdot \mathrm{SiLU}(z)$ |
| $D$ skip | 每通道 | 每头 |
| 默认 `d_state` | 16 | 128（$B/C$ 共享 → 同算力下状态大 8×） |

block 数据流（对齐官方 `mamba2.py`，投影顺序 `[z, x, B, C, dt]`）：

```text
u -> in_proj -> [z, xBC, dt]               # 一次投影
xBC -> causal conv1d (x, B, C 一起卷积) -> SiLU
dt -> softplus(dt + dt_bias)
y = chunked_SSD(x, dt, A, B, C)            # 3.3 的算法
y += D ⊗ x
y = RMSNorm(y) * SiLU(z)
out = out_proj(y)
```

### 3.5 代码与运行

- `code/ssd.py` — **教学版**：SSD 的三种形式（递归 scan / 对偶矩阵 / chunked）逐行对应公式，`__main__` 用 float64 断言三者两两等价，并对比长序列上 scan 与 chunked 的吞吐：
  ```python
  S = cumsum(delta * A, dim=1)                        # S_i = Σ Δ a
  decay = exp((S_i − S_j).masked_fill(j > i, -inf))   # log 空间先 mask 防 exp 溢出
  M = (C @ B.T)[..., None] * decay * Δ_j              # 结构化 mask 的 "QKᵀ"
  y = einsum('bijh,bjhp->bihp', M, X)                 # 线性注意力形式的输出
  ```
- `code/mamba2.py` — **工程版**：对齐官方 `mamba_ssm/modules/mamba2.py` 的参数化（`[z,x,B,C,dt]` 投影顺序、x/B/C 联合因果卷积、`A_log`/`dt_bias`/`D` 均为每头标量、RMSNormGated 门控），纯 PyTorch 实现 chunked SSD，带 `step()` 单 token 解码；`__main__` 断言 **chunk 大小不变性** 与 **整段前向 = 逐步解码**（与 Mamba-1 的 CI 等价性测试同款）。

```bash
cd code
python ssd.py      # 教学版: 三种形式等价 (float64, diff < 1e-14) + L=2048 吞吐对比
python mamba2.py   # 工程版: (2, 16, 64) -> (2, 16, 64), train/decode 等价 (diff < 1e-6)
```

依赖：`torch`、`einops`。

## 4- Experiments / 对比要点

- 论文报告：SSD 核比 Mamba-1 的选择性 scan 快 2–8×；Mamba-2 在语言建模上与同规模 Transformer 保持竞争力（Pile 上的 2.7B 实验）；
- MQAR 等合成任务上，更大的状态（8×）带来的记忆容量提升明显；
- 本仓库实测（CPU）：`ssd.py` 在 L=2048 时 chunked 比 Python 循环 scan 快约 5×（GPU 上换成 tensor core matmul 差距更大）；
- 对偶框架把一大族模型（线性注意力、RetNet、RWKV、TTT 等）放进同一坐标系——与本仓库 [TTT](../TTT/README.md) 的「隐藏状态即模型」视角互为印证。

## 5- Conclusion and Future Work

Mamba-2 的意义不只是「更快的 Mamba」：SSD 说明 SSM 与注意力是**同一个数学对象（半可分离矩阵）的两种分解方式**，递归与 matmul 可以在同一层内按需切换（训练用矩阵、推理用递归）。

Future Work:
- `ngroups > 1`（GQA 式分组）与更大 `d_state` 的 scaling 行为；
- SSD 框架下的混合架构（如 Jamba：Mamba-2 + attention 交错堆叠）；
- 用对偶视角统一理解线性注意力族（含 TTT 的 mini-batch 内环更新）。
