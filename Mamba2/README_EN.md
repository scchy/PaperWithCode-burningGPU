# Mamba-2: Transformers are SSMs (Structured State Space Duality)

[中文](./README.md) | English

- Paper Link: [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060) (ICML 2024)
- Author's code: [https://github.com/state-spaces/mamba](https://github.com/state-spaces/mamba) (`mamba_ssm/modules/mamba2.py`)
- Prerequisite: [Mamba (S6)](../Mamba/README_EN.md)

## 1- Summary

Mamba-1 (S6) gave SSMs content-based selectivity, but the selective scan is a
**sequential kernel** that cannot take advantage of matmul (tensor core) dominated
accelerators.
Mamba-2's starting point: **prove that the selective SSM and linear attention are
mathematically dual**, so that SSM training can also be written as parallel matmuls.

- The **SSD (Structured State Space Duality)** framework: the recurrent form of an SSM
  and the matrix form of linear attention are two different block decompositions of the
  same **structured semiseparable matrix**.
- This yields the **chunked SSD algorithm**: split the sequence into chunks, use the
  matrix form within each chunk (parallel matmuls) and recurrence to pass state between
  chunks — RNN's $O(1)$ state with attention's parallelizable training.
- The resulting **Mamba-2** architecture simplifies the parameterization ($A$ is a scalar
  per head, $B/C$ shared across heads); the paper reports the core layer is **2–8×
  faster** than Mamba-1's, stays competitive with Transformers on language modeling,
  and supports 8× larger states.

## 2- Introduction

Background:
- 1st. Mamba-1 solved "input-dependent parameters break the convolution trick" with a
  hardware-aware selective scan — but a scan is inherently sequential, mismatched with a
  matmul-centric GPU ecosystem.
- 2ed. The other big family — linear attention variants (RetNet, RWKV, Gated Attention,
  TTT, ...) — trains with matmuls, but their relationship to SSMs had not been
  systematically characterized.

Contributions:
- 1st. **Theory**: a unified duality framework between SSMs and attention variants,
  connected through different decompositions of structured semiseparable matrices.
- 2ed. **Algorithm**: the chunked SSD algorithm (matmul within chunk + recurrence
  across chunks), 2–8× faster than Mamba-1's selective scan.
- 3rd. **Architecture**: the Mamba-2 block with the simplified SSD parameterization —
  faster training, on par with same-size Transformers, with 8× larger states.

## 3- Method

### 3.1 From S6 to SSD: scalarized parameters

The duality requires structuring S6's parameters further:

- $A$ reduces to **one scalar per head**: $A = a \cdot I$ (Mamba-1 uses a dense
  $(d_{inner}, N)$ matrix);
- $B, C$ are **shared across heads** (`ngroups` groups, default 1 — the MQA/GQA
  analogy of attention);
- the $1/a$ ZOH correction is dropped: $\bar{B} \approx \Delta B$.

Recurrent form (the SSD core, per head, $p$ = headdim):

$$h_t = \exp(\Delta_t a)\, h_{t-1} + \Delta_t B_t \otimes x_t, \qquad y_t = C_t^\top h_t$$

### 3.2 The dual form: an SSM is linear attention with a decay mask

Expanding the recurrence over time, with $S_t = \sum_{u \le t} \Delta_u a$ (cumulative
log-decay):

$$y_i = \sum_{j \le i} \underbrace{(C_i^\top B_j)}_{QK^\top} \cdot \underbrace{\exp(S_i - S_j)}_{decay\, mask} \cdot \Delta_j\, x_j$$

In matrix form:

$$Y = (M \circ C B^\top)\, X \quad\Longleftrightarrow\quad \text{linear attention: } y = ((QK^\top) \circ M)\, V$$

- $Q = C$, $K = B$, $V = \Delta \circ X$, and $M$ is a "lower-triangular × decay"
  structured mask;
- Mamba-1 can only compute recurrently (sequential scan); the Mamba-2 matrix form is a
  whole-sequence matmul — that is what the title "Transformers are SSMs" means:
  **one sequence transformation layer, two equivalent algorithms**;
- the paper splits the diagonal term $j = i$ out (it corresponds to the D-skip); this
  repo keeps it inside the mask — numerically identical (`code/ssd.py` asserts
  equivalence to 1e-15 in float64).

### 3.3 Chunked SSD: matmul within chunks, recurrence across

The full-sequence mask costs $O(L^2)$ memory; the practical algorithm chunks the
sequence (Algorithm 2 in the paper's appendix):

```text
for each chunk:                              # chunk length Lc
    S = cumsum(Δ·a)   within chunk           # (b, Lc, h) cumulative log-decay
 ① y_inter  = exp(S) · (C · G)              # contribution of the incoming state G (recurrent side)
 ② y_intra  = (M ∘ CBᵀ) · (Δ∘X)             # masked matmul within the chunk (attention side)
 ③ G ← exp(S_end)·G + Σⱼ exp(S_end−Sⱼ)·Δⱼ·Bⱼ·xⱼ   # update state for the next chunk
```

- the state stays $O(N)$ (RNN side) while the training backbone is pure matmuls
  (attention side);
- train with the matrix form, decode with the recurrent form — the two are numerically
  equivalent, the same idea as Mamba-1's train/inference equivalence, except Mamba-2
  explicitly brings the matrix form into training.

### 3.4 The Mamba-2 block: differences from Mamba-1

| | Mamba-1 (S6) | Mamba-2 (SSD) |
|---|---|---|
| $A$ | dense $(d_{inner}, N)$, S4D real init | scalar $a$ per head, $\log(\text{Uniform}(1,16))$ init |
| $B, C$ | per-channel (post-conv `x_proj`) | shared across `ngroups` groups, **go through the causal conv together with x** |
| $\Delta$ | low-rank projection (`dt_rank`) | one scalar per head (`dt_bias` + softplus) |
| training kernel | selective scan (sequential) | chunked SSD (matmuls within chunk) |
| gating | $y \cdot \mathrm{SiLU}(z)$ | $\mathrm{RMSNorm}(y) \cdot \mathrm{SiLU}(z)$ |
| $D$ skip | per channel | per head |
| default `d_state` | 16 | 128 (shared $B/C$ → 8× larger state at the same compute) |

Block dataflow (aligned with the official `mamba2.py`, projection order `[z, x, B, C, dt]`):

```text
u -> in_proj -> [z, xBC, dt]               # one projection
xBC -> causal conv1d (x, B, C jointly) -> SiLU
dt -> softplus(dt + dt_bias)
y = chunked_SSD(x, dt, A, B, C)            # the algorithm of 3.3
y += D ⊗ x
y = RMSNorm(y) * SiLU(z)
out = out_proj(y)
```

### 3.5 Code and how to run

- `code/ssd.py` — **teaching version**: the three forms of SSD (recurrent scan / dual
  matrix / chunked) written line-by-line against the formulas; `__main__` asserts their
  pairwise equivalence in float64 and benchmarks scan vs chunked throughput on a long
  sequence:
  ```python
  S = cumsum(delta * A, dim=1)                        # S_i = Σ Δ a
  decay = exp((S_i − S_j).masked_fill(j > i, -inf))   # mask in log-space to avoid overflow
  M = (C @ B.T)[..., None] * decay * Δ_j              # the structured-mask "QKᵀ"
  y = einsum('bijh,bjhp->bihp', M, X)                 # output in linear-attention form
  ```
- `code/mamba2.py` — **engineering version**: parameterization aligned with the official
  `mamba_ssm/modules/mamba2.py` (`[z,x,B,C,dt]` projection order, joint causal conv over
  x/B/C, `A_log`/`dt_bias`/`D` as per-head scalars, RMSNormGated gating), with a pure
  PyTorch chunked SSD and a single-token `step()`; `__main__` asserts **chunk-size
  invariance** and **full forward = step-by-step decoding** (same style as the Mamba-1
  CI equivalence test).

```bash
cd code
python ssd.py      # teaching: three-form equivalence (float64, diff < 1e-14) + L=2048 benchmark
python mamba2.py   # reference: (2, 16, 64) -> (2, 16, 64), train/decode equivalence (diff < 1e-6)
```

Dependencies: `torch`, `einops`.

## 4- Experiments / key comparisons

- Paper-reported: the SSD core is 2–8× faster than the selective scan; Mamba-2 stays
  competitive with same-size Transformers on language modeling (2.7B experiments on
  the Pile).
- On synthetic tasks like MQAR, the larger state (8×) gives a clear memory-capacity
  boost.
- Measured in this repo (CPU): at L=2048 `ssd.py`'s chunked form is ~5× faster than the
  Python-loop scan (on GPU the gap widens with tensor-core matmuls).
- The duality framework puts a whole family of models (linear attention, RetNet, RWKV,
  TTT, ...) into one coordinate system — echoing the "hidden state is a model"
  viewpoint of [TTT](../TTT/README.md) in this repo.

## 5- Conclusion and Future Work

Mamba-2 is more than "a faster Mamba": SSD shows that SSMs and attention are **two
decompositions of the same mathematical object (a semiseparable matrix)** — recurrence
and matmul can be switched freely within one layer (train with the matrix form, decode
with the recurrence).

Future Work:
- scaling behavior of `ngroups > 1` (GQA-style grouping) and larger `d_state`;
- hybrid architectures under the SSD framework (e.g. Jamba: Mamba-2 + attention
  interleaving);
- unifying the linear-attention family through the dual viewpoint (including TTT's
  mini-batch inner-loop updates).
