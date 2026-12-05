# Mamba: Linear-Time Sequence Modeling with Selective State Spaces

[中文](./README.md) | English

- Paper Link: [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/pdf/2312.00752.pdf)
- Author's code: [https://github.com/state-spaces/mamba](https://github.com/state-spaces/mamba)

## 1- Summary

Transformer attention scales $O(L^2)$ in sequence length, and its state cannot be compressed
beyond a KV-cache that grows linearly with the context.
Mamba's starting point: find a sequence model with **linear complexity** and
**Transformer-level performance**.

Mamba (Selective State Space Model, S6):
- Builds on SSMs (the S4 family), but makes the SSM parameters $\Delta, B, C$
  **input-dependent** (selective), giving the model content-based filtering of what
  enters its memory.
- Because the parameters vary per timestep, the convolution trick no longer applies;
  instead it uses a **hardware-aware selective scan** (parallel prefix scan) to stay at
  $O(L)$ complexity.
- Performance improves steadily with longer context — the prediction perplexity keeps
  dropping as the sequence grows.

## 2- Introduction

Background:
- 1st. The two mainstream sequence models: RNNs (stateful, linear complexity, but weak
  expressiveness and hard to parallelize) and Transformers (strong expressiveness, but
  $O(L^2)$).
- 2ed. S4-style models obtain linear complexity via discretizing a continuous-time
  system, but their parameters are input-independent (LTI), which limits them on
  discrete, information-dense data such as text.

Contributions:
- 1st. **Selective SSM (S6)**: $B, C, \Delta$ become functions of the input, so the
  model can *select* what enters the hidden state and what is ignored.
- 2ed. **Selective scan**: a hardware-aware parallel implementation that reaches
  near-optimal throughput on GPUs.
- 3rd. Matches or beats Transformers on language, genomics, and audio — with context
  scaling linearly.

## 3- Method

### 3.1 SSM and discretization

Continuous system: $h'(t) = A h(t) + B x(t),\ y(t) = C h(t)$.

Zero-order hold (ZOH) discretization with step size $\Delta$:
$$\bar{A} = \exp(\Delta A),\quad \bar{B} = (\Delta A)^{-1}(\exp(\Delta A) - I)\Delta B \approx \Delta B$$

Recurrent form: $h_t = \bar{A} h_{t-1} + \bar{B} x_t,\quad y_t = C h_t$.

### 3.2 Selectivity (input-dependent parameters)

The key change: $B, C, \Delta$ are no longer fixed but computed from the current input
$x_t$ via linear layers:
- $B = fc_2(x)$, $C = fc_3(x)$, $\Delta = softplus(fc_1(x))$
- The model can "rewrite" its state-transition rule at every timestep — attention-like
  input filtering while keeping $O(L)$ complexity.

The price: $\bar{A}, \bar{B}$ now vary per timestep, so no fixed convolution kernel can
accelerate them — only a sequential scan. The paper solves the efficiency problem with a
parallel scan on GPU.

### 3.3 Mamba Block structure

```
x -> RMSNorm -> in_proj(2*d_model) -> causal conv1d -> SiLU
             -> S6 (selective scan) -> SiLU
x -> SiLU(D(x))                          (residual/gating branch)
x_out = out_proj(x_ssm * x_residual)
```

Two implementations in this repo:

- `code/mamba.py` — teaching version: the S6 discretization and recurrence are written
  out explicitly with `einsum`, line-by-line mapped to the paper's formulas.
  ```python
  dA = torch.exp(torch.einsum('bld,dn->bldn', delta, A))   # A̅ = exp(ΔA)
  dB = torch.einsum('bld,bln->bldn', delta, B)             # B̅ ≈ ΔB
  h  = einsum('bldn,bldn->bldn', dA, h) + x[...,None] * dB # h_t = A̅h_{t-1} + B̅x_t
  y  = einsum('bln,bldn->bld', C, h)                       # y_t = C h_t
  ```
- `code/mamba_simple.py` — engineering version, aligned with the official
  `mamba_ssm/modules/mamba_simple.py`:
  - `in_proj` computes the projection in one matmul (the `BLH -> HBL` transpose trick to
    avoid extra reshapes);
  - S4D real initialization: $A = -\{1,2,\dots,N\}$ parameterized in log space
    (`A_log`) for stable state decay;
  - the `dt` bias is initialized with the inverse of softplus so that the initial
    $\Delta$ is uniform in $[\Delta_{min}, \Delta_{max}]$;
  - a pure-PyTorch reference selective scan (`_selective_scan`) plus single-step
    autoregressive inference (`step`), handy for debugging against the fused kernel.

### 3.4 Run

```bash
cd code
python mamba.py         # teaching version: (256, 100, 8) -> (256, 100, 8)
python mamba_simple.py  # reference version: (2, 16, 64)  -> (2, 16, 64)
```

Dependencies: `torch`, `einops`.

## 4- Experiments / key comparisons

- On long-context benchmarks (e.g., 32K-context evaluation in the paper), Mamba's
  perplexity keeps dropping with longer context; pure SSM-free RNNs fail to exploit the
  extra information (consistent with the observation in the TTT paper).
- Inference: a single token only needs the state $h$ ($(d_{inner}, d_{state})$) and the
  convolution window — $O(1)$ memory; a Transformer needs an $O(L)$ KV-cache.

## 5- Conclusion and Future Work

Mamba shows that once SSM parameters become input-dependent, a linear-complexity
sequence model can match or beat Transformers even on the densest modality (language).

Future Work:
- Hybrid architectures (Mamba + local attention) are more common in practice and worth
  comparing.
- Custom kernel implementation of the selective scan (see the official
  `selective_scan_cuda`).
