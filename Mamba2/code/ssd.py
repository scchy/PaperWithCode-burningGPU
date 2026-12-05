# python3
# Author: Scc_hy
# Create Date: 2026-12-05
# reference:
#   paper:   Transformers are SSMs: Generalized Models and Efficient Algorithms
#            through Structured State Space Duality (Mamba-2, ICML 2024)
#            https://arxiv.org/abs/2405.21060
#   official code: https://github.com/state-spaces/mamba
#            mamba_ssm/modules/mamba2.py + mamba_ssm/ops/triton/ssd_combined.py
# =========================================================================================
# SSD (Structured State Space Duality) 的三种等价形式:
#   1. ssd_recurrent: 递归形式 (RNN / selective scan) —— Mamba-1 训练与推理所用的形式
#   2. ssd_dual:      对偶矩阵形式 (linear attention view) —— y = ((QK^T) ∘ M) V
#   3. ssd_chunked:   分块算法 (块内 matmul + 块间递归传状态) —— Mamba-2 实际训练所用的形式
#
# SSD 核的递推参数化 (Mamba-2 的关键约束: A 为每头标量 a·I, B/C 跨头共享, B̄ ≈ ΔB):
#   h_t = exp(Δ_t · a) · h_{t-1} + Δ_t · B_t ⊗ x_t        y_t = C_t · h_t
# =========================================================================================
import time

import torch
from einops import rearrange


def ssd_recurrent(x, delta, A, B, C):
    """形式 1: 递归 (scan) 形式 —— 逐步展开递推, Mamba-1 的选择性 scan 即此形式

    Args:
        x:     (b, l, d)  输入 (d = h * p, h 个 head, 每 head 维度 p)
        delta: (b, l, h)  步长 Δ_t (每头一个标量, > 0)
        A:     (h,)       衰减 a (每头一个标量, < 0)
        B:     (b, l, n)  输入矩阵 (跨头共享 —— 类比注意力的 MQA)
        C:     (b, l, n)  输出矩阵 (跨头共享)
    Returns:
        y:     (b, l, d)
    """
    b, l, d = x.shape
    h = delta.shape[-1]
    p = d // h
    xh = rearrange(x, 'b l (h p) -> b l h p', h=h)
    state = x.new_zeros(b, h, p, B.shape[-1])
    ys = []
    for t in range(l):
        decay = torch.exp(delta[:, t] * A)                        # (b, h)  A̅_t = exp(Δ_t a)
        inject = torch.einsum('bh,bhp,bn->bhpn', delta[:, t], xh[:, t], B[:, t])
        state = decay[..., None, None] * state + inject           # h_t = A̅ h_{t-1} + Δ B x
        ys.append(torch.einsum('bhpn,bn->bhp', state, C[:, t]))   # y_t = C_t · h_t
    return rearrange(torch.stack(ys, dim=1), 'b l h p -> b l (h p)')


def ssd_dual(x, delta, A, B, C):
    """形式 2: 对偶 (矩阵) 形式 —— 线性注意力视角 (论文 §6)

    展开递推可得:  y_i = Σ_{j≤i} (C_i·B_j) · exp(S_i − S_j) · Δ_j · x_j,  S = cumsum(Δ·a)
    写成矩阵:      Y = (M ∘ CBᵀ) · (Δ∘X),  M_ij = exp(S_i−S_j) · 1[j ≤ i]
    ↔ linear attention:  Q=C, K=B, V=Δ∘X, attention mask=M (带衰减的下三角)

    递归形式只能顺序计算; 对偶形式是整段 masked matmul —— 这就是
    "Transformers are SSMs": 同一个序列变换层, 两种等价算法.
    """
    b, l, d = x.shape
    h = delta.shape[-1]
    p = d // h
    xh = rearrange(x, 'b l (h p) -> b l h p', h=h)
    S = torch.cumsum(delta * A, dim=1)                            # (b, l, h)  累积对数衰减
    CB = torch.einsum('bin,bjn->bij', C, B)                       # (b, l, l)  跨头共享的 "QKᵀ"
    causal = (
        torch.arange(l, device=x.device)[None, :] <= torch.arange(l, device=x.device)[:, None]
    )
    # 先在 log 空间 mask 再取 exp: 被屏蔽的 j > i 处 S_i − S_j > 0, 直接 exp 会溢出
    diff_S = (S.unsqueeze(2) - S.unsqueeze(1)).masked_fill(~causal[None, :, :, None], float('-inf'))
    decay = torch.exp(diff_S)
    M = CB.unsqueeze(-1) * decay * delta.unsqueeze(1)             # (b, l, l, h)  再乘 Δ_j
    y = torch.einsum('bijh,bjhp->bihp', M, xh)                    # (M ∘ CBᵀ)(Δ∘X)
    return rearrange(y, 'b l h p -> b l (h p)')


def ssd_chunked(x, delta, A, B, C, chunk_size=64):
    """形式 3: chunked SSD —— Mamba-2 实际的训练算法 (论文附录 Algorithm 2)

    整段对偶形式是 O(L²) 内存; 按 chunk 分块后:
      块内: 对偶矩阵形式 (可并行的 matmul, 吃满 tensor core)
      块间: 递归状态 G 传递 (保持 RNN 的 O(N) 状态)
    """
    b, l, d = x.shape
    h = delta.shape[-1]
    p = d // h
    n = B.shape[-1]
    xh = rearrange(x, 'b l (h p) -> b l h p', h=h)
    state = x.new_zeros(b, h, p, n)
    ys = []
    for i0 in range(0, l, chunk_size):
        x_c, dt_c = xh[:, i0:i0 + chunk_size], delta[:, i0:i0 + chunk_size]
        B_c, C_c = B[:, i0:i0 + chunk_size], C[:, i0:i0 + chunk_size]
        cl = x_c.shape[1]
        S = torch.cumsum(dt_c * A, dim=1)                         # 块内累积对数衰减 (b, cl, h)

        # (1) 块间: 上一块状态 G 的贡献   y_i += exp(S_i) · (C_i · G)
        y_state = torch.einsum('bln,bhpn->blhp', C_c, state) * torch.exp(S).unsqueeze(-1)

        # (2) 块内: masked matmul (线性注意力形式, 含对角项 j = i)
        CB = torch.einsum('bin,bjn->bij', C_c, B_c)               # (b, cl, cl)
        causal = (
            torch.arange(cl, device=x.device)[None, :]
            <= torch.arange(cl, device=x.device)[:, None]
        )
        # 同样先在 log 空间 mask 再 exp, 避免被屏蔽区域溢出
        diff_S = (S.unsqueeze(2) - S.unsqueeze(1)).masked_fill(~causal[None, :, :, None], float('-inf'))
        decay = torch.exp(diff_S)
        M = CB.unsqueeze(-1) * decay * dt_c.unsqueeze(1)
        ys.append(y_state + torch.einsum('bijh,bjhp->bihp', M, x_c))

        # (3) 更新状态传给下一块:  G ← exp(S_end)·G + Σ_j exp(S_end−S_j)·Δ_j·B_j·x_j
        w = torch.exp(S[:, -1, :].unsqueeze(1) - S) * dt_c        # (b, cl, h)
        state = state * torch.exp(S[:, -1, :]).reshape(b, h, 1, 1) \
            + torch.einsum('bjh,bjhp,bjn->bhpn', w, x_c, B_c)
    return rearrange(torch.cat(ys, dim=1), 'b l h p -> b l (h p)')


if __name__ == "__main__":
    torch.manual_seed(42)

    # ---- Part 1: 三种形式两两等价 (float64, 短序列, 多个 chunk) ----
    b, l, d, n, h = 2, 32, 8, 4, 2
    dt64 = torch.rand(b, l, h, dtype=torch.float64) + 0.01        # Δ > 0
    A64 = -torch.rand(h, dtype=torch.float64) - 0.1               # a < 0
    x64 = torch.randn(b, l, d, dtype=torch.float64)
    B64 = torch.randn(b, l, n, dtype=torch.float64)
    C64 = torch.randn(b, l, n, dtype=torch.float64)

    y_scan = ssd_recurrent(x64, dt64, A64, B64, C64)
    y_dual = ssd_dual(x64, dt64, A64, B64, C64)
    y_chunk = ssd_chunked(x64, dt64, A64, B64, C64, chunk_size=8)
    d1 = (y_scan - y_dual).abs().max().item()
    d2 = (y_scan - y_chunk).abs().max().item()
    print(f"[float64] scan vs dual:    max diff = {d1:.2e}")
    print(f"[float64] scan vs chunked: max diff = {d2:.2e}")
    assert d1 < 1e-10 and d2 < 1e-10, "SSD three forms should be mathematically identical"

    # ---- Part 2: 递归 scan vs chunked 的吞吐对比 (float32, 长序列) ----
    b, l, d, n, h = 2, 2048, 64, 16, 8
    delta = torch.rand(b, l, h) + 0.01
    A = -torch.rand(h) - 0.1
    x = torch.randn(b, l, d)
    B = torch.randn(b, l, n)
    C = torch.randn(b, l, n)

    t0 = time.time(); y_scan = ssd_recurrent(x, delta, A, B, C); t_scan = time.time() - t0
    t0 = time.time(); y_chunk = ssd_chunked(x, delta, A, B, C, chunk_size=256); t_chunk = time.time() - t0
    d3 = (y_scan - y_chunk).abs().max().item()
    print(
        f"[float32, L={l}] scan: {t_scan:.2f}s | chunked: {t_chunk:.2f}s "
        f"({t_scan / max(t_chunk, 1e-9):.1f}x) | max diff = {d3:.2e}"
    )
    assert d3 < 1e-3, "fp32 accumulated drift should stay small"
    print("all SSD equivalence checks passed")
