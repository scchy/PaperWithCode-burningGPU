# python3
# Author: Scc_hy
# Create Date: 2026-12-05
# reference: https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py
# =========================================================================================
# Mamba-2 block 的纯 PyTorch 实现, 参数化对齐官方 mamba2.py:
#   - in_proj 一次投影 [z, x, B, C, dt] (注意 z 在前, B/C/dt 来自 pre-conv 的原始输入)
#   - x, B, C 一起过因果卷积 (与 Mamba-1 只卷 x 的差别)
#   - A_log / dt_bias / D 均为每头标量 (SSD 对偶成立的关键约束)
#   - 门控改为 RMSNormGated: RMSNorm(y) * SiLU(z)
# 官方用 triton/CUDA fused kernel (mamba_chunk_scan_combined); 这里把 chunked SSD
# 拆成显式 matmul, 可逐行对照论文阅读, 教学版见 ./ssd.py (三种形式的等价性证明).
# =========================================================================================
import math

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange, repeat


class RMSNormGated(nn.Module):
    """RMSNorm(x) * SiLU(z) —— 官方 norm_before_gate=False 的行为"""

    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x, z):
        out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return out * self.weight * F.silu(z)


class Mamba2(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=128,
        d_conv=4,
        expand=2,
        headdim=64,
        ngroups=1,
        A_init_range=(1, 16),
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        chunk_size=256,
        layer_idx=None,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.headdim = headdim
        self.ngroups = ngroups
        self.chunk_size = chunk_size
        self.layer_idx = layer_idx

        self.d_inner = int(self.expand * d_model)
        assert self.d_inner % headdim == 0, "d_inner must be divisible by headdim"
        self.nheads = self.d_inner // headdim
        assert self.nheads % ngroups == 0

        # Order: [z, x, B, C, dt]
        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=False)
        # x, B, C 一起过因果卷积
        conv_dim = self.d_inner + 2 * self.ngroups * self.d_state
        self.conv1d = nn.Conv1d(
            conv_dim, conv_dim, bias=True,
            kernel_size=d_conv, groups=conv_dim, padding=d_conv - 1,
        )
        self.act = nn.SiLU()

        # dt bias 初始化: softplus(dt_bias) ~ U[dt_min, dt_max] (与 Mamba-1 同款技巧)
        dt = torch.exp(
            torch.rand(self.nheads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))  # softplus 的逆
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        # A: 每头一个标量, a ~ U[A_init_range], A = -exp(A_log)
        # (Mamba-1 是 (d_inner, N) 稠密矩阵 —— 标量化正是对偶形式成立的关键)
        A = torch.empty(self.nheads).uniform_(*A_init_range)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True

        # D "skip" 参数: 每头一个标量
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.D._no_weight_decay = True

        self.norm = RMSNormGated(self.d_inner, eps=1e-5)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    def forward(self, u):
        """u: (b, l, d_model) -> (b, l, d_model)  (整段训练路径, chunked SSD)"""
        batch, seqlen, _ = u.shape
        zxbcdt = self.in_proj(u)
        z, xBC, dt = torch.split(
            zxbcdt,
            [self.d_inner, self.d_inner + 2 * self.ngroups * self.d_state, self.nheads],
            dim=-1,
        )
        A = -torch.exp(self.A_log.float())  # (nheads,)
        # 因果卷积作用于 x/B/C 的拼接 (Mamba-2 与 Mamba-1 的结构差异之一)
        xBC = self.act(self.conv1d(xBC.transpose(1, 2)).transpose(1, 2)[:, :-(self.d_conv - 1)])
        x, B, C = torch.split(
            xBC, [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1
        )
        dt = F.softplus(dt + self.dt_bias)  # (b, l, nheads)

        x = rearrange(x, 'b l (h p) -> b l h p', p=self.headdim)
        # B/C 跨头共享 (ngroups 分组, 类比注意力的 MQA/GQA): 扩展到每个 head.
        # 官方 triton kernel 不做显式扩展, 这里为教学清晰起见 materialize 出来.
        hpg = self.nheads // self.ngroups
        B = repeat(B, 'b l (g n) -> b l (g r) n', g=self.ngroups, r=hpg, n=self.d_state)
        C = repeat(C, 'b l (g n) -> b l (g r) n', g=self.ngroups, r=hpg, n=self.d_state)

        y = self._chunked_ssd(x, dt, A, B, C)  # (b, l, h, p)
        y = rearrange(y, 'b l h p -> b l (h p)')
        # D skip (每头标量) + RMSNormGated 门控
        y = y + rearrange(torch.einsum('h,blhp->blhp', self.D.float(), x), 'b l h p -> b l (h p)')
        y = self.norm(y, z)
        return self.out_proj(y)

    def _chunked_ssd(self, x, dt, A, B, C):
        """chunked SSD: 块内对偶矩阵形式 (matmul), 块间递归传状态. 教学版见 ./ssd.py

        x: (b, l, h, p)  dt: (b, l, h)  A: (h,)  B/C: (b, l, h, n)
        """
        b, l, h, p = x.shape
        n = B.shape[-1]
        ssm_state = x.new_zeros(b, h, p, n)
        outs = []
        for i0 in range(0, l, self.chunk_size):
            x_c, dt_c = x[:, i0:i0 + self.chunk_size], dt[:, i0:i0 + self.chunk_size]
            B_c, C_c = B[:, i0:i0 + self.chunk_size], C[:, i0:i0 + self.chunk_size]
            cl = x_c.shape[1]
            S = torch.cumsum(dt_c * A, dim=1)  # 块内累积对数衰减 (b, cl, h)

            # (1) 块间: 上一块状态 G 的贡献
            y_state = torch.einsum('blhn,bhpn->blhp', C_c, ssm_state) * torch.exp(S).unsqueeze(-1)

            # (2) 块内: masked matmul (线性注意力形式; log 空间先 mask 防 exp 溢出)
            CB = torch.einsum('bihn,bjhn->bijh', C_c, B_c)  # (b, cl, cl, h)
            causal = (
                torch.arange(cl, device=x.device)[None, :]
                <= torch.arange(cl, device=x.device)[:, None]
            )
            diff_S = (S.unsqueeze(2) - S.unsqueeze(1)).masked_fill(~causal[None, :, :, None], float('-inf'))
            M = CB * torch.exp(diff_S) * dt_c.unsqueeze(1)
            outs.append(y_state + torch.einsum('bijh,bjhp->bihp', M, x_c))

            # (3) 状态更新传给下一块
            w = torch.exp(S[:, -1, :].unsqueeze(1) - S) * dt_c
            ssm_state = ssm_state * torch.exp(S[:, -1, :]).reshape(b, h, 1, 1) \
                + torch.einsum('bjh,bjhp,bjhn->bhpn', w, x_c, B_c)
        return torch.cat(outs, dim=1)

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        device = self.out_proj.weight.device
        conv_dim = self.d_inner + 2 * self.ngroups * self.d_state
        conv_state = torch.zeros(batch_size, conv_dim, self.d_conv, device=device)
        ssm_state = torch.zeros(
            batch_size, self.nheads, self.headdim, self.d_state, device=device
        )
        return conv_state, ssm_state

    def step(self, hidden_states, conv_state, ssm_state):
        """单 token 自回归解码 (递归形式), 与整段 forward 数值等价

        hidden_states: (b, 1, d_model)
        Returns: out (b, 1, d_model), conv_state, ssm_state
        """
        assert hidden_states.shape[1] == 1, "step() processes one token at a time"
        assert self.ngroups == 1, "pure-PyTorch step path supports ngroups=1 (官方 fallback 同款限制)"
        zxbcdt = self.in_proj(hidden_states.squeeze(1))
        z, xBC, dt = torch.split(
            zxbcdt,
            [self.d_inner, self.d_inner + 2 * self.ngroups * self.d_state, self.nheads],
            dim=-1,
        )
        # 卷积状态滚动更新后手动计算因果卷积
        conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))
        conv_state[:, :, -1] = xBC
        xBC = torch.sum(conv_state * rearrange(self.conv1d.weight, 'd 1 w -> d w'), dim=-1)
        xBC = self.act(xBC + self.conv1d.bias)
        x, B, C = torch.split(
            xBC, [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1
        )
        A = -torch.exp(self.A_log.float())  # (nheads,)
        dt = F.softplus(dt + self.dt_bias)  # (b, nheads)
        dA = torch.exp(dt * A)
        x = rearrange(x, 'b (h p) -> b h p', p=self.headdim)
        dBx = torch.einsum('bh,bn,bhp->bhpn', dt, B, x)  # B̄x ≈ Δ·B·x (SSD 简化, 无 ZOH 修正)
        ssm_state.copy_(ssm_state * dA[..., None, None] + dBx)
        y = torch.einsum('bhpn,bn->bhp', ssm_state, C)
        y = y + self.D[:, None] * x
        y = rearrange(y, 'b h p -> b (h p)')
        y = self.norm(y, z)
        out = self.out_proj(y)
        return out.unsqueeze(1), conv_state, ssm_state


if __name__ == "__main__":
    torch.manual_seed(0)
    # d_model=64, expand=2 -> d_inner=128; headdim=32 -> nheads=4; demo 用小 d_state
    model = Mamba2(d_model=64, d_state=16, headdim=32, chunk_size=8)
    x = torch.randn(2, 16, 64)
    out = model(x)
    print(f"input  shape = {tuple(x.shape)}")
    print(f"output shape = {tuple(out.shape)}")

    # ---- 断言 1: chunk 大小不改变数学结果 (块分解的透明性) ----
    model.chunk_size = 16
    out_full_chunk = model(x)
    d_chunk = (out - out_full_chunk).abs().max().item()
    print(f"[chunk invariance] chunk=8 vs chunk=16: max diff = {d_chunk:.2e}")
    assert d_chunk < 1e-5, "chunk size should not change the math"

    # ---- 断言 2: 整段前向 (chunked 矩阵形式) = 逐步解码 (递归形式) ----
    model.chunk_size = 8
    full = model(x)
    conv_state, ssm_state = model.allocate_inference_cache(x.shape[0], x.shape[1])
    outs = []
    for t in range(x.shape[1]):
        o, conv_state, ssm_state = model.step(x[:, t:t + 1], conv_state, ssm_state)
        outs.append(o)
    step_out = torch.cat(outs, dim=1)
    diff = (full - step_out).abs().max().item()
    print(f"[train vs decode]  max diff = {diff:.2e}")
    assert diff < 1e-4, "chunked forward and recurrent decode should agree"
    print("all Mamba2 equivalence checks passed")
