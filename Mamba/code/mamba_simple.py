# python3
# Author: Scc_hy
# Create Date: 2024-03-13
# reference: https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py
# ========================================================================================
import math
import torch 
from torch import nn 
from einops import rearrange, repeat
causal_conv1d_fn, causal_conv1d_update = None, None


class Mamba(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank='auto',
        dt_min=0.001,
        dt_max=0.1,
        dt_init='random',
        dt_scale=1.0,
        dt_init_floor=1e-4,
        use_fast_path=True,
        layer_idx=None,
        dtype=None
    ):
        super(Mamba, self).__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)   
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx
        
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=True)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            bias=True,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1
        )
        self.act = nn.SiLU()
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        
        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = self.dt_rank ** -0.5 * dt_scale 
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, 
        # need to mark this one as _no_reinit
        self.dt_proj.bias._no_reinit = True
        
        # S4D real initialization
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32),
            'n -> d n',
            d=self.d_inner
        )
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        
        # D "skip" parameter
        self.D = nn.Parameter(torch.ones(self.d_inner))  # Keep in fp32
        self.D._no_weight_decay = True

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=True)

    def forward(self, hidden_states, inference_params=None):
        """
        Args:
            hidden_states (_type_): (B L D)
            inference_params (_type_, optional): _description_. Defaults to None.
        """
        batch, seqlen, dim = hidden_states.shape
        conv_state, ssm_state = None, None
        if inference_params is not None:
            conv_state, ssm_state = self._get_states_from_cache(inference_params, batch)
            if inference_params.seqlen_offset > 0:
                # The states are updated inplace
                out, _, _ = self.step(hidden_states, conv_state, ssm_state)
                return out 
        
        # We do matmul at transpose BLH -> HBL at same time
        xz = rearrange(
            self.in_proj.weight @ rearrange(hidden_states, 'b l d -> d (b l)'),
            'd (b l) -> b d l',
            l=seqlen
        )
        if self.in_proj.bias is not None:
            xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")
        
        A = -torch.exp(self.A_log.float())
        # In the backward pass we write dx and dz next to each other to avoid torch.cat
        if self.use_fast_path and causal_conv1d_fn is not None and inference_params is None:
            return mamba_inner_fn(
                xz,
                self.conv1d.weight,
                self.conv1d.bias,
                self.x_proj.weight,
                self.dt_proj.weight,
                self.out_proj.weight,
                self.out_proj.bias,
                A,
                None,  # input-dependent B
                None,  # input-dependent C
                self.D.float(),
                delta_bias=self.dt_proj.bias.float(),
                delta_softplus=True,
            )
        # Pure-PyTorch reference path (no fused CUDA kernels)
        x, z = xz.chunk(2, dim=1)  # (B, d_inner, L)
        x = self.act(self.conv1d(x)[..., :seqlen])  # causal conv + SiLU
        # input-dependent dt / B / C
        x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))  # (B*L, dt_rank + 2*d_state)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = self.dt_proj.weight @ dt.t()  # (d_inner, B*L)
        dt = rearrange(dt, "d (b l) -> b d l", l=seqlen)
        dt = torch.nn.functional.softplus(dt + rearrange(self.dt_proj.bias.float(), "d -> d 1"))
        B = rearrange(B, "(b l) n -> b n l", l=seqlen)  # (B, d_state, L)
        C = rearrange(C, "(b l) n -> b n l", l=seqlen)  # (B, d_state, L)
        y, _ = self._selective_scan(x, dt, A, B, C)
        y = y + rearrange(self.D.float(), "d -> d 1") * x  # skip connection
        y = y * torch.nn.functional.silu(z)  # gated branch
        out = self.out_proj(rearrange(y, "b d l -> b l d"))
        return out

    def _selective_scan(self, x, dt, A, B, C):
        """
        Sequential (reference) selective scan.
        Args:
            x:  (B, d_inner, L)
            dt: (B, d_inner, L)
            A:  (d_inner, d_state)
            B:  (B, d_state, L)
            C:  (B, d_state, L)
        Returns:
            y: (B, d_inner, L), last_state: (B, d_inner, d_state)
        """
        b, d, l = x.shape
        n = A.shape[-1]
        # Discretization (zero-order hold)
        dA = torch.exp(dt.unsqueeze(2) * A.unsqueeze(-1))  # (B, d, n, L)
        dB = dt.unsqueeze(2) * B.unsqueeze(1)              # (B, d, n, L)
        dBx = x.unsqueeze(2) * dB                          # (B, d, n, L)
        h = torch.zeros(b, d, n, device=x.device, dtype=x.dtype)
        ys = []
        for i in range(l):
            h = h * dA[..., i] + dBx[..., i]               # (B, d, n)
            ys.append(torch.einsum("bdn,bn->bd", h, C[..., i]))
        y = torch.stack(ys, dim=-1)                        # (B, d, L)
        return y, h

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        device = self.out_proj.weight.device
        conv_dtype = self.conv1d.weight.dtype if dtype is None else dtype
        conv_state = torch.zeros(
            batch_size, self.d_model, self.d_conv, device=device, dtype=conv_dtype
        )
        ssm_dtype = self.A_log.dtype if dtype is None else dtype
        ssm_state = torch.zeros(
            batch_size, self.d_inner, self.d_state, device=device, dtype=ssm_dtype
        )
        return conv_state, ssm_state

    def _get_states_from_cache(self, inference_params, batch):
        return inference_params.key_value_memory_dict[self.layer_idx]

    def step(self, hidden_states, conv_state, ssm_state):
        """
        Single-token inference step (for autoregressive generation).
        Args:
            hidden_states: (B, 1, d_model)
        Returns:
            out: (B, 1, d_model), conv_state, ssm_state
        """
        dtype = hidden_states.dtype
        batch, seqlen, dim = hidden_states.shape
        assert seqlen == 1, "step() processes one token at a time"
        xz = self.in_proj(hidden_states.squeeze(1))  # (B, 2*d_inner)
        x, z = xz.chunk(2, dim=-1)                   # (B, d_inner) each
        # Update conv state with the new input, then apply causal conv manually
        conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))
        conv_state[:, :, -1] = x
        x = torch.sum(conv_state * rearrange(self.conv1d.weight, "d 1 k -> d k"), dim=-1)
        x = x + self.conv1d.bias
        x = self.act(x)                              # (B, d_inner)
        x_dbl = self.x_proj(x)                       # (B, dt_rank + 2*d_state)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = torch.nn.functional.softplus(self.dt_proj(dt))     # (B, d_inner)
        A = -torch.exp(self.A_log.float())                      # (d_inner, d_state)
        dA = torch.exp(torch.einsum("bd,dn->bdn", dt, A))       # (B, d_inner, d_state)
        dBx = torch.einsum("bd,bn,bd->bdn", dt, B, x)           # (B, d_inner, d_state)
        ssm_state.copy_(ssm_state * dA + dBx)
        y = torch.einsum("bdn,bn->bd", ssm_state, C)            # (B, d_inner)
        y = y + self.D.to(dtype) * x
        y = y * torch.nn.functional.silu(z).to(dtype)
        out = self.out_proj(y)
        return out.unsqueeze(1), conv_state, ssm_state


if __name__ == "__main__":
    torch.manual_seed(42)
    model = Mamba(d_model=64)
    x = torch.randn(2, 16, 64)
    out = model(x)
    print(f"input  shape = {tuple(x.shape)}")
    print(f"output shape = {tuple(out.shape)}")
