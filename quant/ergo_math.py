"""Exact PyTorch reference implementation of Amazon-FMR/Ergo layer math.

Matches TensorFold engines/mlx_tf/src/ergo.zig, ergo_ref.zig, and kernels/ergo*.metal
rounding points (FP32 residual stream, rms_norm_eps=1e-12, fp64->fp32 interleaved RoPE,
512-token sliding window local attention, global NoPE, sigmoid+bias top-8 router with
2*sqrt(2) scaling, ReLU^2, and per-expert + shared output RMSNorm).
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

ERGO_EPS = 1e-12
ERGO_ROPE_THETA = 1_000_000.0
ERGO_ROUTED_SCALE = 2.8284271247461903  # 2 * sqrt(2)
ERGO_LOCAL_WINDOW = 512
ERGO_GLOBAL_EVERY_N = 4


def is_local_layer(layer_idx: int, global_every_n: int = ERGO_GLOBAL_EVERY_N) -> bool:
    return ((layer_idx + 1) % global_every_n) != 0


def rms_norm_f32(x: torch.Tensor, weight: torch.Tensor, eps: float = ERGO_EPS) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * inv * weight.float()


def spherical_residual(
    res_f32: torch.Tensor,
    branch_bf16: torch.Tensor,
    post_w_f32: torch.Tensor,
    res_scale_f32: torch.Tensor,
    eps: float = ERGO_EPS,
) -> torch.Tensor:
    b_norm = rms_norm_f32(branch_bf16, post_w_f32, eps)
    s = res_scale_f32.float()
    sig = torch.sigmoid(s)
    es = torch.exp(-s)
    res_coef = torch.where(
        s < 1.0,
        torch.sqrt(torch.clamp(1.0 - sig * sig, min=0.0)),
        sig * torch.sqrt(2.0 * es + es * es),
    )
    return sig * b_norm + res_coef * res_f32


def build_rope_table(
    seq_len: int,
    head_dim: int = 128,
    theta: float = ERGO_ROPE_THETA,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    idx = torch.arange(half, dtype=torch.float32)
    exp = (2.0 * idx) / float(head_dim)
    inv_freq = (1.0 / (torch.tensor(theta, dtype=torch.float32) ** exp)).to(torch.float64)
    pos = torch.arange(seq_len, dtype=torch.float64)
    angles = pos[:, None] * inv_freq[None, :]
    cos = torch.cos(angles).to(torch.float32).to(device)
    sin = torch.sin(angles).to(torch.float32).to(device)
    return cos, sin


def apply_interleaved_rope(x_bf16: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x_bf16: [B, T, H, D], cos/sin: [T, D/2] float32
    x0 = x_bf16[..., 0::2].float()
    x1 = x_bf16[..., 1::2].float()
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    r0 = (x0 * c - x1 * s).to(torch.bfloat16)
    r1 = (x1 * c + x0 * s).to(torch.bfloat16)
    return torch.stack((r0, r1), dim=-1).flatten(-2)


def build_local_mask(seq_len: int, window: int = ERGO_LOCAL_WINDOW, device: torch.device | str = "cpu") -> torch.Tensor:
    idx = torch.arange(seq_len, device=device)
    diff = idx[:, None] - idx[None, :]
    return (diff >= 0) & (diff < window)


@torch.inference_mode()
def attention_forward(
    x_bf16: torch.Tensor,
    wqkv: torch.Tensor,
    wo: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    is_local: bool,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    local_mask: torch.Tensor | None,
    num_heads: int = 64,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    eps: float = ERGO_EPS,
) -> torch.Tensor:
    B, T, _ = x_bf16.shape
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    qkv = F.linear(x_bf16, wqkv)
    q = rms_norm_f32(qkv[..., :q_dim].view(B, T, num_heads, head_dim), q_norm, eps).to(torch.bfloat16)
    k = rms_norm_f32(qkv[..., q_dim : q_dim + kv_dim].view(B, T, num_kv_heads, head_dim), k_norm, eps).to(torch.bfloat16)
    v = qkv[..., q_dim + kv_dim :].view(B, T, num_kv_heads, head_dim)
    if is_local:
        assert cos is not None and sin is not None and local_mask is not None
        q = apply_interleaved_rope(q, cos[:T], sin[:T])
        k = apply_interleaved_rope(k, cos[:T], sin[:T])
    # SDPA expects [B, H, T, D]
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    if is_local:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=local_mask[:T, :T], enable_gqa=True)
    else:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    out = out.transpose(1, 2).contiguous().view(B, T, q_dim)
    return F.linear(out, wo)


@torch.inference_mode()
def router_forward(
    x_bf16: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int = 8,
    scaling_factor: float = ERGO_ROUTED_SCALE,
) -> tuple[torch.Tensor, torch.Tensor]:
    # x_bf16: [N, H], gate_kernel: [H, E]
    logits = x_bf16.float() @ gate_kernel.float()
    probs = torch.sigmoid(logits)
    scores = probs + router_bias.float()
    _, top_idx = torch.topk(scores, top_k, dim=-1)
    top_p = probs.gather(-1, top_idx)
    weights = (top_p / (top_p.sum(dim=-1, keepdim=True) + 1e-20) * scaling_factor).to(torch.bfloat16).float()
    return top_idx, weights


@torch.inference_mode()
def dense_ffn_forward(x_bf16: torch.Tensor, up_w: torch.Tensor, down_w: torch.Tensor) -> torch.Tensor:
    h = F.relu(F.linear(x_bf16, up_w).float()).pow(2).to(torch.bfloat16)
    return F.linear(h, down_w)


@torch.inference_mode()
def shared_expert_forward(
    x_bf16: torch.Tensor,
    shared_up: torch.Tensor,
    shared_down: torch.Tensor,
    shared_norm_scale: torch.Tensor,
    eps: float = ERGO_EPS,
) -> torch.Tensor:
    # Ergo-bf16 stores shared_up [H, S] and shared_down [S, H]
    h = F.relu((x_bf16 @ shared_up).float()).pow(2).to(torch.bfloat16)
    out = h @ shared_down
    return rms_norm_f32(out, shared_norm_scale, eps).to(torch.bfloat16)


@torch.inference_mode()
def routed_expert_forward(
    x_e_bf16: torch.Tensor,
    up_kn: torch.Tensor,
    down_kn: torch.Tensor,
    out_norm_scale: torch.Tensor,
    eps: float = ERGO_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (y_norm_bf16 [m, H], h_act_bf16 [m, I])."""
    h = F.relu((x_e_bf16.to(up_kn.dtype) @ up_kn).float()).pow(2).to(torch.bfloat16)
    y_f32 = h.float() @ down_kn.float()
    y_norm = rms_norm_f32(y_f32, out_norm_scale, eps).to(torch.bfloat16)
    return y_norm, h
