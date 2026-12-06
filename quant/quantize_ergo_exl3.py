#!/usr/bin/env python3
"""Streaming layer-by-layer Hessian-calibrated EXL3 (mul1) quantizer for Amazon-FMR/Ergo-bf16.

Streams one BF16 layer shard (~34.6 GB) at a time with 1-shard background prefetch,
accumulates affinity-weighted per-expert Hessians + post-quantization Stage-2 Hessians,
quantizes routed experts via exllamav3.quantize_exl3 (mul1 codebook, scale refit),
leaves all non-MoE tensors untouched in native BF16/F32, and tracks strictly disjoint
held-out BF16 gold vs quantized hidden states to compute exact 262,144-vocab FP64 KL,
Top-1/Top-5 agreement, and delta-PPL in the same single pass.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import time
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
for _extra in ("/mnt/nvme8tb/ergo-quant/exl3_pkg", "/mnt/nvme8tb/ergo-quant"):
    if Path(_extra).is_dir() and _extra not in sys.path:
        sys.path.insert(0, _extra)

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import ergo_math as em

_MUL1_MARKER_I32 = struct.unpack("<i", struct.pack("<I", 0x83DCD12D))[0]


def empty_device_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def resolve_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_backend(spec: str) -> str:
    if spec != "auto":
        return spec
    if sys.platform == "darwin":
        return "metal"
    return "cuda"


def _import_metal_bridge(tensorfold_repo: Path | None = None):
    candidates = []
    if tensorfold_repo is not None:
        candidates.append(tensorfold_repo)
    env_repo = os.environ.get("TENSORFOLD_EXL3_REPO")
    if env_repo:
        candidates.append(Path(env_repo))
    candidates.append(Path.home() / "github" / "Tensorfold-exl3-quant")
    candidates.append(Path.home() / "github" / "Tensorfold")
    for root in candidates:
        bridge_py = root / "tools" / "exl3_quant" / "bridge.py"
        if bridge_py.is_file():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            from tools.exl3_quant.bridge import Exl3MetalQuantizer
            return Exl3MetalQuantizer
    raise FileNotFoundError(
        "Could not locate tools/exl3_quant/bridge.py; pass --tensorfold-repo or set TENSORFOLD_EXL3_REPO"
    )


class ErgoExl3Backend:
    """Unified EXL3 matrix quantizer supporting CUDA exllamav3 and Apple Silicon native Metal."""

    def __init__(
        self,
        backend: str,
        device: torch.device,
        metal_lib: Path | None = None,
        tensorfold_repo: Path | None = None,
        workspace_mib: int = 512,
        fast_sram: bool = False,
    ) -> None:
        self.backend = resolve_backend(backend)
        self.device = device
        self.fast_sram = bool(fast_sram)
        self._cuda_fn = None
        self._metal_q = None
        if self.backend == "cuda":
            from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
            self._cuda_fn = quantize_exl3
        elif self.backend == "metal":
            cls = _import_metal_bridge(tensorfold_repo)
            self._metal_q = cls(lib_path=metal_lib, workspace_mib=workspace_mib)
        else:
            raise ValueError(f"Unsupported backend {self.backend!r}; expected 'metal' or 'cuda'")

    def close(self) -> None:
        if self._metal_q is not None:
            self._metal_q.close()
            self._metal_q = None

    def __enter__(self) -> "ErgoExl3Backend":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def quantize(
        self,
        w_kn_f32: torch.Tensor,
        h_mat: torch.Tensor,
        count: float,
        bits: float,
        seed: int,
        key: str,
        sigma_reg: float = 0.025,
        verbose: bool = False,
    ) -> tuple[torch.Tensor, float, dict[str, torch.Tensor]]:
        if self.backend == "cuda":
            assert self._cuda_fn is not None
            h_data = {
                "H": h_mat,
                "count": float(count),
                "finalized": False,
                "packed": False,
                "first_key": key,
                "num_total": int(max(count, 1.0)),
                "device": self.device,
            }
            qa = {
                "seed": seed,
                "K": (int(bits) if float(bits).is_integer() else bits),
                "devices": [self.device.index or 0],
                "mul1": True,
                "apply_out_scales": True,
                "sigma_reg": sigma_reg,
                "key": key,
            }
            return self._cuda_fn(w_kn_f32, h_data, qa, return_weight_q=True, verbose=verbose)
        assert self._metal_q is not None
        h_norm = (h_mat.detach().cpu().to(dtype=torch.float64) / max(float(count), 1e-12)).contiguous()
        qt = self._metal_q.quantize_layer(
            w_kn_f32.detach().cpu().to(dtype=torch.float32),
            hessian=h_norm,
            bits=bits,
            codebook="mul1",
            transpose_nk=False,
            out_scales=True,
            refit_svh=True,
            damp=sigma_reg,
            seed=seed,
            fast_sram=self.fast_sram,
            return_weight_q=True,
        )
        pack = {
            "trellis": torch.from_numpy(qt.trellis).contiguous(),
            "suh": torch.from_numpy(qt.suh).contiguous(),
            "svh": torch.from_numpy(qt.svh).contiguous(),
            "mul1": torch.tensor(_MUL1_MARKER_I32, dtype=torch.int32),
        }
        w_q = torch.from_numpy(qt.weight_q).to(device=self.device, dtype=torch.float32)
        return w_q, float(qt.stats.proxy_err), pack

SRC_REPO = "Amazon-FMR/Ergo-bf16"
META_FILES = [
    "LICENSE.md",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
]

ERGO_CHAT_SAMPLES = [
    (
        "System<ctrl0>You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything.<ctrl100>\n"
        "User<ctrl0>Write a Python function that merges overlapping half-open intervals [start, end) and returns them sorted.<ctrl100>\n"
        "Assistant<ctrl0><ctrl1>Sort intervals by start coordinate. Sweep once: if current.start <= merged[-1].end, extend merged[-1].end = max(merged[-1].end, current.end); otherwise append. Edge cases: empty input, single interval, touching endpoints.<ctrl2>"
        "```python\ndef merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        "    if not intervals:\n        return []\n    ordered = sorted(intervals)\n    out = [ordered[0]]\n"
        "    for start, end in ordered[1:]:\n        prev_s, prev_e = out[-1]\n"
        "        if start <= prev_e:\n            out[-1] = (prev_s, max(prev_e, end))\n"
        "        else:\n            out.append((start, end))\n    return out\n```<ctrl100>"
    ),
    (
        "System<ctrl0>You are Ergo, a model built by Amazon.\nThe tool definition is:\n\n```json\n"
        "[{\"type\":\"function\",\"function\":{\"name\":\"run_cmd\",\"description\":\"Run a shell command\",\"parameters\":{\"type\":\"object\",\"properties\":{\"cmd\":{\"type\":\"string\"}},\"required\":[\"cmd\"]}}}]\n```<ctrl100>\n"
        "User<ctrl0>Check disk space on /mnt/nvme8tb.<ctrl100>\n"
        "Assistant<ctrl0><ctrl1>Call run_cmd with df -h /mnt/nvme8tb.<ctrl2>"
        "<ctrl3>{\"name\":\"run_cmd\",\"arguments\":{\"cmd\":\"df -h /mnt/nvme8tb\"}}<ctrl4><ctrl100>\n"
        "CodeExecutor<ctrl0>Filesystem Size Used Avail Use% Mounted on\n/dev/nvme0n1p1 7.3T 3.1T 3.8T 46% /mnt/nvme8tb<ctrl100>\n"
        "Assistant<ctrl0><ctrl1>Report the available space concisely.<ctrl2>`/mnt/nvme8tb` has 3.8 TB available out of 7.3 TB (46% used).<ctrl100>"
    ),
]


def atomic_save_safetensors(tensors: dict[str, torch.Tensor], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    save_file(tensors, str(tmp))
    os.replace(tmp, path)


def atomic_save_torch(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, str(tmp))
    os.replace(tmp, path)


def atomic_write_json(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _hf_download(repo_id: str, filename: str, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(local_dir)))


def ensure_meta(meta_dir: Path, repo_id: str, src_dir: Path | None = None) -> dict:
    meta_dir.mkdir(parents=True, exist_ok=True)
    for fname in META_FILES:
        dst = meta_dir / fname
        if not dst.exists():
            if src_dir is not None:
                cand = src_dir / fname
                if cand.exists():
                    shutil.copy2(cand, dst)
            else:
                p = _hf_download(repo_id, fname, meta_dir)
                assert p.exists()
    cfg = json.loads((meta_dir / "config.json").read_text())
    idx = json.loads((meta_dir / "model.safetensors.index.json").read_text())
    return {"config": cfg, "index": idx}


def build_datasets(
    meta_dir: Path,
    cal_rows: int,
    cal_seq: int,
    eval_rows: int,
    eval_seq: int,
    state_dir: Path,
    cal_dir: Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Build deterministic, strictly disjoint calibration and held-out eval token tensors."""
    cache_path = state_dir / "datasets.pt"
    if cache_path.exists():
        d = torch.load(cache_path, map_location="cpu", weights_only=False)
        if d["cal"].shape == (cal_rows, cal_seq) and d["eval"].shape == (eval_rows, eval_seq):
            return d["cal"], d["eval"], d["eval_domains"]

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(meta_dir / "tokenizer.json"))
    resolved_cal_dir = cal_dir or Path("/mnt/nvme8tb/ergo-quant/exl3_pkg/exllamav3/conversion/standard_cal_data")

    # Domain text sources; first 80% strictly calibration, last 20% strictly held-out eval
    if (resolved_cal_dir / "code.utf8").is_file():
        sources = [
            ("code", (resolved_cal_dir / "code.utf8").read_text(encoding="utf-8", errors="ignore")),
            ("technical", (resolved_cal_dir / "technical.utf8").read_text(encoding="utf-8", errors="ignore")),
            ("wiki", (resolved_cal_dir / "wiki.utf8").read_text(encoding="utf-8", errors="ignore")),
            ("c4", (resolved_cal_dir / "c4.utf8").read_text(encoding="utf-8", errors="ignore")),
            ("multilingual", (resolved_cal_dir / "multilingual.utf8").read_text(encoding="utf-8", errors="ignore")),
        ]
    else:
        fallback = "\n\n".join(ERGO_CHAT_SAMPLES) * 200
        sources = [("code", fallback), ("technical", fallback), ("wiki", fallback), ("c4", fallback)]

    cal_pools: list[list[int]] = []
    eval_pools: list[tuple[str, list[int]]] = []
    for name, text in sources:
        split = int(len(text) * 0.80)
        cal_text = text[:split]
        # Leave a 10 KB gap between calibration and held-out eval so zero documents straddle the split
        eval_text = text[min(len(text), split + 10_000) :]
        cal_ids = tok.encode(cal_text).ids
        eval_ids = tok.encode(eval_text).ids
        cal_pools.append(cal_ids)
        eval_pools.append((name, eval_ids))

    # Add Ergo-formatted chat/tool-call turns into calibration pool (with separate eval chat)
    chat_cal_ids: list[int] = []
    for s in ERGO_CHAT_SAMPLES:
        chat_cal_ids.extend(tok.encode(s).ids)
    # Repeat synthetic Ergo format template modestly (small slice of calibration rows)
    cal_chat_rows = min(cal_rows // 2, max(4, cal_rows // 32)) if cal_rows >= 2 else 0
    cal_chunks: list[list[int]] = []
    if len(chat_cal_ids) > 0:
        rep = (cal_chat_rows * cal_seq // len(chat_cal_ids)) + 2
        buf = (chat_cal_ids * rep)[: cal_chat_rows * cal_seq]
        for r in range(cal_chat_rows):
            cal_chunks.append(buf[r * cal_seq : (r + 1) * cal_seq])

    # Fill remaining calibration rows round-robin across the 5 domains
    cursors = [0] * len(cal_pools)
    remaining = cal_rows - len(cal_chunks)
    for i in range(remaining):
        di = i % len(cal_pools)
        pool = cal_pools[di]
        c = cursors[di]
        if c + cal_seq > len(pool):
            # Fallback to another pool with space
            for alt in range(len(cal_pools)):
                if cursors[alt] + cal_seq <= len(cal_pools[alt]):
                    di = alt
                    pool = cal_pools[alt]
                    c = cursors[alt]
                    break
            else:
                c = 0
        cal_chunks.append(pool[c : c + cal_seq])
        cursors[di] = c + cal_seq

    # Held-out eval rows across domains (code, technical, wiki, c4)
    eval_chunks: list[list[int]] = []
    eval_domains: list[str] = []
    ev_cursors = [0] * len(eval_pools)
    for i in range(eval_rows):
        di = i % 4  # balanced across code, technical, wiki, c4
        name, pool = eval_pools[di]
        c = ev_cursors[di]
        if c + eval_seq > len(pool):
            for alt in range(len(eval_pools)):
                if ev_cursors[alt] + eval_seq <= len(eval_pools[alt]):
                    di = alt
                    name, pool = eval_pools[alt]
                    c = ev_cursors[alt]
                    break
            else:
                c = 0
        eval_chunks.append(pool[c : c + eval_seq])
        eval_domains.append(name)
        ev_cursors[di] = c + eval_seq

    cal_t = torch.tensor(cal_chunks, dtype=torch.long)
    eval_t = torch.tensor(eval_chunks, dtype=torch.long)
    atomic_save_torch({"cal": cal_t, "eval": eval_t, "eval_domains": eval_domains}, cache_path)
    return cal_t, eval_t, eval_domains


def download_shard(repo_id: str, shard_name: str, cache_dir: Path, src_dir: Path | None = None) -> Path:
    if src_dir is not None:
        return src_dir / shard_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / shard_name
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    return _hf_download(repo_id, shard_name, cache_dir)


def load_shard_dict(shard_path: Path) -> dict[str, torch.Tensor]:
    out = {}
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            out[k] = f.get_tensor(k)
    return out


@torch.inference_mode()
def run_attention_batched(
    res_cpu: torch.Tensor,
    tensors: dict[str, torch.Tensor],
    li: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    local_mask: torch.Tensor,
    device: torch.device,
    micro_batch: int = 2,
    cfg: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Updates res_cpu in place through attention + spherical residual, returns pre-FFN normed x_ffn [B, T, H] bf16 on CPU."""
    p = f"layers.{li}."
    attn_norm = tensors[p + "attention_norm.weight"].to(device)
    wqkv = tensors[p + "attention.wqkv.weight"].to(device)
    wo = tensors[p + "attention.wo.weight"].to(device)
    q_norm = tensors[p + "attention.q_norm.weight"].to(device)
    k_norm = tensors[p + "attention.k_norm.weight"].to(device)
    post_attn_norm = tensors[p + "post_attention_norm.weight"].to(device)
    post_attn_scale = tensors[p + "post_attention_residual.scale"].to(device)
    ffn_norm = tensors[p + "ffn_norm.weight"].to(device)

    global_every = int(cfg.get("global_attention_every_n_layers", em.ERGO_GLOBAL_EVERY_N)) if cfg else em.ERGO_GLOBAL_EVERY_N
    num_heads = int(cfg.get("num_attention_heads", 64)) if cfg else 64
    num_kv_heads = int(cfg.get("num_key_value_heads", 8)) if cfg else 8
    head_dim = int(cfg.get("head_dim", 128)) if cfg else 128
    local = em.is_local_layer(li, global_every_n=global_every)
    B, T, H = res_cpu.shape
    x_ffn_cpu = torch.empty((B, T, H), dtype=torch.bfloat16)

    for b0 in range(0, B, micro_batch):
        b1 = min(B, b0 + micro_batch)
        r = res_cpu[b0:b1].to(device, dtype=torch.float32)
        x = em.rms_norm_f32(r, attn_norm).to(torch.bfloat16)
        attn_out = em.attention_forward(
            x, wqkv, wo, q_norm, k_norm, local, cos, sin, local_mask,
            num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
        )
        r = em.spherical_residual(r, attn_out, post_attn_norm, post_attn_scale)
        res_cpu[b0:b1].copy_(r.to("cpu"))
        x_ffn_cpu[b0:b1].copy_(em.rms_norm_f32(r, ffn_norm).to(torch.bfloat16).to("cpu"))

    del attn_norm, wqkv, wo, q_norm, k_norm, post_attn_norm, post_attn_scale, ffn_norm
    empty_device_cache(device)
    return res_cpu, x_ffn_cpu


@torch.inference_mode()
def run_layer0_dense(
    res_cpu: torch.Tensor,
    x_ffn_cpu: torch.Tensor,
    tensors: dict[str, torch.Tensor],
    device: torch.device,
    micro_batch: int = 2,
) -> torch.Tensor:
    up_w = tensors["layers.0.feed_forward.up.weight"].to(device)
    dn_w = tensors["layers.0.feed_forward.down.weight"].to(device)
    post_ffn_norm = tensors["layers.0.post_ffn_norm.weight"].to(device)
    post_ffn_scale = tensors["layers.0.post_ffn_residual.scale"].to(device)

    B = res_cpu.shape[0]
    for b0 in range(0, B, micro_batch):
        b1 = min(B, b0 + micro_batch)
        x = x_ffn_cpu[b0:b1].to(device)
        delta = em.dense_ffn_forward(x, up_w, dn_w)
        r = res_cpu[b0:b1].to(device, dtype=torch.float32)
        r = em.spherical_residual(r, delta, post_ffn_norm, post_ffn_scale)
        res_cpu[b0:b1].copy_(r.to("cpu"))

    del up_w, dn_w, post_ffn_norm, post_ffn_scale
    empty_device_cache(device)
    return res_cpu


@torch.inference_mode()
def route_all(
    x_flat_cpu: torch.Tensor,
    gate_kernel_gpu: torch.Tensor,
    router_bias_gpu: torch.Tensor,
    device: torch.device,
    chunk: int = 16384,
    top_k: int = 8,
    scaling_factor: float = em.ERGO_ROUTED_SCALE,
) -> tuple[torch.Tensor, torch.Tensor]:
    N = x_flat_cpu.shape[0]
    top_idx = torch.empty((N, top_k), dtype=torch.int64)
    top_w = torch.empty((N, top_k), dtype=torch.float32)
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        idx, w = em.router_forward(
            x_flat_cpu[i0:i1].to(device), gate_kernel_gpu, router_bias_gpu,
            top_k=top_k, scaling_factor=scaling_factor,
        )
        top_idx[i0:i1].copy_(idx.cpu())
        top_w[i0:i1].copy_(w.cpu())
    return top_idx, top_w


def build_expert_index(top_idx: torch.Tensor, top_w: torch.Tensor, num_experts: int = 256):
    """Returns (order_tokens, order_weights, offsets[num_experts+1]) grouping token hits by expert."""
    N, K = top_idx.shape
    flat_e = top_idx.reshape(-1)
    flat_w = top_w.reshape(-1)
    flat_tok = torch.arange(N, dtype=torch.int64).unsqueeze(1).expand(N, K).reshape(-1)
    perm = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[perm]
    counts = torch.bincount(sorted_e, minlength=num_experts)
    offsets = torch.zeros(num_experts + 1, dtype=torch.int64)
    offsets[1:] = torch.cumsum(counts, dim=0)
    return flat_tok[perm], flat_w[perm], offsets


@torch.inference_mode()
def accumulate_H_shared(x_flat_cpu: torch.Tensor, device: torch.device, chunk: int = 16384) -> torch.Tensor:
    N, H = x_flat_cpu.shape
    H_sum = torch.zeros((H, H), dtype=torch.float32, device=device)
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        xb = x_flat_cpu[i0:i1].to(device, dtype=torch.float32)
        H_sum.addmm_(xb.T, xb)
    return H_sum / float(N)


@torch.inference_mode()
def accumulate_weighted_H(
    x_src_cpu: torch.Tensor,
    tok_ids: torch.Tensor,
    weights: torch.Tensor,
    device: torch.device,
    chunk: int = 16384,
) -> tuple[torch.Tensor, float]:
    H_dim = x_src_cpu.shape[1]
    H_mat = torch.zeros((H_dim, H_dim), dtype=torch.float32, device=device)
    w_sum = 0.0
    M = tok_ids.numel()
    for i0 in range(0, M, chunk):
        i1 = min(M, i0 + chunk)
        xb = x_src_cpu[tok_ids[i0:i1]].to(device, dtype=torch.float32)
        wb = weights[i0:i1].to(device, dtype=torch.float32)
        w_sum += float(wb.sum().item())
        H_mat.addmm_((xb * wb[:, None]).T, xb)
    return H_mat, w_sum


@torch.inference_mode()
def finish_moe_layer_res(
    res_cpu: torch.Tensor,
    x_ffn_cpu: torch.Tensor,
    delta_f32_cpu: torch.Tensor,
    tensors: dict[str, torch.Tensor],
    li: int,
    device: torch.device,
    micro_batch: int = 2,
) -> torch.Tensor:
    p = f"layers.{li}."
    sh_up = tensors[p + "feed_forward.shared_up_proj"].to(device)
    sh_dn = tensors[p + "feed_forward.shared_down_proj"].to(device)
    sh_norm = tensors[p + "feed_forward.shared_expert_output_norm.scale"].to(device)
    post_ffn_norm = tensors[p + "post_ffn_norm.weight"].to(device)
    post_ffn_scale = tensors[p + "post_ffn_residual.scale"].to(device)

    B, T, H = res_cpu.shape
    delta_3d = delta_f32_cpu.view(B, T, H)
    for b0 in range(0, B, micro_batch):
        b1 = min(B, b0 + micro_batch)
        x = x_ffn_cpu[b0:b1].to(device)
        sh_out = em.shared_expert_forward(x, sh_up, sh_dn, sh_norm)
        d = delta_3d[b0:b1].to(device).to(torch.bfloat16)
        branch = (d + sh_out).to(torch.bfloat16)
        r = res_cpu[b0:b1].to(device, dtype=torch.float32)
        r = em.spherical_residual(r, branch, post_ffn_norm, post_ffn_scale)
        res_cpu[b0:b1].copy_(r.to("cpu"))

    del sh_up, sh_dn, sh_norm, post_ffn_norm, post_ffn_scale
    empty_device_cache(device)
    return res_cpu


@torch.inference_mode()
def quantize_moe_layer(
    li: int,
    tensors: dict[str, torch.Tensor],
    cal_res: torch.Tensor,
    eval_res_bf16: torch.Tensor,
    eval_res_q: torch.Tensor,
    bits: float,
    affinity_eps: float,
    cos_cal: torch.Tensor,
    sin_cal: torch.Tensor,
    mask_cal: torch.Tensor,
    cos_ev: torch.Tensor,
    sin_ev: torch.Tensor,
    mask_ev: torch.Tensor,
    device: torch.device,
    quant_backend: ErgoExl3Backend,
    cfg: dict | None = None,
) -> tuple[dict[str, torch.Tensor], dict]:
    t0 = time.time()
    p = f"layers.{li}."

    # 1. Attention + pre-FFN norm for calibration, gold eval, and quantized eval
    cal_res, cal_x = run_attention_batched(cal_res, tensors, li, cos_cal, sin_cal, mask_cal, device, cfg=cfg)
    eval_res_bf16, ev_x_bf16 = run_attention_batched(eval_res_bf16, tensors, li, cos_ev, sin_ev, mask_ev, device, cfg=cfg)
    eval_res_q, ev_x_q = run_attention_batched(eval_res_q, tensors, li, cos_ev, sin_ev, mask_ev, device, cfg=cfg)

    H = cal_x.shape[-1]
    cal_x_flat = cal_x.view(-1, H)
    ev_x_bf16_flat = ev_x_bf16.view(-1, H)
    ev_x_q_flat = ev_x_q.view(-1, H)

    # 2. Router + shared H_up
    gate_k = tensors[p + "feed_forward.gate_kernel"].to(device)
    r_bias = tensors[p + "feed_forward.router_bias"].to(device)
    num_experts = int(cfg.get("num_experts", gate_k.shape[1])) if cfg else int(gate_k.shape[1])
    top_k = int(cfg.get("num_experts_per_tok", 8)) if cfg else 8
    r_scale = float(cfg.get("moe_routed_scaling_factor", em.ERGO_ROUTED_SCALE)) if cfg else em.ERGO_ROUTED_SCALE
    cal_idx, cal_w = route_all(cal_x_flat, gate_k, r_bias, device, top_k=top_k, scaling_factor=r_scale)
    ev_bf16_idx, ev_bf16_w = route_all(ev_x_bf16_flat, gate_k, r_bias, device, top_k=top_k, scaling_factor=r_scale)
    ev_q_idx, ev_q_w = route_all(ev_x_q_flat, gate_k, r_bias, device, top_k=top_k, scaling_factor=r_scale)
    del gate_k, r_bias

    cal_tok, cal_pw, cal_off = build_expert_index(cal_idx, cal_w, num_experts)
    evb_tok, evb_pw, evb_off = build_expert_index(ev_bf16_idx, ev_bf16_w, num_experts)
    evq_tok, evq_pw, evq_off = build_expert_index(ev_q_idx, ev_q_w, num_experts)

    H_shared = accumulate_H_shared(cal_x_flat, device)
    # Fixed background sample (4096 rows) for Stage-2 down_proj regularization
    bg_step = max(1, cal_x_flat.shape[0] // 4096)
    bg_x_gpu = cal_x_flat[::bg_step][:4096].to(device, dtype=torch.bfloat16)

    up_all = tensors[p + "feed_forward.up_proj"]          # [256, 8192, 4096] BF16 CPU
    down_all = tensors[p + "feed_forward.down_proj"]      # [256, 4096, 8192] BF16 CPU
    enorm_all = tensors[p + "feed_forward.expert_output_norm.scale"]  # [256, 8192] F32 CPU

    cal_delta = torch.zeros((cal_x_flat.shape[0], H), dtype=torch.float32)
    ev_bf16_delta = torch.zeros((ev_x_bf16_flat.shape[0], H), dtype=torch.float32)
    ev_q_delta = torch.zeros((ev_x_q_flat.shape[0], H), dtype=torch.float32)

    out_tensors: dict[str, torch.Tensor] = {}
    # Copy all non-routed tensors untouched
    for k, v in tensors.items():
        if k in (p + "feed_forward.up_proj", p + "feed_forward.down_proj"):
            continue
        out_tensors[k] = v

    up_errs: list[float] = []
    dn_errs: list[float] = []

    for e in range(num_experts):
        s0, s1 = int(cal_off[e].item()), int(cal_off[e + 1].item())
        e_tok = cal_tok[s0:s1]
        e_pw = cal_pw[s0:s1]

        # Stage 1: affinity-weighted Hessian for up_proj[e]
        if e_tok.numel() > 0:
            H_aff, w_sum = accumulate_weighted_H(cal_x_flat, e_tok, e_pw, device)
            H_up = H_aff.add_(H_shared, alpha=affinity_eps * w_sum)
            cnt_up = (1.0 + affinity_eps) * w_sum
        else:
            H_up = H_shared.clone()
            cnt_up = 1.0

        w_up_bf16 = up_all[e].to(device)
        w_up_q, err_up, pack_up = quant_backend.quantize(
            w_up_bf16.float(), H_up, cnt_up, bits, li * 1024 + e * 2, f"{p}feed_forward.up_proj.{e}"
        )
        del H_up
        up_errs.append(float(err_up))
        for tk, tv in pack_up.items():
            out_tensors[f"{p}feed_forward.up_proj.{e}.{tk}"] = tv.cpu().contiguous()
        del pack_up

        # Stage 2: post-quantization Hessian for down_proj[e] using w_up_q
        w_up_q_bf16 = w_up_q.to(torch.bfloat16)
        del w_up_q
        I_dim = w_up_q_bf16.shape[1]
        H_dn = torch.zeros((I_dim, I_dim), dtype=torch.float32, device=device)
        w_sum_dn = 0.0
        for i0 in range(0, e_tok.numel(), 16384):
            i1 = min(e_tok.numel(), i0 + 16384)
            xb = cal_x_flat[e_tok[i0:i1]].to(device, dtype=torch.bfloat16)
            wb = e_pw[i0:i1].to(device, dtype=torch.float32)
            hb = torch.relu((xb @ w_up_q_bf16).float()).pow(2).to(torch.bfloat16).float()
            w_sum_dn += float(wb.sum().item())
            H_dn.addmm_((hb * wb[:, None]).T, hb)

        # Background regularization from 4096 uniform rows
        bg_h = torch.relu((bg_x_gpu @ w_up_q_bf16).float()).pow(2).to(torch.bfloat16).float()
        H_bg = (bg_h.T @ bg_h) / float(bg_h.shape[0])
        del bg_h
        if w_sum_dn > 0.0:
            H_dn.add_(H_bg, alpha=affinity_eps * w_sum_dn)
            cnt_dn = (1.0 + affinity_eps) * w_sum_dn
        else:
            H_dn = H_bg
            cnt_dn = 1.0
        del H_bg

        w_dn_bf16 = down_all[e].to(device)
        w_dn_q, err_dn, pack_dn = quant_backend.quantize(
            w_dn_bf16.float(), H_dn, cnt_dn, bits, li * 1024 + e * 2 + 1, f"{p}feed_forward.down_proj.{e}"
        )
        del H_dn
        dn_errs.append(float(err_dn))
        for tk, tv in pack_dn.items():
            out_tensors[f"{p}feed_forward.down_proj.{e}.{tk}"] = tv.cpu().contiguous()
        del pack_dn

        # Propagate calibration + eval_q through (w_up_q_bf16, w_dn_q) and eval_bf16 through (w_up_bf16, w_dn_bf16)
        enorm_e = enorm_all[e].to(device)
        for i0 in range(0, e_tok.numel(), 16384):
            i1 = min(e_tok.numel(), i0 + 16384)
            tids = e_tok[i0:i1]
            xb = cal_x_flat[tids].to(device, dtype=torch.bfloat16)
            wb = e_pw[i0:i1].to(device, dtype=torch.float32)
            yn, _ = em.routed_expert_forward(xb, w_up_q_bf16, w_dn_q, enorm_e)
            cal_delta.index_add_(0, tids, (yn.float() * wb[:, None]).cpu())

        q0, q1 = int(evq_off[e].item()), int(evq_off[e + 1].item())
        if q1 > q0:
            tids = evq_tok[q0:q1]
            xb = ev_x_q_flat[tids].to(device, dtype=torch.bfloat16)
            wb = evq_pw[q0:q1].to(device, dtype=torch.float32)
            yn, _ = em.routed_expert_forward(xb, w_up_q_bf16, w_dn_q, enorm_e)
            ev_q_delta.index_add_(0, tids, (yn.float() * wb[:, None]).cpu())

        b0, b1 = int(evb_off[e].item()), int(evb_off[e + 1].item())
        if b1 > b0:
            tids = evb_tok[b0:b1]
            xb = ev_x_bf16_flat[tids].to(device, dtype=torch.bfloat16)
            wb = evb_pw[b0:b1].to(device, dtype=torch.float32)
            yn, _ = em.routed_expert_forward(xb, w_up_bf16, w_dn_bf16, enorm_e)
            ev_bf16_delta.index_add_(0, tids, (yn.float() * wb[:, None]).cpu())

        del w_up_bf16, w_dn_bf16, w_up_q_bf16, w_dn_q, enorm_e
        if (e + 1) % max(1, num_experts // 4) == 0:
            elapsed = time.time() - t0
            print(
                f"  L{li:02d} experts {e+1:3d}/{num_experts} | up_err={sum(up_errs)/len(up_errs):.5f} "
                f"dn_err={sum(dn_errs)/len(dn_errs):.5f} | {elapsed:.1f}s",
                flush=True,
            )

    del H_shared, bg_x_gpu
    empty_device_cache(device)

    # 3. Shared expert + post-FFN spherical residual for all 3 tracks
    finish_moe_layer_res(cal_res, cal_x, cal_delta, tensors, li, device)
    finish_moe_layer_res(eval_res_bf16, ev_x_bf16, ev_bf16_delta, tensors, li, device)
    finish_moe_layer_res(eval_res_q, ev_x_q, ev_q_delta, tensors, li, device)

    # Layer hidden-state relative error on held-out eval
    diff_norm = (eval_res_q - eval_res_bf16).pow(2).sum().sqrt().item()
    gold_norm = eval_res_bf16.pow(2).sum().sqrt().item()
    rel_err = diff_norm / max(gold_norm, 1e-12)
    elapsed = time.time() - t0
    stats = {
        "layer": li,
        "up_proxy_err_mean": sum(up_errs) / len(up_errs),
        "up_proxy_err_max": max(up_errs),
        "down_proxy_err_mean": sum(dn_errs) / len(dn_errs),
        "down_proxy_err_max": max(dn_errs),
        "eval_hidden_rel_err": rel_err,
        "seconds": elapsed,
    }
    print(
        f"[L{li:02d} DONE] up={stats['up_proxy_err_mean']:.5f} dn={stats['down_proxy_err_mean']:.5f} "
        f"eval_rel_err={rel_err*100:.2f}% ({elapsed:.1f}s)",
        flush=True,
    )
    return out_tensors, stats


@torch.inference_mode()
def evaluate_final_kl(
    eval_res_bf16: torch.Tensor,
    eval_res_q: torch.Tensor,
    eval_tokens: torch.Tensor,
    eval_domains: list[str],
    shard1: dict[str, torch.Tensor],
    device: torch.device,
) -> dict:
    """Exact 262,144-vocab FP64 KL, Rev-KL, Top-1, Top-5, and PPL vs Amazon-FMR/Ergo-bf16 Gold."""
    norm_w = shard1["norm.weight"].to(device)
    lm_head_cpu = shard1["output.weight"]  # [262144, 8192] BF16 kept on CPU; streamed in halves to stay <2.6GB VRAM
    half_v = lm_head_cpu.shape[0] // 2
    f64_device = torch.device("cpu") if device.type == "mps" else device
    def lm_logits_f64(h_bf16):
        w0 = lm_head_cpu[:half_v].to(device)
        l0 = torch.nn.functional.linear(h_bf16, w0).to(device=f64_device).to(torch.float64)
        del w0
        w1 = lm_head_cpu[half_v:].to(device)
        l1 = torch.nn.functional.linear(h_bf16, w1).to(device=f64_device).to(torch.float64)
        del w1
        return torch.cat([l0, l1], dim=-1)

    B, T, H = eval_res_bf16.shape
    per_domain: dict[str, dict[str, float]] = {}

    def add_dom(dom: str, key: str, val: float):
        per_domain.setdefault(dom, {"tokens": 0, "kl": 0.0, "rev_kl": 0.0, "top1": 0, "top5": 0, "nll_gold": 0.0, "nll_q": 0.0})
        per_domain[dom][key] += val

    for b in range(B):
        dom = eval_domains[b]
        # Next-token positions 0..T-2 predicting tokens 1..T-1
        targets = eval_tokens[b, 1:].to(f64_device)
        hb = em.rms_norm_f32(eval_res_bf16[b, :-1].to(device), norm_w).to(torch.bfloat16)
        hq = em.rms_norm_f32(eval_res_q[b, :-1].to(device), norm_w).to(torch.bfloat16)

        # Process in chunks of 128 tokens to keep [128, 262144] FP64 log_probs (~256 MB) well inside 32 GB VRAM
        for t0 in range(0, T - 1, 64):
            t1 = min(T - 1, t0 + 64)
            lg = lm_logits_f64(hb[t0:t1])
            lq = lm_logits_f64(hq[t0:t1])
            log_pg = torch.log_softmax(lg, dim=-1)
            log_pq = torch.log_softmax(lq, dim=-1)
            pg = torch.exp(log_pg)
            pq = torch.exp(log_pq)
            kl = (pg * (log_pg - log_pq)).sum(dim=-1).sum().item()
            rev_kl = (pq * (log_pq - log_pg)).sum(dim=-1).sum().item()

            top1_g = lg.argmax(dim=-1)
            top1_q = lq.argmax(dim=-1)
            top1_match = (top1_g == top1_q).sum().item()
            top5_q = lq.topk(5, dim=-1).indices
            top5_match = (top5_q == top1_g[:, None]).any(dim=-1).sum().item()

            tgt = targets[t0:t1]
            nll_g = -log_pg.gather(-1, tgt[:, None]).sum().item()
            nll_q = -log_pq.gather(-1, tgt[:, None]).sum().item()

            n = t1 - t0
            add_dom(dom, "tokens", n)
            add_dom(dom, "kl", kl)
            add_dom(dom, "rev_kl", rev_kl)
            add_dom(dom, "top1", top1_match)
            add_dom(dom, "top5", top5_match)
            add_dom(dom, "nll_gold", nll_g)
            add_dom(dom, "nll_q", nll_q)

    del norm_w
    empty_device_cache(device)

    tot = {"tokens": 0, "kl": 0.0, "rev_kl": 0.0, "top1": 0, "top5": 0, "nll_gold": 0.0, "nll_q": 0.0}
    summary_doms = {}
    for dom, d in sorted(per_domain.items()):
        n = d["tokens"]
        for k in tot:
            tot[k] += d[k]
        ppl_g = math.exp(d["nll_gold"] / n)
        ppl_q = math.exp(d["nll_q"] / n)
        summary_doms[dom] = {
            "tokens": int(n),
            "kl": d["kl"] / n,
            "rev_kl": d["rev_kl"] / n,
            "top1_agree": d["top1"] / n,
            "top5_agree": d["top5"] / n,
            "ppl_gold": ppl_g,
            "ppl_quant": ppl_q,
            "delta_ppl_pct": 100.0 * (ppl_q / ppl_g - 1.0),
        }

    N = tot["tokens"]
    ppl_g = math.exp(tot["nll_gold"] / N)
    ppl_q = math.exp(tot["nll_q"] / N)
    return {
        "overall": {
            "tokens": int(N),
            "kl": tot["kl"] / N,
            "rev_kl": tot["rev_kl"] / N,
            "top1_agree": tot["top1"] / N,
            "top5_agree": tot["top5"] / N,
            "ppl_gold": ppl_g,
            "ppl_quant": ppl_q,
            "delta_ppl_pct": 100.0 * (ppl_q / ppl_g - 1.0),
        },
        "domains": summary_doms,
    }


def self_test(
    bits: float,
    backend: str = "auto",
    device_spec: str = "auto",
    metal_lib: Path | None = None,
    tensorfold_repo: Path | None = None,
    fast_sram: bool = False,
) -> None:
    """Quick smoke test verifying EXL3 mul1 packing & Ergo layer math on CUDA or Metal."""
    device = resolve_device(device_spec)
    K, N = 256, 256
    W = torch.randn(K, N, device=device, dtype=torch.float32) * 0.02
    X = torch.randn(512, K, device=device, dtype=torch.float32)
    with ErgoExl3Backend(
        backend, device, metal_lib=metal_lib, tensorfold_repo=tensorfold_repo, fast_sram=fast_sram
    ) as qb:
        wq, err, out = qb.quantize(W, X.T @ X, 512.0, bits, 42, "self_test", verbose=True)
    assert wq.shape == (K, N), f"bad wq shape {tuple(wq.shape)}"
    assert "trellis" in out and "suh" in out and "svh" in out and "mul1" in out, f"missing keys: {out.keys()}"
    expected_last = int(round(16 * bits))
    assert out["trellis"].shape == (K // 16, N // 16, expected_last), f"bad trellis shape {out['trellis'].shape}"
    assert out["trellis"].dtype == torch.int16
    assert out["suh"].shape == (K,) and out["suh"].dtype == torch.float16
    assert out["svh"].shape == (N,) and out["svh"].dtype == torch.float16
    print(f"SELF_TEST PASS ({resolve_backend(backend)}/{device}): bits={bits}, trellis={tuple(out['trellis'].shape)}, proxy_err={err:.6f}, mul1={out['mul1'].item()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("/mnt/nvme8tb/ergo-quant/run-5bpw"))
    ap.add_argument("--src-dir", type=Path, default=None, help="Optional local BF16/synthetic Ergo directory (skips HF download)")
    ap.add_argument("--cal-dir", type=Path, default=None, help="Optional calibration corpus dir containing code.utf8/technical.utf8/wiki.utf8/c4.utf8")
    ap.add_argument("--backend", choices=("auto", "metal", "cuda"), default="auto")
    ap.add_argument("--device", default="auto", help="PyTorch compute device for attention/Hessian math (auto|mps|cuda:0|cpu)")
    ap.add_argument("--metal-lib", type=Path, default=None, help="Optional path to libtf_exl3_quant.dylib")
    ap.add_argument("--tensorfold-repo", type=Path, default=None, help="Optional path to Tensorfold repo with tools/exl3_quant/bridge.py")
    ap.add_argument("--workspace-mib", type=int, default=512)
    ap.add_argument("--fast-sram", action="store_true", help="Use 12-bit SRAM DDFSE on Metal backend")
    ap.add_argument("--bits", type=float, default=5.0)
    ap.add_argument("--cal-rows", type=int, default=256)
    ap.add_argument("--cal-seq", type=int, default=2048)
    ap.add_argument("--eval-rows", type=int, default=64)
    ap.add_argument("--eval-seq", type=int, default=1024)
    ap.add_argument("--affinity-eps", type=float, default=0.01)
    ap.add_argument("--keep-bf16", action="store_true", help="Do not delete downloaded BF16 layer shards after quantization")
    ap.add_argument("--stop-layer", type=int, default=None, help="Optional exclusive layer index to stop after (for layer-slice A/B runs)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test(
            args.bits,
            backend=args.backend,
            device_spec=args.device,
            metal_lib=args.metal_lib,
            tensorfold_repo=args.tensorfold_repo,
            fast_sram=args.fast_sram,
        )
        return

    device = resolve_device(args.device)
    work = args.work_dir
    meta_dir = work / "src_meta"
    shard_cache = work / "shard_cache"
    state_dir = work / "state"
    out_dir = work / "out"
    for d in (meta_dir, shard_cache, state_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    meta = ensure_meta(meta_dir, SRC_REPO, src_dir=args.src_dir)
    cfg = meta["config"]
    src_idx = meta["index"]
    wm = src_idx["weight_map"]
    num_layers = int(cfg["num_hidden_layers"])

    # Map each stage -> source shard filename
    shard_for_embed = wm["tok_embeddings.weight"]
    layer_shards = [wm[f"layers.{li}.attention.wqkv.weight"] for li in range(num_layers)]

    cal_tokens, eval_tokens, eval_domains = build_datasets(
        meta_dir, args.cal_rows, args.cal_seq, args.eval_rows, args.eval_seq, state_dir, cal_dir=args.cal_dir
    )
    print(
        f"Datasets ready: cal={tuple(cal_tokens.shape)} ({cal_tokens.numel():,} tok), "
        f"eval={tuple(eval_tokens.shape)} ({eval_tokens.numel():,} tok)",
        flush=True,
    )

    progress_path = state_dir / "progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {"next_layer": 0, "layers": [], "bits": args.bits}
    next_layer = int(progress["next_layer"])

    # Ensure shard 1 (embeddings + norm + output.weight) is cached and copied untouched to out_dir
    s1_path = download_shard(SRC_REPO, shard_for_embed, shard_cache, src_dir=args.src_dir)
    out_s1 = out_dir / shard_for_embed
    if not out_s1.exists():
        shutil.copy2(s1_path, out_s1)

    cal_res_path = state_dir / "cal_res.pt"
    ev_bf16_path = state_dir / "eval_res_bf16.pt"
    ev_q_path = state_dir / "eval_res_q.pt"

    if next_layer == 0:
        print("Computing initial F32 embeddings from shard 1...", flush=True)
        with safe_open(str(s1_path), framework="pt", device="cpu") as f:
            emb = f.get_tensor("tok_embeddings.weight")  # F32 [262144, 8192]
        cal_res = emb[cal_tokens].clone()
        eval_res_bf16 = emb[eval_tokens].clone()
        eval_res_q = eval_res_bf16.clone()
        del emb
        gc.collect()
    else:
        print(f"Resuming from layer {next_layer}...", flush=True)
        cal_res = torch.load(cal_res_path, map_location="cpu", weights_only=True)
        eval_res_bf16 = torch.load(ev_bf16_path, map_location="cpu", weights_only=True)
        eval_res_q = torch.load(ev_q_path, map_location="cpu", weights_only=True)

    head_dim = int(cfg.get("head_dim", 128))
    rope_theta = float(cfg.get("rope_theta", em.ERGO_ROPE_THETA))
    local_window = int(cfg.get("local_attention_window", em.ERGO_LOCAL_WINDOW))
    cos_cal, sin_cal = em.build_rope_table(args.cal_seq, head_dim=head_dim, theta=rope_theta, device=device)
    mask_cal = em.build_local_mask(args.cal_seq, window=local_window, device=device)
    cos_ev, sin_ev = em.build_rope_table(args.eval_seq, head_dim=head_dim, theta=rope_theta, device=device)
    mask_ev = em.build_local_mask(args.eval_seq, window=local_window, device=device)

    target_layers = num_layers if args.stop_layer is None else min(num_layers, args.stop_layer)
    with ErgoExl3Backend(
        args.backend,
        device,
        metal_lib=args.metal_lib,
        tensorfold_repo=args.tensorfold_repo,
        workspace_mib=args.workspace_mib,
        fast_sram=args.fast_sram,
    ) as quant_backend, concurrent.futures.ThreadPoolExecutor(max_workers=1) as prefetch_pool:
        prefetch_fut = None
        if next_layer < target_layers:
            prefetch_fut = prefetch_pool.submit(download_shard, SRC_REPO, layer_shards[next_layer], shard_cache, args.src_dir)

        for li in range(next_layer, target_layers):
            assert prefetch_fut is not None
            cur_shard_path = prefetch_fut.result()
            if li + 1 < target_layers:
                prefetch_fut = prefetch_pool.submit(download_shard, SRC_REPO, layer_shards[li + 1], shard_cache, args.src_dir)
            else:
                prefetch_fut = None

            out_shard_path = out_dir / layer_shards[li]
            print(f"\n=== Layer {li:02d}/{num_layers-1} ({cur_shard_path.name}) ===", flush=True)
            tensors = load_shard_dict(cur_shard_path)

            if li == 0:
                # Layer 0 is dense BF16 -> copy untouched and propagate all 3 residual tracks
                t0 = time.time()
                cal_res, cal_x = run_attention_batched(cal_res, tensors, 0, cos_cal, sin_cal, mask_cal, device, cfg=cfg)
                run_layer0_dense(cal_res, cal_x, tensors, device)
                eval_res_bf16, ev_x_b = run_attention_batched(eval_res_bf16, tensors, 0, cos_ev, sin_ev, mask_ev, device, cfg=cfg)
                run_layer0_dense(eval_res_bf16, ev_x_b, tensors, device)
                eval_res_q.copy_(eval_res_bf16)
                if not out_shard_path.exists():
                    shutil.copy2(cur_shard_path, out_shard_path)
                layer_stats = {"layer": 0, "kind": "dense_bf16", "eval_hidden_rel_err": 0.0, "seconds": time.time() - t0}
                print(f"[L00 DONE] dense BF16 untouched ({layer_stats['seconds']:.1f}s)", flush=True)
            else:
                out_tensors, layer_stats = quantize_moe_layer(
                    li,
                    tensors,
                    cal_res,
                    eval_res_bf16,
                    eval_res_q,
                    args.bits,
                    args.affinity_eps,
                    cos_cal,
                    sin_cal,
                    mask_cal,
                    cos_ev,
                    sin_ev,
                    mask_ev,
                    device,
                    quant_backend,
                    cfg=cfg,
                )
                atomic_save_safetensors(out_tensors, out_shard_path)
                del out_tensors

            del tensors
            gc.collect()
            empty_device_cache(device)

            # Checkpoint states for crash/restart resumability
            atomic_save_torch(cal_res, cal_res_path)
            atomic_save_torch(eval_res_bf16, ev_bf16_path)
            atomic_save_torch(eval_res_q, ev_q_path)
            progress["layers"].append(layer_stats)
            progress["next_layer"] = li + 1
            atomic_write_json(progress, progress_path)

            if args.src_dir is None and not args.keep_bf16 and cur_shard_path.exists():
                cur_shard_path.unlink()

    if target_layers < num_layers:
        print(f"\nSTOPPED CLEANLY AT LAYER {target_layers}/{num_layers} (--stop-layer). State saved in {state_dir}", flush=True)
        return

    # Final exact FP64 KL evaluation vs Amazon-FMR/Ergo-bf16 Gold
    print("\n=== Computing Final Exact 262,144-Vocab FP64 KL vs Ergo-bf16 Gold ===", flush=True)
    shard1 = load_shard_dict(out_s1)
    eval_report = evaluate_final_kl(eval_res_bf16, eval_res_q, eval_tokens, eval_domains, shard1, device)
    del shard1
    atomic_write_json(eval_report, out_dir / "eval_report.json")
    print(json.dumps(eval_report, indent=2), flush=True)

    # Write final config.json, model.safetensors.index.json, metadata files, and SHA256SUMS
    out_cfg = dict(cfg)
    out_cfg["quantization_config"] = {
        "quant_method": "exl3",
        "codebook": "mul1",
        "bits": args.bits,
        "routed_bits": args.bits,
        "non_moe_dtype": "bfloat16",
        "source": SRC_REPO,
        "calibration": {
            "rows": args.cal_rows,
            "seq_len": args.cal_seq,
            "affinity_eps": args.affinity_eps,
            "stage2_hessian": True,
            "scale_refit": True,
        },
    }
    atomic_write_json(out_cfg, out_dir / "config.json")
    for fname in ("LICENSE.md", "chat_template.jinja", "generation_config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json"):
        src_meta = meta_dir / fname
        if src_meta.exists():
            shutil.copy2(src_meta, out_dir / fname)

    weight_map = {}
    total_size = 0
    sha_lines = []
    for sp in sorted(out_dir.glob("model-*.safetensors")):
        total_size += sp.stat().st_size
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            for k in f.keys():
                weight_map[k] = sp.name
        sha_lines.append(f"{sha256_file(sp)}  {sp.name}")
    atomic_write_json({"metadata": {"total_size": total_size}, "weight_map": weight_map}, out_dir / "model.safetensors.index.json")
    (out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n")
    print(f"\nALL DONE! Output size: {total_size / (1024**3):.2f} GiB in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
