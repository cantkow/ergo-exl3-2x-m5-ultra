#!/usr/bin/env python3
"""Generate tiny 4-layer Ergo EXL3 (mul1 5.0bpw) & MXFP4 checkpoints + exact PyTorch reference tokens."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "/mnt/nvme8tb/ergo-quant/exl3_pkg")
sys.path.insert(0, "/mnt/nvme8tb/ergo-quant")

import torch
from safetensors.torch import save_file
import ergo_math as em
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

CFG_BASE = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "vocab_size": 1024,
    "hidden_size": 512,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "num_dense_blocks": 1,
    "first_dense_intermediate_size": 512,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 256,
    "shared_intermediate_size": 512,
    "local_attention_window": 512,
    "global_attention_every_n_layers": 4,
    "global_attention_scale": None,
    "max_position_embeddings": 4096,
    "moe_routing_method": "sigmoid_topk",
    "moe_expert_output_rms_norm": True,
    "moe_routed_scaling_factor": 2.8284271247461903,
    "rms_norm_eps": 1e-12,
    "rope_theta": 1000000.0,
    "bos_token_id": 2,
    "eos_token_id": 1,
    "pad_token_id": 0,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
}

E2M1_VALS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def pack_mxfp4(w_nk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [N, K] fp32 matrix into MXFP4 blocks [N, K/2] u8, scales [N, K/32] u8, and exact decoded [K, N] fp32."""
    N, K = w_nk.shape
    G = K // 32
    x = w_nk.view(N, G, 32)
    amax = x.abs().amax(dim=-1)
    exp = torch.clamp(torch.ceil(torch.log2(torch.clamp(amax / 6.0, min=1e-30))), min=-126, max=126).to(torch.int32)
    scales_u8 = (exp + 127).to(torch.uint8)
    scale_f32 = torch.pow(2.0, exp.float())
    normed = x / scale_f32.unsqueeze(-1)
    sign = (normed < 0).to(torch.uint8) << 3
    a = normed.abs().unsqueeze(-1)
    idx = (a - E2M1_VALS).abs().argmin(dim=-1).to(torch.uint8)
    codes = sign | idx  # [N, G, 32]
    lo = codes[..., 0::2]
    hi = codes[..., 1::2]
    blocks_u8 = (lo | (hi << 4)).reshape(N, K // 2).contiguous()
    dec = torch.where((codes & 8) != 0, -E2M1_VALS[(codes & 7).long()], E2M1_VALS[(codes & 7).long()]) * scale_f32.unsqueeze(-1)
    dec_kn = dec.reshape(N, K).T.contiguous()
    return blocks_u8, scales_u8.contiguous(), dec_kn


def write_minimal_tokenizer(dst: Path) -> None:
    vocab = {"<pad>": 0, "<ctrl100>": 1, "<bos>": 2, "<unk>": 3, "<ctrl0>": 4, "<ctrl1>": 5, "<ctrl2>": 6}
    for i in range(7, 1024):
        vocab[f"tok{i}"] = i
    tok = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": i, "content": k, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
            for k, i in [("<pad>", 0), ("<ctrl100>", 1), ("<bos>", 2), ("<unk>", 3), ("<ctrl0>", 4), ("<ctrl1>", 5), ("<ctrl2>", 6)]
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
    }
    (dst / "tokenizer.json").write_text(json.dumps(tok))
    (dst / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<bos>", "eos_token": "<ctrl100>", "unk_token": "<unk>", "pad_token": "<pad>"}))
    (dst / "chat_template.jinja").write_text("{%- for m in messages -%}{{ m.content }}{%- endfor -%}")


@torch.inference_mode()
def run_ref_greedy(tensors: dict[str, torch.Tensor], expert_up: dict, expert_dn: dict, prompt: list[int], steps: int) -> list[int]:
    seq = list(prompt)
    H, D, NH, NKV = 512, 128, 4, 2
    for _ in range(steps):
        T = len(seq)
        tok = torch.tensor([seq], dtype=torch.long)
        res = tensors["tok_embeddings.weight"][tok].float()
        cos, sin = em.build_rope_table(T, head_dim=D, device="cpu")
        mask = em.build_local_mask(T, window=512, device="cpu")
        for li in range(4):
            p = f"layers.{li}."
            x = em.rms_norm_f32(res, tensors[p + "attention_norm.weight"]).to(torch.bfloat16)
            attn = em.attention_forward(
                x, tensors[p + "attention.wqkv.weight"], tensors[p + "attention.wo.weight"],
                tensors[p + "attention.q_norm.weight"], tensors[p + "attention.k_norm.weight"],
                em.is_local_layer(li), cos, sin, mask, num_heads=NH, num_kv_heads=NKV, head_dim=D,
            )
            res = em.spherical_residual(res, attn, tensors[p + "post_attention_norm.weight"], tensors[p + "post_attention_residual.scale"])
            x = em.rms_norm_f32(res, tensors[p + "ffn_norm.weight"]).to(torch.bfloat16)
            if li == 0:
                branch = em.dense_ffn_forward(x, tensors[p + "feed_forward.up.weight"], tensors[p + "feed_forward.down.weight"])
            else:
                xf = x.view(T, H)
                ids, ws = em.router_forward(xf, tensors[p + "feed_forward.gate_kernel"], tensors[p + "feed_forward.router_bias"], top_k=2)
                delta = torch.zeros((T, H), dtype=torch.float32)
                enorms = tensors[p + "feed_forward.expert_output_norm.scale"]
                for t in range(T):
                    for k in range(2):
                        e = int(ids[t, k].item())
                        yn, _ = em.routed_expert_forward(xf[t:t+1], expert_up[(li, e)], expert_dn[(li, e)], enorms[e])
                        delta[t] += ws[t, k].item() * yn[0].float()
                sh = em.shared_expert_forward(
                    x, tensors[p + "feed_forward.shared_up_proj"], tensors[p + "feed_forward.shared_down_proj"],
                    tensors[p + "feed_forward.shared_expert_output_norm.scale"],
                )
                branch = (delta.view(1, T, H).to(torch.bfloat16) + sh).to(torch.bfloat16)
            res = em.spherical_residual(res, branch, tensors[p + "post_ffn_norm.weight"], tensors[p + "post_ffn_residual.scale"])
        h = em.rms_norm_f32(res[0, -1:], tensors["norm.weight"]).to(torch.bfloat16)
        logits = torch.nn.functional.linear(h, tensors["output.weight"]).float()
        nxt = int(logits[0].argmax().item())
        seq.append(nxt)
    return seq[len(prompt):]


def main() -> None:
    torch.manual_seed(1234)
    H, D, NH, NKV, E, I, S, D0, V = 512, 128, 4, 2, 8, 256, 512, 512, 1024
    base: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": (torch.randn(V, H) * 0.05).float(),
        "norm.weight": (torch.ones(H) + torch.randn(H) * 0.05).float(),
        "output.weight": (torch.randn(V, H) * 0.05).to(torch.bfloat16),
    }
    raw_up, raw_dn = {}, {}
    for li in range(4):
        p = f"layers.{li}."
        base[p + "attention_norm.weight"] = (torch.ones(H) + torch.randn(H) * 0.05).float()
        base[p + "attention.q_norm.weight"] = (torch.ones(D) + torch.randn(D) * 0.05).float()
        base[p + "attention.k_norm.weight"] = (torch.ones(D) + torch.randn(D) * 0.05).float()
        base[p + "attention.wqkv.weight"] = (torch.randn((NH + 2 * NKV) * D, H) * 0.04).to(torch.bfloat16)
        base[p + "attention.wo.weight"] = (torch.randn(H, NH * D) * 0.04).to(torch.bfloat16)
        base[p + "post_attention_norm.weight"] = (torch.ones(H) + torch.randn(H) * 0.05).float()
        base[p + "post_attention_residual.scale"] = (torch.randn(H) * 0.5).float()
        base[p + "ffn_norm.weight"] = (torch.ones(H) + torch.randn(H) * 0.05).float()
        base[p + "post_ffn_norm.weight"] = (torch.ones(H) + torch.randn(H) * 0.05).float()
        base[p + "post_ffn_residual.scale"] = (torch.randn(H) * 0.5).float()
        if li == 0:
            base[p + "feed_forward.up.weight"] = (torch.randn(D0, H) * 0.04).to(torch.bfloat16)
            base[p + "feed_forward.down.weight"] = (torch.randn(H, D0) * 0.04).to(torch.bfloat16)
        else:
            base[p + "feed_forward.gate_kernel"] = (torch.randn(H, E) * 0.1).to(torch.bfloat16)
            base[p + "feed_forward.router_bias"] = (torch.randn(E) * 0.05).float()
            base[p + "feed_forward.shared_up_proj"] = (torch.randn(H, S) * 0.04).to(torch.bfloat16)
            base[p + "feed_forward.shared_down_proj"] = (torch.randn(S, H) * 0.04).to(torch.bfloat16)
            base[p + "feed_forward.shared_expert_output_norm.scale"] = (torch.ones(H) + torch.randn(H) * 0.05).float()
            base[p + "feed_forward.expert_output_norm.scale"] = (torch.ones(E, H) + torch.randn(E, H) * 0.05).float()
            for e in range(E):
                raw_up[(li, e)] = (torch.randn(H, I) * 0.04).float()
                raw_dn[(li, e)] = (torch.randn(I, H) * 0.04).float()

    prompt = [2, 10, 25, 42, 77, 128, 300, 511]

    # 1. Build MXFP4 checkpoint
    mx_dir = Path("/mnt/nvme8tb/ergo-quant/synth_mxfp4")
    mx_dir.mkdir(parents=True, exist_ok=True)
    mx_tensors = dict(base)
    mx_up_dec, mx_dn_dec = {}, {}
    for li in range(1, 4):
        p = f"layers.{li}.feed_forward."
        up_b, up_s, dn_b, dn_s = [], [], [], []
        for e in range(E):
            b, s, d = pack_mxfp4(raw_up[(li, e)].T.contiguous())  # [I, H]
            up_b.append(b); up_s.append(s); mx_up_dec[(li, e)] = d
            b, s, d = pack_mxfp4(raw_dn[(li, e)].T.contiguous())  # [H, I]
            dn_b.append(b); dn_s.append(s); mx_dn_dec[(li, e)] = d
        mx_tensors[p + "up_proj"] = torch.stack(up_b, dim=0)
        mx_tensors[p + "up_proj_scale"] = torch.stack(up_s, dim=0)
        mx_tensors[p + "down_proj"] = torch.stack(dn_b, dim=0)
        mx_tensors[p + "down_proj_scale"] = torch.stack(dn_s, dim=0)
    save_file(mx_tensors, str(mx_dir / "model.safetensors"))
    mx_cfg = dict(CFG_BASE); mx_cfg["quantization_config"] = {"quant_method": "mxfp4"}
    (mx_dir / "config.json").write_text(json.dumps(mx_cfg, indent=2))
    write_minimal_tokenizer(mx_dir)
    mx_ref = run_ref_greedy(base, mx_up_dec, mx_dn_dec, prompt, 8)
    (mx_dir / "ref.json").write_text(json.dumps({"prompt": prompt, "tokens": mx_ref}, indent=2))
    print("MXFP4_SYNTH_OK:", mx_ref)

    # 2. Build EXL3 mul1 5.0bpw checkpoint
    ex_dir = Path("/mnt/nvme8tb/ergo-quant/synth_exl3")
    ex_dir.mkdir(parents=True, exist_ok=True)
    ex_tensors = dict(base)
    ex_up_dec, ex_dn_dec = {}, {}
    dev = torch.device("cuda:0")
    for li in range(1, 4):
        p = f"layers.{li}.feed_forward."
        for e in range(E):
            for pname, w_kn, store in [("up_proj", raw_up[(li, e)], ex_up_dec), ("down_proj", raw_dn[(li, e)], ex_dn_dec)]:
                K = w_kn.shape[0]
                H_data = {"H": torch.eye(K, device=dev) * 512.0, "count": 512.0, "finalized": False, "packed": False, "device": dev}
                qa = {"seed": li * 100 + e * 2 + (0 if pname == "up_proj" else 1), "K": 5, "devices": [0], "mul1": True, "apply_out_scales": True, "sigma_reg": 0.025}
                wq, _, out = quantize_exl3(w_kn.to(dev), H_data, qa, return_weight_q=True)
                store[(li, e)] = wq.cpu()
                for tk, tv in out.items():
                    ex_tensors[f"{p}{pname}.{e}.{tk}"] = tv.cpu().contiguous()
    save_file(ex_tensors, str(ex_dir / "model.safetensors"))
    ex_cfg = dict(CFG_BASE); ex_cfg["quantization_config"] = {"quant_method": "exl3", "codebook": "mul1", "bits": 5.0}
    (ex_dir / "config.json").write_text(json.dumps(ex_cfg, indent=2))
    write_minimal_tokenizer(ex_dir)
    ex_ref = run_ref_greedy(base, ex_up_dec, ex_dn_dec, prompt, 8)
    (ex_dir / "ref.json").write_text(json.dumps({"prompt": prompt, "tokens": ex_ref}, indent=2))
    print("EXL3_SYNTH_OK:", ex_ref)


if __name__ == "__main__":
    main()
