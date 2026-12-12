"""Build the model directories a lineage method is run on.

Every model a method sees is a full checkpoint (config.json, tokenizer.json,
model.safetensors) written here from a downloaded source model after a chain
of weight transforms:

  disguise      output-preserving re-parameterisation: hidden-dimension
                permutation, sign flips (RMSNorm models only) and rescaling of
                the residual stream; attention-head and FFN-unit permutations;
                rotations of query/key head dimensions that commute with RoPE;
                reciprocal rescaling of Q/K, V/O and up/down. The output of
                the network is unchanged (up to floating point).
  rotate        output-preserving rotation of the whole residual stream by a
                random orthogonal matrix after folding the normalisation
                weights (and LayerNorm biases) into the adjacent linear layers
                (computational invariance, as used by SliceGPT / QuaRot).
                For LayerNorm models the rotation keeps the all-ones direction
                so mean-centering commutes with it. The folded norms then get
                random weights (and biases), compensated in their readers.
  width         structured width pruning: keep a random subset of the hidden
                dimensions (lossy).
  depth         structured depth pruning: keep a subset of the blocks (lossy).
  vocab         vocabulary trimming: keep only the first K token ids (embedding
                and output rows, tokenizer vocabulary and merges); the model is
                unchanged on the kept tokens.

Supported source layouts: LLaMA / Qwen2 / Qwen3 (RMSNorm, RoPE) and GPT-NeoX
(LayerNorm, partial rotary, fused QKV, parallel residual).
"""

from __future__ import annotations

import json
import math
import os
import shutil
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

import torch

DT = torch.float32          # compute dtype for the transforms


def set_compute_dtype(dtype) -> None:
    global DT
    DT = dtype


# --------------------------------------------------------------------------
# architecture description
# --------------------------------------------------------------------------


@dataclass
class Spec:
    arch: str                 # 'llama' (llama/qwen2/qwen3) or 'neox'
    model_type: str
    d: int                    # residual width
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    inter: int
    vocab: int
    tied: bool
    eps: float
    rope_theta: float
    rotary_ndims: int         # = head_dim for llama-style
    qk_norm: bool = False
    attn_bias: bool = False
    parallel_residual: bool = True
    hidden_act: str = "silu"
    max_pos: int = 2048
    extra: Dict = field(default_factory=dict)


def spec_from_config(cfg: Dict) -> Spec:
    mt = cfg.get("model_type", "")
    if mt == "gpt_neox":
        d = cfg["hidden_size"]
        h = cfg["num_attention_heads"]
        hd = d // h
        return Spec(
            arch="neox", model_type=mt, d=d, layers=cfg["num_hidden_layers"], heads=h,
            kv_heads=h, head_dim=hd, inter=cfg["intermediate_size"], vocab=cfg["vocab_size"],
            tied=bool(cfg.get("tie_word_embeddings", False)), eps=cfg.get("layer_norm_eps", 1e-5),
            rope_theta=cfg.get("rotary_emb_base", 10000), rotary_ndims=int(hd * cfg.get("rotary_pct", 1.0)),
            parallel_residual=cfg.get("use_parallel_residual", True), hidden_act=cfg.get("hidden_act", "gelu"),
            max_pos=cfg.get("max_position_embeddings", 2048),
        )
    if mt in ("llama", "qwen2", "qwen3", "mistral"):
        d = cfg["hidden_size"]
        h = cfg["num_attention_heads"]
        hd = cfg.get("head_dim") or d // h
        return Spec(
            arch="llama", model_type=mt, d=d, layers=cfg["num_hidden_layers"], heads=h,
            kv_heads=cfg.get("num_key_value_heads", h), head_dim=hd, inter=cfg["intermediate_size"],
            vocab=cfg["vocab_size"], tied=bool(cfg.get("tie_word_embeddings", False)),
            eps=cfg.get("rms_norm_eps", 1e-6), rope_theta=cfg.get("rope_theta", 10000.0), rotary_ndims=hd,
            qk_norm=(mt == "qwen3"), attn_bias=(mt == "qwen2") or bool(cfg.get("attention_bias", False)),
            hidden_act=cfg.get("hidden_act", "silu"), max_pos=cfg.get("max_position_embeddings", 2048),
        )
    raise ValueError(f"unsupported model_type {mt!r}")


def config_from_spec(sp: Spec) -> Dict:
    """Minimal, sanitised config.json (no names, paths or provenance)."""
    if sp.arch == "neox":
        return {
            "architectures": ["GPTNeoXForCausalLM"], "model_type": "gpt_neox",
            "hidden_size": sp.d, "intermediate_size": sp.inter, "num_hidden_layers": sp.layers,
            "num_attention_heads": sp.heads, "rotary_pct": sp.rotary_ndims / sp.head_dim,
            "rotary_emb_base": sp.rope_theta, "layer_norm_eps": sp.eps,
            "use_parallel_residual": sp.parallel_residual, "vocab_size": sp.vocab,
            "tie_word_embeddings": sp.tied, "hidden_act": sp.hidden_act,
            "max_position_embeddings": sp.max_pos, "torch_dtype": "bfloat16",
        }
    arch_name = {"llama": "LlamaForCausalLM", "qwen2": "Qwen2ForCausalLM",
                 "qwen3": "Qwen3ForCausalLM", "mistral": "MistralForCausalLM"}[sp.model_type]
    return {
        "architectures": [arch_name], "model_type": sp.model_type,
        "hidden_size": sp.d, "intermediate_size": sp.inter, "num_hidden_layers": sp.layers,
        "num_attention_heads": sp.heads, "num_key_value_heads": sp.kv_heads, "head_dim": sp.head_dim,
        "rms_norm_eps": sp.eps, "rope_theta": sp.rope_theta, "vocab_size": sp.vocab,
        "tie_word_embeddings": sp.tied, "hidden_act": sp.hidden_act, "attention_bias": sp.attn_bias,
        "max_position_embeddings": sp.max_pos, "torch_dtype": "bfloat16",
    }


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

_DROP_SUFFIXES = ("rotary_emb.inv_freq", "attention.bias", "attention.masked_bias")


def load_source(src_dir: str, weight_files: List[str]):
    cfg = json.load(open(os.path.join(src_dir, "config.json")))
    sp = spec_from_config(cfg)
    state: Dict[str, torch.Tensor] = {}
    for fn in weight_files:
        path = os.path.join(src_dir, fn)
        if fn.endswith(".safetensors"):
            from safetensors.torch import load_file
            part = load_file(path, device="cpu")
        else:
            part = torch.load(path, map_location="cpu", weights_only=True)
        state.update(part)
    state = {k: v for k, v in state.items() if not k.endswith(_DROP_SUFFIXES)}
    if sp.arch == "llama" and sp.tied:
        state.pop("lm_head.weight", None)
    return sp, state


# --------------------------------------------------------------------------
# name helpers
# --------------------------------------------------------------------------


def _L(i: int) -> str:
    return f"model.layers.{i}."


def _N(i: int) -> str:
    return f"gpt_neox.layers.{i}."


def _orth(n: int, gen: torch.Generator, device) -> torch.Tensor:
    """Haar-random orthogonal matrix (float64)."""
    a = torch.randn(n, n, generator=gen, dtype=DT).to(device)
    q, r = torch.linalg.qr(a)
    q = q * torch.sign(torch.diagonal(r)).unsqueeze(0)
    return q


def _rot2(hd: int, nrot: int, gen: torch.Generator, device) -> torch.Tensor:
    """Block rotation acting on the RoPE pairs (i, i + nrot/2), i < nrot/2;
    identity on the remaining head dimensions."""
    half = nrot // 2
    ang = (torch.rand(half, generator=gen, dtype=DT) * 2 * math.pi).to(device)
    m = torch.eye(hd, dtype=DT, device=device)
    idx = torch.arange(half, device=device)
    c, s = torch.cos(ang), torch.sin(ang)
    m[idx, idx] = c
    m[idx, idx + half] = -s
    m[idx + half, idx] = s
    m[idx + half, idx + half] = c
    return m


def _logu(gen: torch.Generator, lo: float, hi: float, n: Optional[int] = None):
    if n is None:
        return float(math.exp(lo + (hi - lo) * torch.rand(1, generator=gen, dtype=DT).item()))
    return torch.exp(lo + (hi - lo) * torch.rand(n, generator=gen, dtype=DT))


# --------------------------------------------------------------------------
# disguise (output preserving)
# --------------------------------------------------------------------------


def disguise(sp: Spec, st: Dict[str, torch.Tensor], gen: torch.Generator, device) -> Dict[str, torch.Tensor]:
    if sp.arch == "neox":
        return _disguise_neox(sp, st, gen, device)
    return _disguise_llama(sp, st, gen, device)


def _disguise_llama(sp, st, gen, device):
    d, hd = sp.d, sp.head_dim
    perm = torch.randperm(d, generator=gen).to(device)
    sign = (torch.randint(0, 2, (d,), generator=gen).to(device).to(DT) * 2 - 1)
    c = _logu(gen, math.log(0.4), math.log(2.5))
    out = {}
    g = lambda k: st[k].to(device, DT)

    emb = g("model.embed_tokens.weight")
    out["model.embed_tokens.weight"] = c * emb[:, perm] * sign
    groups = sp.heads // sp.kv_heads
    for i in range(sp.layers):
        p = _L(i)
        out[p + "input_layernorm.weight"] = g(p + "input_layernorm.weight")[perm]
        out[p + "post_attention_layernorm.weight"] = g(p + "post_attention_layernorm.weight")[perm]
        kv_perm = torch.randperm(sp.kv_heads, generator=gen).tolist()
        q_heads = []
        for j in kv_perm:
            within = torch.randperm(groups, generator=gen).tolist()
            q_heads += [j * groups + t for t in within]
        q_rows = torch.tensor([h * hd + r for h in q_heads for r in range(hd)], device=device)
        kv_rows = torch.tensor([h * hd + r for h in kv_perm for r in range(hd)], device=device)
        # RoPE-commuting rotation per kv group (not admissible with per-head q/k norms)
        if sp.qk_norm:
            # per-head RMSNorm on q/k removes a common rescale once its eps is
            # rescaled like the other norms (eps * c^2): scale both q and k by c
            rots = [torch.eye(hd, dtype=DT, device=device)] * sp.kv_heads
            a_q, a_k = c, c
        else:
            rots = [_rot2(hd, sp.rotary_ndims, gen, device) for _ in range(sp.kv_heads)]
            a_q = _logu(gen, math.log(0.5), math.log(2.0))
            a_k = 1.0 / a_q
        b = _logu(gen, math.log(0.5), math.log(2.0))
        rq = torch.block_diag(*[rots[slot] for slot in range(sp.kv_heads) for _ in range(groups)])
        rk = torch.block_diag(*rots)

        def tr_rows(w, rows, r, scale):
            return scale * (r @ w[rows])

        for nm, rows, r, sc in (("q_proj", q_rows, rq, a_q), ("k_proj", kv_rows, rk, a_k),
                                 ("v_proj", kv_rows, None, b)):
            w = g(p + f"self_attn.{nm}.weight")[:, perm] * sign
            if r is None:
                out[p + f"self_attn.{nm}.weight"] = sc * w[rows]
            else:
                out[p + f"self_attn.{nm}.weight"] = tr_rows(w, rows, r, sc)
            bk = p + f"self_attn.{nm}.bias"
            if bk in st:
                bv = g(bk)
                out[bk] = sc * (bv[rows] if r is None else (r @ bv[rows]))
        o = g(p + "self_attn.o_proj.weight")
        out[p + "self_attn.o_proj.weight"] = (c * sign[:, None]) * o[perm][:, q_rows] / b
        if sp.qk_norm:
            out[p + "self_attn.q_norm.weight"] = g(p + "self_attn.q_norm.weight")
            out[p + "self_attn.k_norm.weight"] = g(p + "self_attn.k_norm.weight")
        sig = torch.randperm(sp.inter, generator=gen).to(device)
        u = _logu(gen, math.log(0.5), math.log(2.0), sp.inter).to(device)
        out[p + "mlp.gate_proj.weight"] = (g(p + "mlp.gate_proj.weight")[:, perm] * sign)[sig]
        out[p + "mlp.up_proj.weight"] = u[:, None] * (g(p + "mlp.up_proj.weight")[:, perm] * sign)[sig]
        out[p + "mlp.down_proj.weight"] = (c * sign[:, None]) * g(p + "mlp.down_proj.weight")[perm][:, sig] / u[None, :]
    wf = g("model.norm.weight")[perm]
    if sp.tied:
        out["model.norm.weight"] = wf / c
    else:
        out["model.norm.weight"] = wf
        out["lm_head.weight"] = g("lm_head.weight")[:, perm] * sign
    sp2 = replace(sp, eps=sp.eps * c * c)
    return sp2, out


def _disguise_neox(sp, st, gen, device):
    d, hd, H, nrot = sp.d, sp.head_dim, sp.heads, sp.rotary_ndims
    perm = torch.randperm(d, generator=gen).to(device)
    c = _logu(gen, math.log(0.4), math.log(2.5))
    out = {}
    g = lambda k: st[k].to(device, DT)
    out["gpt_neox.embed_in.weight"] = c * g("gpt_neox.embed_in.weight")[:, perm]
    for i in range(sp.layers):
        p = _N(i)
        for ln in ("input_layernorm", "post_attention_layernorm"):
            out[p + ln + ".weight"] = g(p + ln + ".weight")[perm]
            out[p + ln + ".bias"] = g(p + ln + ".bias")[perm]
        hp = torch.randperm(H, generator=gen).tolist()
        w = g(p + "attention.query_key_value.weight")[:, perm].reshape(H, 3, hd, d)
        bqkv = g(p + "attention.query_key_value.bias").reshape(H, 3, hd)
        nw, nb, bscale = [], [], []
        for h in hp:
            r = _rot2(hd, nrot, gen, device)
            if hd > nrot:
                r[nrot:, nrot:] = _orth(hd - nrot, gen, device)
            a = _logu(gen, math.log(0.5), math.log(2.0))
            bv = _logu(gen, math.log(0.5), math.log(2.0))
            nw.append(torch.stack([a * (r @ w[h, 0]), (r @ w[h, 1]) / a, bv * w[h, 2]]))
            nb.append(torch.stack([a * (r @ bqkv[h, 0]), (r @ bqkv[h, 1]) / a, bv * bqkv[h, 2]]))
            bscale.append(bv)
        out[p + "attention.query_key_value.weight"] = torch.stack(nw).reshape(3 * d, d)
        out[p + "attention.query_key_value.bias"] = torch.stack(nb).reshape(3 * d)
        cols = torch.tensor([h * hd + r for h in hp for r in range(hd)], device=device)
        colscale = torch.tensor([1.0 / bscale[k] for k in range(H) for _ in range(hd)],
                                dtype=DT, device=device)
        dw = g(p + "attention.dense.weight")
        out[p + "attention.dense.weight"] = c * dw[perm][:, cols] * colscale[None, :]
        out[p + "attention.dense.bias"] = c * g(p + "attention.dense.bias")[perm]
        sig = torch.randperm(sp.inter, generator=gen).to(device)
        out[p + "mlp.dense_h_to_4h.weight"] = g(p + "mlp.dense_h_to_4h.weight")[:, perm][sig]
        out[p + "mlp.dense_h_to_4h.bias"] = g(p + "mlp.dense_h_to_4h.bias")[sig]
        out[p + "mlp.dense_4h_to_h.weight"] = c * g(p + "mlp.dense_4h_to_h.weight")[perm][:, sig]
        out[p + "mlp.dense_4h_to_h.bias"] = c * g(p + "mlp.dense_4h_to_h.bias")[perm]
    out["gpt_neox.final_layer_norm.weight"] = g("gpt_neox.final_layer_norm.weight")[perm]
    out["gpt_neox.final_layer_norm.bias"] = g("gpt_neox.final_layer_norm.bias")[perm]
    out["embed_out.weight"] = g("embed_out.weight")[:, perm]
    return replace(sp, eps=sp.eps * c * c), out


# --------------------------------------------------------------------------
# residual-stream rotation with normalisation folding (output preserving)
# --------------------------------------------------------------------------


def rotate(sp: Spec, st, gen, device):
    if sp.arch == "neox":
        return _rotate_neox(sp, st, gen, device)
    return _rotate_llama(sp, st, gen, device)


def _rotate_llama(sp, st, gen, device):
    d = sp.d
    R = _orth(d, gen, device)
    g = lambda k: st[k].to(device, DT)
    out = {}
    emb = g("model.embed_tokens.weight")
    out["model.embed_tokens.weight"] = emb @ R
    for i in range(sp.layers):
        p = _L(i)
        w_in = g(p + "input_layernorm.weight")
        w_post = g(p + "post_attention_layernorm.weight")
        for nm in ("q_proj", "k_proj", "v_proj"):
            out[p + f"self_attn.{nm}.weight"] = (g(p + f"self_attn.{nm}.weight") * w_in[None, :]) @ R
            bk = p + f"self_attn.{nm}.bias"
            if bk in st:
                out[bk] = g(bk)
        out[p + "self_attn.o_proj.weight"] = R.T @ g(p + "self_attn.o_proj.weight")
        if sp.qk_norm:
            out[p + "self_attn.q_norm.weight"] = g(p + "self_attn.q_norm.weight")
            out[p + "self_attn.k_norm.weight"] = g(p + "self_attn.k_norm.weight")
        out[p + "input_layernorm.weight"] = torch.ones(d, dtype=DT, device=device)
        for nm in ("gate_proj", "up_proj"):
            out[p + f"mlp.{nm}.weight"] = (g(p + f"mlp.{nm}.weight") * w_post[None, :]) @ R
        out[p + "mlp.down_proj.weight"] = R.T @ g(p + "mlp.down_proj.weight")
        out[p + "post_attention_layernorm.weight"] = torch.ones(d, dtype=DT, device=device)
    wf = g("model.norm.weight")
    head = emb if sp.tied else g("lm_head.weight")
    out["lm_head.weight"] = (head * wf[None, :]) @ R
    out["model.norm.weight"] = torch.ones(d, dtype=DT, device=device)
    _renorm_llama(sp, out, gen, device)
    return replace(sp, tied=False), out


def _renorm_llama(sp, out, gen, device):
    """Give every (folded, all-ones) RMSNorm a random positive weight v and
    divide the columns of its readers by v (output preserving)."""
    lo, hi = math.log(0.25), math.log(4.0)
    for i in range(sp.layers):
        p = _L(i)
        for ln, readers in (("input_layernorm", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
                            ("post_attention_layernorm", ("mlp.gate_proj", "mlp.up_proj"))):
            v = _logu(gen, lo, hi, sp.d).to(device)
            out[p + ln + ".weight"] = v
            for r in readers:
                out[p + r + ".weight"] = out[p + r + ".weight"] / v[None, :]
    v = _logu(gen, lo, hi, sp.d).to(device)
    out["model.norm.weight"] = v
    out["lm_head.weight"] = out["lm_head.weight"] / v[None, :]


def _orth_fix_ones(d, gen, device):
    """Random orthogonal R with R @ 1 = 1 (and 1^T R = 1^T)."""
    u = torch.full((d, 1), 1.0 / math.sqrt(d), dtype=DT, device=device)
    a = torch.randn(d, d - 1, generator=gen, dtype=DT).to(device)
    a = a - u @ (u.T @ a)
    B, _ = torch.linalg.qr(a)                      # d x (d-1), orthonormal, orthogonal to u
    Q = _orth(d - 1, gen, device)
    return u @ u.T + B @ Q @ B.T


def _rotate_neox(sp, st, gen, device):
    d = sp.d
    R = _orth_fix_ones(d, gen, device)
    g = lambda k: st[k].to(device, DT)
    out = {}
    out["gpt_neox.embed_in.weight"] = g("gpt_neox.embed_in.weight") @ R
    ones = torch.ones(d, dtype=DT, device=device)
    zeros = torch.zeros(d, dtype=DT, device=device)
    for i in range(sp.layers):
        p = _N(i)
        for ln, lin in (("input_layernorm", "attention.query_key_value"),
                        ("post_attention_layernorm", "mlp.dense_h_to_4h")):
            w, b = g(p + ln + ".weight"), g(p + ln + ".bias")
            W, c = g(p + lin + ".weight"), g(p + lin + ".bias")
            out[p + lin + ".bias"] = c + W @ b
            out[p + lin + ".weight"] = (W * w[None, :]) @ R
            out[p + ln + ".weight"] = ones.clone()
            out[p + ln + ".bias"] = zeros.clone()
        for lin in ("attention.dense", "mlp.dense_4h_to_h"):
            out[p + lin + ".weight"] = R.T @ g(p + lin + ".weight")
            out[p + lin + ".bias"] = g(p + lin + ".bias") @ R
    wf, bf = g("gpt_neox.final_layer_norm.weight"), g("gpt_neox.final_layer_norm.bias")
    if torch.any(wf.abs() < 1e-8):
        raise ValueError("final LayerNorm weight has zeros; cannot fold")
    out["embed_out.weight"] = (g("embed_out.weight") * wf[None, :]) @ R
    out["gpt_neox.final_layer_norm.weight"] = ones.clone()
    out["gpt_neox.final_layer_norm.bias"] = (bf / wf) @ R
    _renorm_neox(sp, out, gen, device)
    return sp, out


def _renorm_neox(sp, out, gen, device):
    """Give every folded LayerNorm a random positive weight v and a random bias
    beta; compensate in the readers' weights and biases (output preserving)."""
    lo, hi = math.log(0.25), math.log(4.0)
    d = sp.d
    for i in range(sp.layers):
        p = _N(i)
        for ln, lin in (("input_layernorm", "attention.query_key_value"),
                        ("post_attention_layernorm", "mlp.dense_h_to_4h")):
            v = _logu(gen, lo, hi, d).to(device)
            beta = 0.1 * v * torch.randn(d, generator=gen, dtype=DT).to(device)
            W = out[p + lin + ".weight"]
            out[p + lin + ".bias"] = out[p + lin + ".bias"] - W @ (beta / v)
            out[p + lin + ".weight"] = W / v[None, :]
            out[p + ln + ".weight"] = v
            out[p + ln + ".bias"] = beta
    v = _logu(gen, lo, hi, d).to(device)
    out["gpt_neox.final_layer_norm.bias"] = v * out["gpt_neox.final_layer_norm.bias"]
    out["gpt_neox.final_layer_norm.weight"] = v
    out["embed_out.weight"] = out["embed_out.weight"] / v[None, :]


# --------------------------------------------------------------------------
# structured pruning (lossy)
# --------------------------------------------------------------------------


def width_prune(sp: Spec, st, gen, device, keep: float):
    d = sp.d
    k = int(round(d * keep))
    if sp.arch == "llama":
        k -= k % 2
    kept = torch.sort(torch.randperm(d, generator=gen)[:k]).values.to(device)
    g = lambda key: st[key].to(device, DT)
    out = {}
    if sp.arch == "llama":
        cols = {"model.embed_tokens.weight", "lm_head.weight"}
        for key in st:
            t = g(key)
            if key in cols or any(s in key for s in ("q_proj.weight", "k_proj.weight", "v_proj.weight",
                                                       "gate_proj.weight", "up_proj.weight")):
                out[key] = t[:, kept]
            elif key.endswith(("o_proj.weight", "down_proj.weight")):
                out[key] = t[kept]
            elif key.endswith(("input_layernorm.weight", "post_attention_layernorm.weight")) or key == "model.norm.weight":
                out[key] = t[kept]
            else:
                out[key] = t
    else:
        for key in st:
            t = g(key)
            if key in ("gpt_neox.embed_in.weight", "embed_out.weight") or key.endswith(
                    ("query_key_value.weight", "dense_h_to_4h.weight")):
                out[key] = t[:, kept]
            elif key.endswith(("attention.dense.weight", "dense_4h_to_h.weight", "attention.dense.bias",
                               "dense_4h_to_h.bias")):
                out[key] = t[kept]
            elif "layernorm" in key or "final_layer_norm" in key:
                out[key] = t[kept]
            else:
                out[key] = t
    return replace(sp, d=k), out


def depth_prune(sp: Spec, st, gen, device, keep: float):
    L = sp.layers
    n = max(2, int(round(L * keep)))
    middle = torch.randperm(L - 2, generator=gen)[: n - 2] + 1
    kept = sorted([0, L - 1] + middle.tolist())
    pre = "model.layers." if sp.arch == "llama" else "gpt_neox.layers."
    out = {}
    for key, t in st.items():
        if key.startswith(pre):
            rest = key[len(pre):]
            idx, tail = rest.split(".", 1)
            idx = int(idx)
            if idx in kept:
                out[f"{pre}{kept.index(idx)}.{tail}"] = t
        else:
            out[key] = t
    return replace(sp, layers=n), out


_VOCAB_ROWS = ("model.embed_tokens.weight", "lm_head.weight", "gpt_neox.embed_in.weight", "embed_out.weight")


def vocab_trim(sp: Spec, st, gen, device, keep_n: int):
    k = min(int(keep_n), sp.vocab)
    out = {key: (t[:k] if key in _VOCAB_ROWS else t) for key, t in st.items()}
    return replace(sp, vocab=k, extra={**sp.extra, "vocab_keep": k}), out


def trimmed_tokenizer(tok: Dict, k: int) -> Dict:
    """tokenizer.json restricted to token ids < k (vocab, merges, added tokens)."""
    tok = json.loads(json.dumps(tok))
    model = tok.get("model") or {}
    vocab = model.get("vocab")
    if isinstance(vocab, dict):
        model["vocab"] = {t: i for t, i in vocab.items() if i < k}
        kept = set(model["vocab"])
        merges = model.get("merges")
        if isinstance(merges, list):
            keep_m = []
            for m in merges:
                parts = m.split(" ", 1) if isinstance(m, str) else list(m)
                if len(parts) == 2 and parts[0] in kept and parts[1] in kept and parts[0] + parts[1] in kept:
                    keep_m.append(m)
            model["merges"] = keep_m
    elif isinstance(vocab, list):
        model["vocab"] = vocab[:k]
    tok["added_tokens"] = [t for t in (tok.get("added_tokens") or []) if int(t.get("id", 0)) < k]
    return tok


# --------------------------------------------------------------------------
# pipeline + writer
# --------------------------------------------------------------------------


def apply_chain(sp: Spec, st, chain: List, gen: torch.Generator, device):
    """chain: list of ('rotate',) / ('width', keep) / ('depth', keep) / ('vocab', n);
    'disguise' is always applied last."""
    for step in chain:
        name = step[0]
        if name == "rotate":
            sp, st = rotate(sp, st, gen, device)
        elif name == "width":
            sp, st = width_prune(sp, st, gen, device, step[1])
        elif name == "depth":
            sp, st = depth_prune(sp, st, gen, device, step[1])
        elif name == "vocab":
            sp, st = vocab_trim(sp, st, gen, device, step[1])
        else:
            raise ValueError(name)
        st = {k: v.cpu() for k, v in st.items()}
    sp, st = disguise(sp, st, gen, device)
    return sp, {k: v.cpu() for k, v in st.items()}


def write_model(out_dir: str, sp: Spec, st: Dict[str, torch.Tensor], tokenizer_src: str):
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    tensors = {k: v.to(torch.bfloat16).contiguous().cpu() for k, v in st.items()}
    save_file(tensors, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config_from_spec(sp), f, indent=1)
    keep = sp.extra.get("vocab_keep")
    if keep:
        with open(tokenizer_src, encoding="utf-8") as f:
            tok = trimmed_tokenizer(json.load(f), int(keep))
        with open(os.path.join(out_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
            json.dump(tok, f, ensure_ascii=False)
    else:
        shutil.copyfile(tokenizer_src, os.path.join(out_dir, "tokenizer.json"))
