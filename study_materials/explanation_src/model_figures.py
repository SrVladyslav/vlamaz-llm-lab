"""Numbers, figures and tables of the four model walkthroughs. Run through compute_numbers.py."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from draw import OUT, matrix, note, op, rnd, save

from src.config import ModelConfig
from src.model import LabForCausalLM
from src.model.attention import LabAttention
from src.model.cache import KVCache

VOCAB = ["the", "dog", "bites", "a", "man", "cat", "runs", "."]
IDS = torch.tensor([[0, 1, 2, 3, 4]])
T, C, H, D = 5, 8, 4, 2
CW, CH = 0.56, 0.4

RMS = {
    "norm_type": "rmsnorm",
    "norm_position": "pre",
    "position_embedding_type": "rope",
    "mlp_type": "gated",
}

# The toy versions keep the choices and the ratios of the real models, with C=8 and 4 heads.
TOY = {
    "t2017": {
        "position_embedding_type": "sinusoidal",
        "norm_type": "layernorm",
        "norm_position": "post",
        "mlp_type": "mlp",
        "hidden_act": "relu",
        "mlp_bias": True,
        "num_key_value_heads": 4,
        "intermediate_size": 32,
    },
    "gemma": RMS
    | {
        "hidden_act": "gelu_pytorch_tanh",
        "num_key_value_heads": 1,
        "intermediate_size": 64,
    },
    "llama": RMS
    | {
        "hidden_act": "silu",
        "num_key_value_heads": 2,
        "intermediate_size": 28,
        "rope_theta": 500000.0,
        "tie_word_embeddings": False,
    },
    "deepseek": RMS
    | {
        "hidden_act": "silu",
        "attn_type": "mla",
        "mlp_type": "moe",
        "kv_lora_rank": 4,
        "qk_rope_head_dim": 2,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 8,
        "tie_word_embeddings": False,
    },
}

# The real models, with the sizes given in their papers.
REAL = {
    "t2017": TOY["t2017"]
    | {
        "vocab_size": 37000,
        "hidden_size": 512,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "num_hidden_layers": 6,
        "intermediate_size": 2048,
        "max_position_embeddings": 512,
    },
    "gemma": TOY["gemma"]
    | {
        "vocab_size": 256128,
        "hidden_size": 2048,
        "num_attention_heads": 8,
        "num_hidden_layers": 18,
        "intermediate_size": 16384,
        "max_position_embeddings": 8192,
    },
    "llama": TOY["llama"]
    | {
        "vocab_size": 128000,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "num_hidden_layers": 32,
        "intermediate_size": 14336,
        "max_position_embeddings": 8192,
    },
}


def toy_config(key: str, layers: int = 1, **extra) -> ModelConfig:
    base = {
        "vocab_size": 8,
        "max_position_embeddings": 64,
        "hidden_size": C,
        "num_attention_heads": H,
        "num_hidden_layers": layers,
        "attn_implementation": "eager",
    }
    return ModelConfig(**(base | TOY[key] | extra))


def build(key: str, layers: int = 1, **extra) -> LabForCausalLM:
    model = LabForCausalLM(toy_config(key, layers, **extra)).eval()
    # Seeded after the construction, so the toy weights do not depend on how many random numbers
    # the repository's own initialisation draws.
    torch.manual_seed(21)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                continue
            p.copy_(rnd(torch.randn_like(p) * (0.5 if "embed" in name else 0.35)))
    return model


# ---------------------------------------------------------------- one forward pass, by hand
def trace(model: LabForCausalLM) -> dict:
    """Recomputes a one-layer forward pass step by step and checks it against the model."""
    cfg, layer = model.config, model.model.layers[0]
    att = layer.self_attn
    t: dict = {}
    with torch.no_grad():
        t["E"] = model.model.embed_tokens(IDS)[0]
        x = t["E"]
        if model.model.embed_positions is not None:
            t["P"] = model.model.embed_positions(T, 0)
            x = x + t["P"]
        t["x0"] = x
        pre = cfg.norm_position == "pre"
        a_in = layer.input_layernorm(x) if pre else x
        t["a_in"] = a_in

        if cfg.attn_type == "mha":
            hkv = cfg.num_key_value_heads
            q = (a_in @ att.q_proj.weight.T).view(T, H, D).transpose(0, 1)
            k = (a_in @ att.k_proj.weight.T).view(T, hkv, D).transpose(0, 1)
            v = (a_in @ att.v_proj.weight.T).view(T, hkv, D).transpose(0, 1)
            t["q_raw"], t["k_raw"], t["V_cached"] = q, k, v
            if att.rotary is not None:
                q, k = att.rotary(q[None])[0], att.rotary(k[None])[0]
            t["K_cached"] = k
            rep = H // hkv
            k, v = k.repeat_interleave(rep, 0), v.repeat_interleave(rep, 0)
        else:
            r, dr = att.r, att.d_r
            q = (a_in @ att.q_proj.weight.T).view(T, H, D + dr).transpose(0, 1)
            t["q_raw"] = q
            joint = a_in @ att.kv_a_proj_with_mqa.weight.T
            c, k_rope = joint[:, :r], joint[:, r:]
            c = att.kv_a_layernorm(c)
            t["c_kv"], t["k_rope_raw"] = c, k_rope
            kv = (c @ att.kv_b_proj.weight.T).view(T, H, 2 * D).transpose(0, 1)
            k, v = kv[..., :D], kv[..., D:]
            t["k_nope"] = k
            q = torch.cat([q[..., :D], att.rotary(q[..., D:][None])[0]], -1)
            k_rope = att.rotary(k_rope[None, None])[0, 0]
            t["k_rope"] = k_rope
            k = torch.cat([k, k_rope.expand(H, T, dr)], -1)

        dim = q.size(-1)
        scores = q @ k.transpose(-1, -2) / math.sqrt(dim)
        future = torch.ones(T, T, dtype=torch.bool).triu(1)
        A = F.softmax(scores.masked_fill(future, float("-inf")), -1)
        O = A @ v
        cat = O.transpose(0, 1).reshape(T, -1)
        attn_out = cat @ att.o_proj.weight.T
        with_res = t["x0"] + attn_out
        x1 = with_res if pre else layer.input_layernorm(with_res)
        t.update(
            q=q,
            k=k,
            v=v,
            scores=scores,
            A=A,
            O=O,
            cat=cat,
            attn_out=attn_out,
            sum1=with_res,
            x1=x1,
        )

        m_in = layer.post_attention_layernorm(x1) if pre else x1
        t["m_in"] = m_in
        mlp = layer.mlp
        if cfg.mlp_type == "mlp":
            t["up"] = m_in @ mlp.up_proj.weight.T + mlp.up_proj.bias
            t["act"] = mlp.act_fn(t["up"])
            m_out = t["act"] @ mlp.down_proj.weight.T + mlp.down_proj.bias
        elif cfg.mlp_type == "gated":
            t["gate"] = mlp.act_fn(m_in @ mlp.gate_proj.weight.T)
            t["up"] = m_in @ mlp.up_proj.weight.T
            m_out = (t["gate"] * t["up"]) @ mlp.down_proj.weight.T
        else:
            probs = F.softmax(m_in @ mlp.gate.weight.T, -1)
            top_p, top_i = probs.topk(mlp.k, -1)
            w = top_p / top_p.sum(-1, keepdim=True)
            experts = [e(m_in) for e in mlp.experts]
            m_out = torch.stack(
                [
                    sum(w[i, s] * experts[int(top_i[i, s])][i] for s in range(mlp.k))
                    for i in range(T)
                ]
            )
            t.update(probs=probs, top_i=top_i, w=w, experts=experts)
        t["m_out"] = m_out
        sum2 = x1 + m_out
        x2 = sum2 if pre else layer.post_attention_layernorm(sum2)
        t.update(sum2=sum2, x2=x2)
        t["final"] = model.model.norm(x2)
        t["logits"] = t["final"] @ model.lm_head.weight.T
        t["p_next"] = F.softmax(t["logits"], -1)
        torch.testing.assert_close(
            t["logits"], model(IDS).logits[0], atol=1e-4, rtol=1e-4
        )
    return t


# ---------------------------------------------------------------- small drawing helpers
def arrow(x0, y0, x1, y1, color="muted") -> str:
    return rf"\draw[-{{Stealth[length=2mm]}},{color},line width=0.9pt] ({x0:.3f},{y0:.3f}) -- ({x1:.3f},{y1:.3f});"


def heads(
    data, x, y, color, names, *, gap=0.22, cw=0.5, ch=CH, rows=None, digits=1
) -> list[str]:
    """One small matrix per head, side by side. data: (heads, T, d)."""
    out = []
    for h in range(len(data)):
        width = len(data[h][0]) * cw
        out.append(
            matrix(
                data[h],
                x,
                y,
                color,
                cw=cw,
                ch=ch,
                title=names[h],
                digits=digits,
                rows=rows if h == 0 else None,
            )
        )
        x += width + gap
    return out


def strip(values, x, y, color, cw=0.2, ch=0.36, vmax=None) -> str:
    """A long row drawn as colour only: bright = large, blue-grey = negative."""
    values = [float(v) for v in values]
    vmax = vmax or max(abs(v) for v in values) or 1.0
    out = []
    for j, v in enumerate(values):
        tone = color if v > 0 else "cS"
        pct = int(4 + 90 * min(abs(v) / vmax, 1.0))
        out.append(
            rf"\fill[{tone}!{pct}!panelbg] ({x + j * cw:.3f},{y:.3f}) rectangle ++({cw},{-ch});"
        )
    out.append(
        rf"\draw[{color},line width=0.4pt] ({x:.3f},{y:.3f}) rectangle ++({len(values) * cw:.3f},{-ch});"
    )
    return "\n".join(out)


def row(values, x, y, color, label="", cw=0.82, digits=2) -> list[str]:
    out = [matrix(values[None], x, y, color, cw=cw, digits=digits)]
    if label:
        out.append(note(x - 0.15, y - 0.23, label, "east", color))
    return out


# ---------------------------------------------------------------- walkthrough figures
def fig_embed(key: str, t: dict) -> None:
    if "P" not in t:
        body = [
            matrix(
                t["E"],
                0,
                0,
                "cX",
                rows=VOCAB[:5],
                cols=range(1, 9),
                cw=0.66,
                ch=CH,
                title=r"$X=E[\mathrm{ids}]$: one row of the embedding table per token",
            ),
            note(
                2.6,
                -2.45,
                r"no position is added here: RoPE will rotate $\qv$ and $\kv$ inside attention",
                color="muted",
            ),
        ]
    else:
        w = 0.6
        body = [
            matrix(
                t["E"],
                0,
                0,
                "cX",
                rows=VOCAB[:5],
                cw=w,
                ch=CH,
                title=r"$E[\mathrm{ids}]$",
            ),
            op(5.75, -1.0, "$+$"),
            matrix(t["P"], 6.15, 0, "cP", cw=w, ch=CH, title=r"$P$: sinusoids"),
            op(11.3, -1.0, "$=$"),
            matrix(t["x0"], 11.65, 0, "cO", cw=w, ch=CH, title=r"$X$"),
        ]
    save(f"{key}_embed", body)


def fig_qkv(key: str, t: dict, model: LabForCausalLM) -> None:
    cfg = model.config
    norm_name = (
        r"RMSNorm$(X)$"
        if cfg.norm_position == "pre"
        else r"$X$ (no norm before attention)"
    )
    body = [
        matrix(t["a_in"], 0, 0, "cX", rows=VOCAB[:5], cw=0.66, ch=CH, title=norm_name)
    ]
    q_names = [rf"$\qv_{h}$" for h in range(1, H + 1)]
    if cfg.attn_type == "mha":
        hkv = cfg.num_key_value_heads
        cw, gap = 0.64, 0.2
        block = D * cw + gap
        right = H * block + 0.7
        body.append(
            note(
                5.7,
                -0.5,
                rf"$\times\,W_q^{{\top}}$ $(8\times8)$: {H} query heads",
                "west",
                "cQ",
            )
        )
        body.append(
            note(
                5.7,
                -1.0,
                rf"$\times\,W_k^{{\top}}$ $(8\times{hkv * D})$: {hkv} key head{'s' if hkv > 1 else ''}",
                "west",
                "cK",
            )
        )
        body.append(
            note(
                5.7,
                -1.5,
                rf"$\times\,W_v^{{\top}}$ $(8\times{hkv * D})$: {hkv} value head{'s' if hkv > 1 else ''}",
                "west",
                "cV",
            )
        )
        body += heads(
            t["q_raw"], 0, -3.0, "cQ", q_names, rows=VOCAB[:5], cw=cw, gap=gap
        )
        body += heads(
            t["k_raw"],
            0,
            -5.9,
            "cK",
            [rf"$\kv_{h}$" for h in range(1, hkv + 1)],
            rows=VOCAB[:5],
            cw=cw,
            gap=gap,
        )
        body += heads(
            t["V_cached"],
            right,
            -5.9,
            "cV",
            [rf"$\vv_{h}$" for h in range(1, hkv + 1)],
            cw=cw,
            gap=gap,
        )
        if hkv < H:
            width = (H - hkv) * block - gap
            for x0 in (hkv * block, right + hkv * block):
                body.append(
                    rf"\draw[muted,dashed] ({x0:.3f},-5.9) rectangle ++({width:.3f},{-5 * CH:.3f});"
                )
                body.append(
                    note(
                        x0 + width / 2, -6.9, f"{H - hkv} heads not made", color="muted"
                    )
                )
    else:
        body.append(
            note(
                5.7, -0.5, r"$\times\,W_q^{\top}$: 4 query heads of $2+2$", "west", "cQ"
            )
        )
        body.append(
            note(
                5.7,
                -1.0,
                r"$\times\,W_{kv\downarrow}^{\top}$ $(8\times6)$: $c$ (4) and a rope key (2)",
                "west",
                "cK",
            )
        )
        body.append(
            note(
                5.7,
                -1.5,
                r"$c\,W_{kv\uparrow}^{\top}$ $(4\times16)$: all $\kv$ and $\vv$",
                "west",
                "cV",
            )
        )
        body += heads(
            t["q_raw"], 0, -3.0, "cQ", q_names, rows=VOCAB[:5], cw=0.62, gap=0.2
        )
        body.append(
            matrix(
                t["c_kv"],
                0,
                -5.9,
                "cK",
                cw=0.66,
                ch=CH,
                rows=VOCAB[:5],
                title=r"$c_{kv}$: cached",
            )
        )
        body.append(
            matrix(
                t["k_rope_raw"],
                3.2,
                -5.9,
                "cP",
                cw=0.66,
                ch=CH,
                title=r"$\kv^{rope}$: cached",
            )
        )
        body.append(
            note(
                5.0,
                -6.9,
                "these 6 numbers per token are all that is stored",
                "west",
                "muted",
            )
        )
        body += heads(
            t["k_nope"],
            0,
            -8.8,
            "cK",
            [rf"$\kv_{h}$" for h in range(1, H + 1)],
            rows=VOCAB[:5],
            cw=0.6,
            gap=0.16,
        )
        body += heads(
            t["v"],
            6.0,
            -8.8,
            "cV",
            [rf"$\vv_{h}$" for h in range(1, H + 1)],
            cw=0.6,
            gap=0.16,
        )
    save(f"{key}_qkv", body)


def fig_rope(key: str, t: dict) -> None:
    before = t["q_raw"][0][:, -2:]
    after = t["q"][0][:, -2:]
    body = [
        matrix(
            before,
            0,
            0,
            "cQ",
            rows=VOCAB[:5],
            cw=0.8,
            ch=CH,
            digits=2,
            title=r"$\qv_1$ before",
        ),
        arrow(1.85, -1.0, 4.4, -1.0),
        note(3.1, -0.7, "rotate row $t$", color="muted"),
        note(3.1, -1.3, "by $t$ radians", color="muted"),
        matrix(
            after, 4.6, 0, "cP", cw=0.8, ch=CH, digits=2, title=r"$\qv_1$ after RoPE"
        ),
    ]
    for pos in range(T):
        body.append(
            note(
                6.4, -(pos + 0.5) * CH, rf"$t={pos}$: angle {pos} rad", "west", "muted"
            )
        )
    for pos in range(T):
        c, s = math.cos(pos), math.sin(pos)
        a, b = float(before[pos, 0]), float(before[pos, 1])
        torch.testing.assert_close(
            after[pos],
            torch.tensor([c * a - s * b, s * a + c * b]),
            atol=1e-5,
            rtol=1e-4,
        )
    save(f"{key}_rope", body)


def fig_sharing(key: str, t: dict, model: LabForCausalLM) -> None:
    cfg = model.config
    mla = cfg.attn_type == "mla"
    rep = 1 if mla else H // cfg.num_key_value_heads
    colours = ["cK", "cP", "cS", "cO"]
    dim = t["q"].size(-1)
    body = []
    for h in range(H):
        y = -2.75 * h
        g = h // rep
        kname = (
            rf"$[\kv_{h + 1}\,|\,\kv^{{rope}}]^{{\top}}$"
            if mla
            else rf"$\kv_{g + 1}^{{\top}}$"
        )
        colour = "cK" if mla else colours[g]
        x = 0.0
        body.append(
            matrix(
                t["q"][h],
                x,
                y,
                "cQ",
                cw=0.56,
                ch=0.36,
                rows=VOCAB[:5],
                title=rf"$\qv_{h + 1}$",
                font=r"\tiny",
            )
        )
        x += dim * 0.56 + 0.45
        body.append(op(x - 0.23, y - 0.9, r"$\cdot$"))
        kt = t["k"][h].T
        body.append(
            matrix(
                kt,
                x,
                y - (5 - dim) * 0.18,
                colour,
                cw=0.6,
                ch=0.36,
                title=kname,
                font=r"\tiny",
            )
        )
        x += 3.0 + 0.55
        body.append(op(x - 0.27, y - 0.9, "$=$"))
        masked = [[j > i for j in range(T)] for i in range(T)]
        body.append(
            matrix(
                t["scores"][h],
                x,
                y,
                "cS",
                cw=0.58,
                ch=0.36,
                masked=masked,
                title=rf"$S_{h + 1}$",
                font=r"\tiny",
            )
        )
        x += 2.9 + 0.9
        body.append(arrow(x - 0.75, y - 0.9, x - 0.15, y - 0.9))
        body.append(
            matrix(
                t["A"][h],
                x,
                y,
                "cO",
                cw=0.55,
                ch=0.36,
                digits=2,
                vmax=1.0,
                title=rf"$A_{h + 1}$: softmax",
                font=r"\tiny",
            )
        )
    save(f"{key}_sharing", body)


def fig_output(key: str, t: dict, model: LabForCausalLM) -> None:
    post = model.config.norm_position == "post"
    names = [rf"$O_{h}$" for h in range(1, H + 1)]
    shared = model.config.attn_type == "mha" and model.config.num_key_value_heads < H
    formula = (
        r"$O_h=A_h\,\vv_{g(h)}$, with the values of its group:"
        if shared
        else r"$O_h=A_h\,\vv_h$, one per head:"
    )
    body = [note(-0.6, 0.85, formula, "west")]
    body += heads(t["O"], 0, 0, "cV", names, rows=VOCAB[:5], cw=0.62)
    body.append(
        note(
            6.6,
            -1.0,
            r"concatenate $\to 5\times8$, then $\times\,W_o^{\top}$ $(8\times8)$",
            "west",
            "cO",
        )
    )
    y = -3.0
    body.append(note(-0.6, y + 0.3, r"then, for every token (here ``bites''):", "west"))
    values = [
        (t["x0"][2], "cX", "$x$ (the layer input)"),
        (t["attn_out"][2], "cO", r"$+\;$ attention output"),
        (t["sum1"][2], "cP", "$=$ residual sum"),
    ]
    if post:
        values.append((t["x1"][2], "cS", "LayerNorm of the sum"))
    for i, (v, colour, label) in enumerate(values):
        body += row(v, 3.6, y - 0.55 * i, colour, label)
    save(f"{key}_output", body)


def fig_mlp(key: str, t: dict, model: LabForCausalLM) -> None:
    cfg = model.config
    who = 2  # "bites"
    post = cfg.norm_position == "post"
    name = "$x_1$" if post else "RMSNorm$(x_1)$"
    body = row(t["m_in"][who], 3.0, 0, "cX", name + r" ``bites'', $1\times8$")
    if cfg.mlp_type == "mlp":
        d = t["up"].size(-1)
        cw = 9.6 / d
        body += [
            strip(t["up"][who], 3.0, -0.9, "cK", cw),
            note(2.85, -1.08, rf"$xW_1^{{\top}}+b_1$ ($1\times{d}$)", "east", "cK"),
            strip(t["act"][who], 3.0, -1.55, "cO", cw),
            note(2.85, -1.73, "after ReLU", "east", "cO"),
            note(
                12.75,
                -1.73,
                rf"{int((t['act'][who] == 0).sum())} of {d} are zero",
                "west",
                "muted",
            ),
        ]
        y = -2.4
    elif cfg.mlp_type == "gated":
        d = t["up"].size(-1)
        cw = 9.6 / d
        product = t["gate"][who] * t["up"][who]
        body += [
            strip(t["gate"][who], 3.0, -0.9, "cQ", cw),
            note(
                2.85,
                -1.08,
                rf"gate: $\phi(xW_g^{{\top}})$ ($1\times{d}$)",
                "east",
                "cQ",
            ),
            note(7.8, -1.45, r"$\odot$"),
            strip(t["up"][who], 3.0, -1.65, "cV", cw),
            note(2.85, -1.83, r"content: $xW_{up}^{\top}$", "east", "cV"),
            strip(product, 3.0, -2.45, "cO", cw),
            note(2.85, -2.63, "their product", "east", "cO"),
        ]
        y = -3.3
    else:
        probs = t["probs"][who]
        a, b = (int(i) for i in t["top_i"][who])
        wa, wb = (float(v) for v in t["w"][who])
        body += row(probs, 3.0, -0.9, "cS", "router: $p$ over 4 experts")
        for e in (a, b):
            body.append(
                rf"\draw[white,line width=1.6pt] ({3.0 + e * 0.82:.3f},-0.9) rectangle ++(0.82,-0.46);"
            )
        body.append(
            note(6.5, -1.13, rf"take $E_{a + 1}$ and $E_{b + 1}$", "west", "muted")
        )
        body += row(
            t["experts"][a][who], 3.0, -1.75, "cQ", rf"$E_{a + 1}(x)\;\times\,{wa:.2f}$"
        )
        body += row(
            t["experts"][b][who], 3.0, -2.3, "cP", rf"$E_{b + 1}(x)\;\times\,{wb:.2f}$"
        )
        y = -3.15
    body += row(t["m_out"][who], 3.0, y, "cO", "MLP output")
    body += row(t["x1"][who], 3.0, y - 0.65, "cX", r"$+\;x_1$")
    body += row(t["sum2"][who], 3.0, y - 1.2, "cP", "$=$ residual sum")
    if post:
        body += row(t["x2"][who], 3.0, y - 1.75, "cS", "LayerNorm of the sum")
    save(f"{key}_mlp", body)


def fig_head(key: str, t: dict, model: LabForCausalLM) -> None:
    final = t["final"][-1]
    logits, p = t["logits"][-1], t["p_next"][-1]
    label = (
        "last row of the final RMSNorm"
        if model.config.norm_position == "pre"
        else "last row of the layer output"
    )
    body = row(final, 3.4, 0, "cX", label)
    tied = model.lm_head.weight is model.model.embed_tokens.weight
    body.append(arrow(6.3, -0.6, 6.3, -1.25))
    body.append(
        note(
            6.45,
            -0.92,
            r"$\times\,W_{head}^{\top}$ $(8\times8)$"
            + (", the embedding table itself" if tied else ", its own matrix"),
            "west",
            "cV",
        )
    )
    body += row(logits, 3.4, -1.4, "cS", "logits, one per word")
    for i, word in enumerate(VOCAB):
        x = 3.4 + i * 0.82 + 0.41
        height = 2.4 * float(p[i])
        body.append(
            rf"\fill[cO] ({x - 0.24:.3f},-4.6) rectangle ++(0.48,{height:.3f});"
        )
        body.append(
            rf"\node[font=\scriptsize,text=white] at ({x:.3f},{-4.6 + height + 0.22:.3f}) {{{float(p[i]):.2f}}};"
        )
        body.append(
            rf"\node[font=\scriptsize,text=muted] at ({x:.3f},-4.85) {{{word}}};"
        )
    body.append(rf"\draw[muted] (3.4,-4.6) -- ({3.4 + 8 * 0.82:.3f},-4.6);")
    body.append(note(3.25, -3.5, "softmax", "east", "cO"))
    body.append(note(3.25, -3.95, "next-token probabilities", "east", "muted"))
    save(f"{key}_head", body)


# ---------------------------------------------------------------- MHA, GQA, MQA on the same input
def compare_sharing(t: dict) -> None:
    """Same query weights and the same input; GQA and MQA keep only some of MHA's K/V heads."""
    torch.manual_seed(5)
    x = t["a_in"]
    base = {
        "vocab_size": 8,
        "max_position_embeddings": 64,
        "hidden_size": C,
        "num_attention_heads": H,
        "attn_implementation": "eager",
        "position_embedding_type": "none",
    }
    full = LabAttention(ModelConfig(**base)).eval()
    with torch.no_grad():
        for p in full.parameters():
            p.copy_(rnd(torch.randn_like(p) * 0.4))
    Wk, Wv = full.k_proj.weight.detach(), full.v_proj.weight.detach()
    q = (x @ full.q_proj.weight.T.detach()).view(T, H, D).transpose(0, 1)
    future = torch.ones(T, T, dtype=torch.bool).triu(1)
    body, outputs, weights = [], {}, {}
    variants = [("MHA", 4, [0, 1, 2, 3]), ("GQA", 2, [0, 2]), ("MQA", 1, [0])]
    for i, (name, hkv, kept) in enumerate(variants):
        small = LabAttention(ModelConfig(**base, num_key_value_heads=hkv)).eval()
        index = [h * D + j for h in kept for j in range(D)]
        with torch.no_grad():
            small.q_proj.weight.copy_(full.q_proj.weight)
            small.o_proj.weight.copy_(full.o_proj.weight)
            small.k_proj.weight.copy_(Wk[index])
            small.v_proj.weight.copy_(Wv[index])
        k = (
            (x @ Wk[index].T)
            .view(T, hkv, D)
            .transpose(0, 1)
            .repeat_interleave(H // hkv, 0)
        )
        v = (
            (x @ Wv[index].T)
            .view(T, hkv, D)
            .transpose(0, 1)
            .repeat_interleave(H // hkv, 0)
        )
        A = F.softmax(
            (q @ k.transpose(-1, -2) / math.sqrt(D)).masked_fill(future, float("-inf")),
            -1,
        )
        manual = (A @ v).transpose(0, 1).reshape(T, C) @ full.o_proj.weight.T.detach()
        with torch.no_grad():
            outputs[name] = small(x[None])[0]
        torch.testing.assert_close(outputs[name], manual)
        weights[name] = A
        used = kept[3 // (H // hkv)]
        xx = i * 5.3
        body.append(
            note(
                xx + 1.5,
                1.45,
                rf"\textbf{{{name}}}: head 4 reads $\kv_{used + 1},\vv_{used + 1}$",
            )
        )
        body.append(
            matrix(
                A[3],
                xx,
                0.3,
                "cO",
                cw=0.6,
                ch=0.42,
                digits=2,
                vmax=1.0,
                title=r"weights of head 4",
                rows=VOCAB[:5] if i == 0 else None,
                font=r"\tiny",
            )
        )
        body.append(
            matrix(
                outputs[name][4:5],
                xx - 0.9,
                -2.45,
                "cP",
                cw=0.6,
                digits=1,
                font=r"\tiny",
            )
        )
        body.append(note(xx + 1.5, -2.2, r"layer output for ``man''", color="cP"))
    save("compare_sharing", body)
    torch.testing.assert_close(
        weights["MHA"][0], weights["MQA"][0]
    )  # head 1 keeps its own K in all three
    torch.testing.assert_close(weights["MHA"][2], weights["GQA"][2])
    rows = [
        r"\begin{tabular}{lrr}\toprule & mean $|A-A_{\mathrm{MHA}}|$ & mean $|y-y_{\mathrm{MHA}}|$\\\midrule"
    ]
    for name in ("GQA", "MQA"):
        rows.append(
            rf"{name} & {float((weights[name] - weights['MHA']).abs().mean()):.3f} & "
            rf"{float((outputs[name] - outputs['MHA']).abs().mean()):.3f}\\"
        )
    rows.append(r"\bottomrule\end{tabular}")
    (OUT / "compare_diff.tex").write_text("\n".join(rows), encoding="utf-8")


# ---------------------------------------------------------------- parameters, compute, cache
def count(module) -> int:
    return sum(p.numel() for p in {id(p): p for p in module.parameters()}.values())


def spaced(n: float) -> str:
    return f"{n:,.0f}".replace(",", r"\,")


def short(n: float) -> str:
    for size, unit in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if n >= size:
            return f"{n / size:.2f}{unit}"
    return f"{n:.0f}"


def sizes() -> dict:
    """Parameter counts of the real sizes, counted on the repository modules (no memory used)."""
    out = {}
    for key, real in REAL.items():
        cfg = ModelConfig(**real)
        with torch.device("meta"):
            model = LabForCausalLM(cfg)
        layer = model.model.layers[0]
        C_, L, hkv, hd = (
            cfg.hidden_size,
            cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )
        n_att, n_mlp = count(layer.self_attn), count(layer.mlp)
        n_norm = (
            count(layer.input_layernorm) + count(layer.post_attention_layernorm) + 0
        )
        assert n_att == 2 * C_ * C_ + 2 * C_ * hkv * hd
        out[key] = {
            "cfg": cfg,
            "total": count(model),
            "att": n_att,
            "mlp": n_mlp,
            "norm": n_norm,
            "emb": cfg.vocab_size * C_,
            "L": L,
        }
    g = out["gemma"]
    # Gemma, Table 2: the assembly of repository blocks has exactly the published number of parameters.
    assert g["emb"] == 524_550_144
    assert g["total"] - g["emb"] == 1_981_884_416
    ll = out["llama"]
    assert 8.0e9 < ll["total"] < 8.1e9
    assert 37e6 < out["t2017"]["total"] < 39e6
    return out


def cache_numbers(cfg: ModelConfig, hkv: int | None = None) -> int:
    return 2 * (hkv or cfg.num_key_value_heads) * cfg.head_dim * cfg.num_hidden_layers


def cost_tables(real: dict) -> None:
    context = 4096
    for key, s in real.items():
        cfg = s["cfg"]
        C_, H_, hkv, hd, L = (
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            s["L"],
        )
        proj = s["att"]
        attend_ops = 2 * C_ * context
        mlp_ops = s["mlp"] - (C_ + cfg.intermediate_size if cfg.mlp_bias else 0)
        cache = cache_numbers(cfg)
        rows = [
            r"\begin{tabular}{lrr}\toprule & toy ($C=8$, 1 layer) & real model\\\midrule",
        ]
        toy = build(key)
        toy_layer = toy.model.layers[0]
        rows += [
            rf"Attention parameters per layer & {count(toy_layer.self_attn)} & {spaced(s['att'])}\\",
            rf"MLP parameters per layer & {count(toy_layer.mlp)} & {spaced(s['mlp'])}\\",
            rf"Embedding table & {8 * C} & {spaced(s['emb'])}\\",
            rf"Total parameters & {spaced(count(toy))} & {spaced(s['total'])}\\\midrule",
            r"\multicolumn{3}{l}{\emph{Multiply-adds for one new token when 4096 tokens are cached}}\\",
            rf"q, k, v, o projections per layer & & {short(proj)}\\",
            rf"Scores and weighted sum per layer, $2CT$ & & {short(attend_ops)}\\",
            rf"MLP per layer & & {short(mlp_ops)}\\",
            rf"All layers, plus the output head & & {short(L * (proj + attend_ops + mlp_ops) + s['emb'])}\\\midrule",
            r"\multicolumn{3}{l}{\emph{KV cache}}\\",
            rf"Numbers per token, all layers & {2 * toy.config.num_key_value_heads * D} & {spaced(cache)}\\",
            rf"One sequence of 8192 tokens, 16-bit & & {cache * 8192 * 2 / 2**30:.2f} GiB\\",
            r"\bottomrule\end{tabular}",
        ]
        (OUT / f"cost_{key}.tex").write_text("\n".join(rows), encoding="utf-8")

        options = [
            ("MHA", H_),
            ("GQA, 8 groups" if H_ > 8 else "GQA, 2 groups", 8 if H_ > 8 else 2),
            ("MQA", 1),
        ]
        rows = [
            r"\begin{tabular}{lrrr}\toprule If this model used & K/V parameters per layer & cache per token & 8192 tokens\\\midrule"
        ]
        for name, groups in options:
            mark = r" $\leftarrow$ used" if groups == hkv else ""
            n = cache_numbers(cfg, groups)
            rows.append(
                rf"{name}{mark} & {spaced(2 * C_ * groups * hd)} & {spaced(n)} & {n * 8192 * 2 / 2**30:.2f} GiB\\"
            )
        rows.append(r"\bottomrule\end{tabular}")
        (OUT / f"variants_{key}.tex").write_text("\n".join(rows), encoding="utf-8")


def deepseek_tables(real: dict) -> None:
    """DeepSeek-V2 cannot be built from the repository blocks, so these follow the paper's formulas."""
    C_, H_, dh, L, dc, dr = 5120, 128, 128, 60, 512, 64
    expert = 3 * C_ * 1536
    routed_all, active = (2 + 160) * expert, (2 + 6) * expert
    assert (
        3.8e9 < routed_all < 3.84e9
        and 225e9 < 59 * routed_all < 227e9
        and 11e9 < 59 * active < 11.3e9
    )
    mla = (dc + dr) * L
    mha = 2 * H_ * dh * L
    assert (mla, mha) == (34560, 1966080)
    toy = build("deepseek")
    layer = toy.model.layers[0]
    rows = [
        r"\begin{tabular}{lrr}\toprule & toy ($C=8$, 1 layer) & real model (paper)\\\midrule",
        rf"Attention parameters per layer & {count(layer.self_attn)} & --\\",
        rf"One expert (SwiGLU) & {count(layer.mlp.experts[0])} & {spaced(expert)}\\",
        rf"All experts of a layer & {count(layer.mlp) - count(layer.mlp.gate)} & {short(routed_all)} (2 shared + 160 routed)\\",
        rf"Experts used by one token & {2 * count(layer.mlp.experts[0])} & {short(active)} (2 shared + 6 routed)\\",
        rf"Total parameters & {spaced(count(toy))} & 236G, of which 21G active\\\midrule",
        r"\multicolumn{3}{l}{\emph{KV cache}}\\",
        rf"Numbers per token, all layers & {toy.model.layers[0].self_attn.kv_cache_dims_per_token()} & {spaced(mla)}\\",
        rf"One sequence of 8192 tokens, 16-bit & & {mla * 8192 * 2 / 2**30:.2f} GiB\\",
        r"\bottomrule\end{tabular}",
    ]
    (OUT / "cost_deepseek.tex").write_text("\n".join(rows), encoding="utf-8")
    rows = [
        r"\begin{tabular}{lrrr}\toprule If this model used & cached per token and layer & all layers & 8192 tokens\\\midrule"
    ]
    for name, n in (
        ("MHA", 2 * H_ * dh),
        ("GQA, 8 groups", 2 * 8 * dh),
        ("MQA", 2 * dh),
        (r"MLA $\leftarrow$ used", dc + dr),
    ):
        rows.append(
            rf"{name} & {spaced(n)} & {spaced(n * L)} & {n * L * 8192 * 2 / 2**30:.2f} GiB\\"
        )
    rows.append(r"\bottomrule\end{tabular}")
    (OUT / "variants_deepseek.tex").write_text("\n".join(rows), encoding="utf-8")


def side_by_side(real: dict) -> None:
    rows = [
        r"\begin{tabular}{lrrrr}\toprule & 2017 (base) & Gemma 2B & Llama 3 8B & DeepSeek-V2\\\midrule"
    ]
    a, b, c = real["t2017"], real["gemma"], real["llama"]

    def line(label, values):
        rows.append(label + " & " + " & ".join(values) + r"\\")

    line("Layers $L$", ["6", "18", "32", "60"])
    line("Width $C$", ["512", "2048", "4096", "5120"])
    line("Query heads $H$", ["8", "8", "32", "128"])
    line("K/V heads $H_{kv}$", ["8", "1", "8", "latent"])
    line("Head size $d$", ["64", "256", "128", "128"])
    line("MLP inner size", ["2048", "16384", "14336", "1536 per expert"])
    line(
        "Parameters", [short(a["total"]), short(b["total"]), short(c["total"]), "236G"]
    )
    line(
        "Parameters that are in MLPs",
        [f"{100 * s['mlp'] * s['L'] / s['total']:.0f}\\%" for s in (a, b, c)]
        + [r"$>$90\%"],
    )
    line(
        "Cache numbers per token",
        [spaced(cache_numbers(s["cfg"])) for s in (a, b, c)] + [spaced(34560)],
    )
    line(
        "Same, if it were MHA",
        [
            spaced(cache_numbers(s["cfg"], s["cfg"].num_attention_heads))
            for s in (a, b, c)
        ]
        + [spaced(1966080)],
    )
    line(
        "Cache, 8192 tokens, 16-bit",
        [f"{cache_numbers(s['cfg']) * 8192 * 2 / 2**30:.2f} GiB" for s in (a, b, c)]
        + [f"{34560 * 8192 * 2 / 2**30:.2f} GiB"],
    )
    rows.append(r"\bottomrule\end{tabular}")
    (OUT / "side_by_side.tex").write_text("\n".join(rows), encoding="utf-8")


# ---------------------------------------------------------------- KV cache must not change the result
def check_cache() -> None:
    for key in TOY:
        for impl in ("eager", "sdpa"):
            model = build(key, layers=2, attn_implementation=impl)
            with torch.no_grad():
                whole = model(IDS).logits
                cache = KVCache()
                parts = [
                    model(IDS[:, :3], cache=cache).logits,
                    model(IDS[:, 3:4], cache=cache).logits,
                    model(IDS[:, 4:], cache=cache).logits,
                ]
            torch.testing.assert_close(torch.cat(parts, 1), whole, atol=1e-4, rtol=1e-4)
            per_token = sum(
                layer.self_attn.kv_cache_dims_per_token()
                for layer in model.model.layers
            )
            assert cache.num_bytes() == T * per_token * 4 and cache.seq_len == T
        out = build(key).train()(IDS, labels=IDS)
        assert torch.isfinite(out.loss)
        # Only the mixture of experts has a router loss, and only while training.
        assert (out.aux_loss is not None) == (key == "deepseek")


def run(words: list[str]) -> None:
    assert words == VOCAB[:5]
    traces = {}
    for key in TOY:
        model = build(key)
        t = traces[key] = trace(model)
        fig_embed(key, t)
        fig_qkv(key, t, model)
        if model.model.embed_positions is None:
            fig_rope(key, t)
        fig_sharing(key, t, model)
        fig_output(key, t, model)
        fig_mlp(key, t, model)
        fig_head(key, t, model)
    compare_sharing(traces["llama"])
    real = sizes()
    cost_tables(real)
    deepseek_tables(real)
    side_by_side(real)
    check_cache()
