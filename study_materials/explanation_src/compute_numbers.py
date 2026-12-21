"""Computes every number shown in explanation.pdf by running the code in src/.

Each hand-written step is asserted against the real modules, and the numeric figures are
written to generated/*.tex. Run from the repository root:

    .venv/Scripts/python.exe study_materials/explanation_src/compute_numbers.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from draw import OUT, dot_line, matrix, note, num, op, rnd, save

from src.config import ModelConfig
from src.model.attention import LabAttention, LabMLAttention, attend
from src.model.cache import KVCache
from src.model.norm import LayerNorm, RMSNorm
from src.model.positional import (
    RotaryEmbedding,
    SinusoidalPositionalEmbedding,
    alibi_bias,
    alibi_slopes,
)

WORDS = ["the", "dog", "bites", "a", "man"]
T, C, H, HD = 5, 8, 2, 4
ROW, COL = 2, 1  # the highlighted query ("bites") and key ("dog")


def config(**kw) -> ModelConfig:
    base = {
        "vocab_size": 8,
        "max_position_embeddings": 64,
        "hidden_size": C,
        "num_attention_heads": H,
        "attn_implementation": "eager",
        "position_embedding_type": "none",
    }
    return ModelConfig(**(base | kw))


torch.manual_seed(7)

# ---------------------------------------------------------------- the running example
X = rnd(torch.randn(T, C))
layer = LabAttention(config()).eval()
with torch.no_grad():
    for lin in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj):
        lin.weight.copy_(rnd(torch.randn_like(lin.weight) * 0.5))

Wq, Wk, Wv = (lin.weight.detach() for lin in (layer.q_proj, layer.k_proj, layer.v_proj))
Q = (X @ Wq.T).view(T, H, HD).transpose(0, 1)  # (H, T, d)
K = (X @ Wk.T).view(T, H, HD).transpose(0, 1)
V = (X @ Wv.T).view(T, H, HD).transpose(0, 1)
q, k, v = Q[0], K[0], V[0]

raw = q @ k.T
scaled = raw / math.sqrt(HD)
future = torch.ones(T, T, dtype=torch.bool).triu(1)
A = F.softmax(scaled.masked_fill(future, float("-inf")), dim=-1)
Y = A @ v

# The walk-through must be exactly what the repository code does.
torch.testing.assert_close(
    Y, attend(q[None, None], k[None, None], v[None, None], "eager")[0, 0]
)
AH = F.softmax(
    (Q @ K.transpose(-1, -2) / math.sqrt(HD)).masked_fill(future, float("-inf")), -1
)
manual = (AH @ V).transpose(0, 1).reshape(T, H * HD) @ layer.o_proj.weight.T
with torch.no_grad():
    full = layer(X[None])[0]
torch.testing.assert_close(manual, full)

DIMS = [str(i) for i in range(C)]

# Figure: the sentence as a matrix
save(
    "embeddings",
    matrix(
        X,
        0,
        0,
        "cX",
        rows=WORDS,
        cols=DIMS,
        title=r"$X$: 5 tokens $\times$ $C=8$ features",
    ),
)

# Figure: order does not matter without positions
perm = [3, 4, 2, 0, 1]  # "a man bites the dog"
plain = attend(q[None, None], k[None, None], v[None, None], "eager", is_causal=False)[
    0, 0
]
p = torch.tensor(perm)
shuffled = attend(
    q[p][None, None], k[p][None, None], v[p][None, None], "eager", is_causal=False
)[0, 0]
torch.testing.assert_close(plain[p], shuffled)
body = [
    matrix(
        plain, 0, 0, "cO", rows=WORDS, title="output: ``the dog bites a man''", hrow=1
    ),
    matrix(
        shuffled,
        6.2,
        0,
        "cO",
        rows=[WORDS[i] for i in perm],
        title="output: ``a man bites the dog''",
        hrow=4,
    ),
    note(
        4.5,
        -2.75,
        "Same rows, only reordered: ``dog'' gets the identical vector in both sentences.",
        color="muted",
    ),
]
save("order_blind", body)

# Figure: X W^T = Q
Wh = Wq[:HD].T  # (C, d), the part of the projection belonging to head 0
ch = 0.46
body = [
    matrix(X, 0, 0, "cX", cw=0.66, rows=WORDS, title=r"$X$ \;($5\times8$)", hrow=ROW),
    op(5.55, -1.15, r"$\cdot$"),
    matrix(
        Wh, 5.85, 0, "white", cw=0.66, title=r"$W_Q^{\top}$ \;($8\times4$)", hcol=COL
    ),
    op(8.8, -1.15, r"$=$"),
    matrix(q, 9.15, 0, "cQ", cw=0.66, title=r"$Q$ \;($5\times4$)", hcell=(ROW, COL)),
    note(
        5.6,
        -4.25,
        r"row ``bites'' of $X$ \;$\cdot$\; column 1 of $W_Q^{\top}$ \;=\; one number of $Q$:",
    ),
    note(
        5.6,
        -4.75,
        dot_line(
            X[ROW, :4], Wh[:4, COL], float((X[ROW, :4] * Wh[:4, COL]).sum())
        ).replace(
            r"\approx " + f"{float((X[ROW, :4] * Wh[:4, COL]).sum()):.2f}$", r"+ \dots$"
        ),
        color="muted",
    ),
    note(
        5.6,
        -5.25,
        dot_line(X[ROW, 4:], Wh[4:, COL], float(q[ROW, COL])).replace(
            "$(", r"$\dots + (", 1
        ),
        color="muted",
    ),
]
save("projection", body)

# Figure: K and V
body = [
    matrix(k, 0, 0, "cK", rows=WORDS, title=r"$K = X W_K^{\top}$"),
    matrix(v, 4.6, 0, "cV", rows=WORDS, title=r"$V = X W_V^{\top}$"),
]
save("keys_values", body)

# Figure: Q K^T
body = [
    matrix(q, 0, 0, "cQ", rows=WORDS, title=r"$Q$ \;($5\times4$)", hrow=ROW),
    op(3.1, -1.15, r"$\cdot$"),
    matrix(
        k.T, 3.45, 0.0, "cK", cols=WORDS, title=r"$K^{\top}$ \;($4\times5$)", hcol=COL
    ),
    op(7.3, -1.15, r"$=$"),
    matrix(
        raw,
        8.55,
        0,
        "cS",
        rows=WORDS,
        cols=WORDS,
        title=r"$S = QK^{\top}$ \;($5\times5$)",
        hcell=(ROW, COL),
        cw=0.8,
    ),
    note(
        6.2,
        -2.85,
        r"$s_{\text{bites},\text{dog}} = q_{\text{bites}} \cdot k_{\text{dog}} =$ "
        + dot_line(q[ROW], k[:, :][COL], float(raw[ROW, COL])),
    ),
]
save("scores", body)

# Figure: scale and mask
body = [
    matrix(
        scaled,
        0,
        0,
        "cS",
        rows=WORDS,
        cols=WORDS,
        title=r"$S/\sqrt{4}$",
        digits=2,
        cw=0.78,
        hrow=ROW,
    ),
    r"\draw[->,white,line width=1pt] (4.15,-1.15) -- node[above,font=\scriptsize]{causal} node[below,font=\scriptsize]{mask} (5.55,-1.15);",
    matrix(
        scaled,
        6.7,
        0,
        "cS",
        rows=WORDS,
        cols=WORDS,
        title=r"future keys set to $-\infty$",
        digits=2,
        cw=0.78,
        masked=future.tolist(),
        hrow=ROW,
    ),
]
save("mask", body)

# Figure: softmax of one row, as bars
row = scaled[ROW, : ROW + 1]
ex = row.exp()
prob = ex / ex.sum()
torch.testing.assert_close(prob, A[ROW, : ROW + 1])
body = [note(0.0, 0.35, r"row ``bites''", "west", "muted")]
for head, x0, vals, color, digits in (
    (r"score $s$", 0.0, row, "cS", 2),
    (r"$e^{s}$", 5.2, ex, "cK", 2),
    (r"$e^{s}/\sum e^{s}$", 10.4, prob, "cO", 2),
):
    body.append(note(x0 + 1.9, -0.05, head))
    top = max(abs(float(t)) for t in vals)
    for i, val in enumerate(vals.tolist()):
        yy = -0.55 - 0.45 * i
        length = 2.1 * abs(val) / top
        body.append(note(x0 + 0.7, yy, WORDS[i], "east", "muted"))
        body.append(
            rf"\fill[{color}] ({x0 + 0.8:.3f},{yy - 0.13:.3f}) rectangle ++({length:.3f},0.26);"
        )
        body.append(note(x0 + 0.9 + length, yy, num(val, digits), "west"))
body.append(r"\draw[->,white] (4.2,-1.0) -- (5.0,-1.0);")
body.append(r"\draw[->,white] (9.4,-1.0) -- (10.2,-1.0);")
body.append(
    note(
        7.0,
        -2.1,
        rf"$\sum e^{{s}} = {float(ex.sum()):.2f}$, and the weights add up to 1.",
        color="muted",
    )
)
save("softmax_row", body)

# Figure: A V = Y
body = [
    matrix(
        A,
        0,
        0,
        "cO",
        rows=WORDS,
        cols=WORDS,
        title=r"weights $A$ \;($5\times5$)",
        digits=2,
        cw=0.74,
        hrow=ROW,
        vmax=1.0,
    ),
    op(4.05, -1.15, r"$\cdot$"),
    matrix(v, 4.4, 0, "cV", title=r"$V$ \;($5\times4$)", hcol=COL),
    op(7.55, -1.15, r"$=$"),
    matrix(
        Y, 7.9, 0, "cO", title=r"$Y$ \;($5\times4$)", digits=2, hcell=(ROW, COL), cw=0.8
    ),
    note(
        5.6,
        -2.85,
        r"$y_{\text{bites},1} = \sum_j A_{\text{bites},j}\,V_{j,1} =$ "
        + " $+$ ".join(
            f"{float(A[ROW, j]):.2f}({float(v[j, COL]):.1f})" for j in range(ROW + 1)
        )
        + rf" $\approx$ {float(Y[ROW, COL]):.2f}",
    ),
]
save("weighted_sum", body)

# Figure: the output of attend as a mix of value arrows
# Figure: two heads look differently
body = [
    matrix(
        AH[0],
        0,
        0,
        "cO",
        rows=WORDS,
        cols=WORDS,
        title="head 0 weights",
        digits=2,
        cw=0.8,
        vmax=1.0,
    ),
    matrix(
        AH[1],
        6.0,
        0,
        "cP",
        rows=WORDS,
        cols=WORDS,
        title="head 1 weights",
        digits=2,
        cw=0.8,
        vmax=1.0,
    ),
    note(
        4.5,
        -2.8,
        "Same sentence, same code, different projection weights: two different attention patterns.",
        color="muted",
    ),
]
save("two_heads", body)

# ---------------------------------------------------------------- positions
# Sinusoidal heat map
sin_cfg = config(
    hidden_size=32, max_position_embeddings=40, position_embedding_type="sinusoidal"
)
PE = SinusoidalPositionalEmbedding(sin_cfg)(40)
for pos in (0, 7):
    for i in (0, 3):
        assert abs(float(PE[pos, 2 * i]) - math.sin(pos / 10000 ** (2 * i / 32))) < 1e-5
        assert (
            abs(float(PE[pos, 2 * i + 1]) - math.cos(pos / 10000 ** (2 * i / 32)))
            < 1e-5
        )
body = []
cw, chh = 0.36, 0.14
for pos in range(40):
    for dim in range(32):
        val = float(PE[pos, dim])
        col = "cQ" if val >= 0 else "cO"
        body.append(
            rf"\fill[{col}!{int(abs(val) * 90) + 5}!panelbg] ({dim * cw:.3f},{-pos * chh:.3f}) rectangle ++({cw},{-chh});"
        )
for dim in (0, 8, 16, 24, 31):
    body.append(note((dim + 0.5) * cw, 0.2, str(dim), color="muted"))
for pos in (0, 10, 20, 30, 39):
    body.append(note(-0.1, -(pos + 0.5) * chh, str(pos), "east", "muted"))
body.append(note(16 * cw, 0.6, "dimension"))
body.append(
    r"\node[rotate=90,font=\footnotesize,text=white] at (-0.85,-2.8) {position};"
)
body.append(note(11.75, -0.4, r"\textbf{left:} fast waves,", "west"))
body.append(note(11.75, -0.85, "neighbours differ", "west", "muted"))
body.append(note(11.75, -3.6, r"\textbf{right:} slow waves,", "west"))
body.append(note(11.75, -4.05, "change only over", "west", "muted"))
body.append(note(11.75, -4.45, "long distances", "west", "muted"))
body.append(
    note(11.75, -2.0, r"\textcolor{cQ}{blue} $>0$, \textcolor{cO}{red} $<0$", "west")
)
save("sinusoidal", body)

# RoPE: numbers for one pair, and the whole-head invariance
rope = RotaryEmbedding(HD, 64)
a, b = torch.randn(1, 1, 1, HD), torch.randn(1, 1, 1, HD)
score = lambda m, n: float((rope(a, offset=m) * rope(b, offset=n)).sum())
assert abs(score(10, 7) - score(40, 37)) < 1e-4
rows = [(2, 1), (12, 11), (32, 31), (2, 0), (12, 2)]
tab = [
    r"\begin{tabular}{rrrr}\toprule $m$ (query) & $n$ (key) & $m-n$ & $q_m\cdot k_n$\\\midrule"
]
tab += [rf"{m} & {n} & {m - n} & ${score(m, n):.4f}$\\" for m, n in rows]
tab.append(r"\bottomrule\end{tabular}")
(OUT / "rope_table.tex").write_text("\n".join(tab), encoding="utf-8")

# rotate-half is the textbook 2x2 rotation applied to the pairs (i, i + d/2)
x = torch.randn(1, 1, 1, 8)
r8 = RotaryEmbedding(8, 16)
got = r8(x, offset=5)[0, 0, 0]
for i in range(4):
    ang = 5 * 10000 ** (-2 * i / 8)
    a0, b0 = float(x[0, 0, 0, i]), float(x[0, 0, 0, i + 4])
    assert abs(float(got[i]) - (a0 * math.cos(ang) - b0 * math.sin(ang))) < 1e-5
    assert abs(float(got[i + 4]) - (a0 * math.sin(ang) + b0 * math.cos(ang))) < 1e-5

# ALiBi
s8 = alibi_slopes(8)
torch.testing.assert_close(s8, torch.tensor([2.0 ** -(i + 1) for i in range(8)]))
body = []
for i, s in enumerate(s8.tolist()):
    yy = -0.42 * i
    body.append(note(0.9, yy, f"head {i}", "east", "muted"))
    body.append(rf"\fill[cO] (1.05,{yy - 0.12:.3f}) rectangle ++({9 * s:.3f},0.24);")
    body.append(note(1.15 + 9 * s, yy, rf"$m = 1/{round(1 / s)}$", "west"))
body.append(note(10.2, -0.7, "steep slope: looks only nearby", "west"))
body.append(note(10.2, -2.55, "flat slope: still sees far away", "west"))
save("alibi_slopes", body)

bias = alibi_bias(2, T)  # slopes 1/16 and 1/256 for two heads
bias8 = alibi_bias(8, T)
tiny = r"\tiny"
body = [
    matrix(
        bias8[0],
        0,
        0,
        "cO",
        rows=WORDS,
        cols=WORDS,
        title=r"head 0 ($m=\frac12$)",
        digits=1,
        masked=future.tolist(),
        cw=0.8,
        vmax=2.0,
        font=tiny,
    ),
    matrix(
        bias8[2],
        4.9,
        0,
        "cO",
        cols=WORDS,
        title=r"head 2 ($m=\frac18$)",
        digits=2,
        masked=future.tolist(),
        cw=0.8,
        vmax=2.0,
        font=tiny,
    ),
    matrix(
        bias8[7] * 256,
        9.8,
        0,
        "cO",
        cols=WORDS,
        title=r"head 7 ($m=\frac1{256}$), shown $\times 256$",
        digits=0,
        masked=future.tolist(),
        cw=0.8,
        vmax=8.0,
        font=tiny,
    ),
]
save("alibi_bias", body)

A_alibi = F.softmax((scaled + bias8[0]).masked_fill(future, float("-inf")), -1)
torch.testing.assert_close(
    A_alibi @ v,
    attend(q[None, None], k[None, None], v[None, None], "eager", bias8[:1])[0, 0],
)
body = [
    matrix(
        A,
        0,
        0,
        "cO",
        rows=WORDS,
        cols=WORDS,
        title="weights without ALiBi",
        digits=2,
        cw=0.8,
        vmax=1.0,
        hrow=4,
    ),
    matrix(
        A_alibi,
        6.2,
        0,
        "cO",
        rows=WORDS,
        cols=WORDS,
        title=r"with head-0 bias ($m=\frac12$)",
        digits=2,
        cw=0.8,
        vmax=1.0,
        hrow=4,
    ),
    note(
        4.7,
        -2.8,
        "The weight moves towards recent tokens (the right end of each row).",
        color="muted",
    ),
]
save("alibi_effect", body)

# A bias that only depends on the key index gives the same causal weights (softmax ignores row constants)
key_only = 0.5 * torch.arange(T).float()
torch.testing.assert_close(
    A_alibi,
    F.softmax((scaled + key_only[None, :]).masked_fill(future, float("-inf")), -1),
)

# ---------------------------------------------------------------- KV cache
for impl in ("eager", "sdpa"):
    for pe in ("rope", "alibi", "none"):
        for cls in (LabAttention, LabMLAttention):
            cfg = config(
                hidden_size=16,
                num_attention_heads=2,
                attn_implementation=impl,
                position_embedding_type=pe,
            )
            m = cls(cfg).eval()
            z = torch.randn(1, 6, 16)
            with torch.no_grad():
                whole = m(z)
                cache = KVCache()
                first = m(z[:, :3], offset=0, layer_cache=cache.layer(0))
                second = m(z[:, 3:5], offset=3, layer_cache=cache.layer(0))
                third = m(z[:, 5:], offset=5, layer_cache=cache.layer(0))
            torch.testing.assert_close(
                torch.cat([first, second, third], 1), whole, atol=1e-5, rtol=1e-4
            )

# ---------------------------------------------------------------- MHA / GQA / MQA / MLA sizes
sizes = {
    "hidden_size": 128,
    "num_attention_heads": 8,
    "position_embedding_type": "rope",
}
variants = {
    "MHA ($H_{kv}=8$)": LabAttention(config(**sizes)),
    "GQA ($H_{kv}=2$)": LabAttention(config(**sizes, num_key_value_heads=2)),
    "MQA ($H_{kv}=1$)": LabAttention(config(**sizes, num_key_value_heads=1)),
    "MLA ($r=32$, $d_r=8$)": LabMLAttention(config(**sizes)),
}
tab = [
    r"\begin{tabular}{lrrr}\toprule Variant & Parameters & Cached numbers per token and layer & vs.\ MHA\\\midrule"
]
base = variants["MHA ($H_{kv}=8$)"].kv_cache_dims_per_token()
bars = []
for i, (name, m) in enumerate(variants.items()):
    n_par = sum(p.numel() for p in m.parameters())
    n_cache = m.kv_cache_dims_per_token()
    cache = KVCache()
    with torch.no_grad():
        m(torch.randn(1, 10, 128), layer_cache=cache.layer(0))
    assert cache.num_bytes() == 10 * n_cache * 4
    tab.append(
        rf"{name} & {n_par:,} & {n_cache} & {100 * n_cache / base:.1f}\%\\".replace(
            ",", r"\,"
        )
    )
    yy = -0.55 * i
    bars.append(note(3.4, yy, name, "east"))
    bars.append(
        rf"\fill[cK] (3.6,{yy - 0.16:.3f}) rectangle ++({9 * n_cache / base:.3f},0.32);"
    )
    bars.append(note(3.75 + 9 * n_cache / base, yy, str(n_cache), "west"))
tab.append(r"\bottomrule\end{tabular}")
(OUT / "variant_table.tex").write_text("\n".join(tab), encoding="utf-8")
save("cache_bars", bars)

# DeepSeek-V2 sizes quoted from the paper
assert (512 + 64) / (2 * 128) == 2.25 and 2 * 128 * 128 == 32768

# ---------------------------------------------------------------- normalisation
vec = X[1]  # "dog"
mean, var = vec.mean(), vec.var(unbiased=False)
ln = (vec - mean) / torch.sqrt(var + 1e-5)
rms = vec * torch.rsqrt(vec.pow(2).mean() + 1e-6)
with torch.no_grad():
    torch.testing.assert_close(ln, LayerNorm(C)(vec))
    torch.testing.assert_close(ln, torch.nn.LayerNorm(C)(vec))
    torch.testing.assert_close(rms, RMSNorm(C)(vec))
    torch.testing.assert_close(RMSNorm(C)(10 * vec), rms, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(LayerNorm(C)(vec + 5), ln, atol=1e-4, rtol=1e-4)
body = [
    matrix(vec[None], 0, 0, "cX", rows=[r"$x$ (``dog'')"], cw=0.9, digits=2),
    matrix((vec - mean)[None], 0, -1.0, "cQ", rows=[r"$x-\mu$"], cw=0.9, digits=2),
    matrix(ln[None], 0, -1.6, "cO", rows=[r"LayerNorm"], cw=0.9, digits=2),
    matrix(rms[None], 0, -2.6, "cP", rows=[r"RMSNorm"], cw=0.9, digits=2),
    note(
        7.6,
        -0.23,
        rf"$\mu = {float(mean):.3f}$, \; $\sigma^2 = {float(var):.3f}$",
        "west",
    ),
    note(7.6, -1.83, r"mean 0, variance 1", "west", "muted"),
    note(7.6, -2.83, rf"RMS $ = {float(vec.pow(2).mean().sqrt()):.3f}$", "west"),
    note(
        7.6,
        -3.3,
        rf"result: RMS 1, mean ${float(rms.mean()):.2f}$ (not 0)",
        "west",
        "muted",
    ),
]
save("norm_numbers", body)

# ---------------------------------------------------------------- an edge case found while writing
short = RotaryEmbedding(4, 8)
out = short(
    torch.ones(1, 1, 3, 4), offset=7
)  # positions 7, 8, 9 with only 0..7 precomputed
silent = torch.allclose(out[0, 0, 0], out[0, 0, 1]) and torch.allclose(
    out[0, 0, 1], out[0, 0, 2]
)
print("RoPE past max_len silently reuses the last angle:", silent)

# ---------------------------------------------------------------- the MLP, the four models, the code listings
import code_listings
import diagrams
import finetune_figures
import mlp_figures
import model_figures
import quant_figures
import training_figures

mlp_figures.run(X, WORDS)
model_figures.run(WORDS)
training_figures.run()
quant_figures.run()
finetune_figures.run()
diagrams.run()
print(code_listings.write_listings(), "code listings copied from src/")
print("All checks passed. Figures written to", OUT)
