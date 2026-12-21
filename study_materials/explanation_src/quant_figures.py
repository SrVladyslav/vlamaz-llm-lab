"""Numbers and figures of the quantization chapter. Run through compute_numbers.py.

Every value comes from src/quant/quantize.py, and the measured ones from the trained model in
runs/llama. The claims the chapter makes about them are asserted here.
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
from statistics import NormalDist

import torch
from draw import OUT, matrix, note, save
from torch import nn
from training_figures import arrow, cell, label, polyline, write_table

from src.data import TokenData
from src.evaluate import evaluate_loss
from src.model import LabForCausalLM
from src.quant.quantize import (
    QuantLinear,
    dequantize_weight,
    model_size_bytes,
    quantize_model,
    quantize_weight,
)

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/llama/model"
NUMBERS: dict[str, str] = {}  # written as LaTeX macros \qn...


def roundtrip(w: torch.Tensor, bits: int, g: int | None = None):
    q, s = quantize_weight(w, bits, g)
    return q, s, dequantize_weight(q, s, group_size=g)


def rel_error(w: torch.Tensor, bits: int, g: int | None = None) -> float:
    return float((roundtrip(w, bits, g)[2] - w).norm() / w.norm())


def box(x, y, w, h, color, text, sub="") -> list[str]:
    out = [cell(x, y, w, h, color, text, r"\footnotesize", fill=26)]
    if sub:
        out.append(label(x + w / 2, y - h - 0.25, sub, "muted"))
    return out


# ---------------------------------------------------------------- 1. the memory bill
def memory() -> None:
    params = 8.03e9  # Llama 3 8B
    bandwidth = 100e9  # an assumed memory bandwidth, bytes per second
    kinds = [
        ("bf16", 16.0, "cO"),
        ("int8 per row", 8 + 16 / 4096, "cK"),
        ("int4, groups of 32", 4 + 16 / 32, "cQ"),
        ("int4, groups of 128", 4 + 16 / 128, "cV"),
    ]
    body = [
        label(3.4, 0.55, "bits per weight", "muted", "east"),
        label(
            3.6,
            0.55,
            "gigabytes to store, and to read for each new token",
            "muted",
            "west",
        ),
        label(13.3, 0.55, "at most tokens/s", "muted", "west"),
    ]
    for i, (name, bits, color) in enumerate(kinds):
        y = -i * 0.6
        gb = params * bits / 8 / 1e9
        width = 8.6 * bits / 16
        body.append(label(2.4, y, name, "white", "east"))
        body.append(label(3.4, y, f"{bits:.4g}", "muted", "east"))
        body.append(
            rf"\fill[{color}] (3.6,{y - 0.18:.3f}) rectangle ++({width:.3f},0.36);"
        )
        body.append(label(3.75 + width, y, f"{gb:.1f} GB", "white", "west"))
        body.append(label(13.9, y, f"{bandwidth / (gb * 1e9):.0f}", color, "west"))
    save("q_memory", body)


# ---------------------------------------------------------------- 2. scale and round on a line
def number_line() -> None:
    w = torch.tensor([[0.50, -0.20, 0.10, 0.03]])
    q, s, what = roundtrip(w, 4)
    assert q.tolist() == [[7, -3, 1, 0]]
    s = float(s)
    half = 6.6  # cm from 0 to max|w|
    x = lambda v: v / 0.5 * half
    body = [
        label(
            -half,
            1.95,
            "int4: 15 levels, one every $s = 0.50/7 = 0.0714$",
            "cQ",
            "west",
        )
    ]
    body.append(rf"\draw[muted] ({-half - 0.3},0) -- ({half + 0.3},0);")
    for k in range(-7, 8):
        body.append(
            rf"\draw[cQ,line width=1.1pt] ({x(k * s):.3f},0.14) -- ({x(k * s):.3f},-0.14);"
        )
        body.append(
            label(x(k * s), -0.4, str(k).replace("-", "$-$"), "cQ", font=r"\tiny")
        )
    heights = [1.25, 0.75, 1.25, 0.75]
    for value, snapped, color, h in zip(
        w[0].tolist(), what[0].tolist(), ["cO", "cK", "cV", "cS"], heights
    ):
        body.append(rf"\fill[{color}] ({x(value):.3f},{h}) circle (2.2pt);")
        body.append(
            label(x(value), h + 0.27, f"{value:.2f}".replace("-", "$-$"), color)
        )
        body.append(arrow(x(value), h - 0.08, x(snapped), 0.16, color))
    y = -2.1
    body.append(
        label(
            -half,
            y + 0.55,
            "int8: 255 levels on the same range, one every $s = 0.50/127 = 0.0039$",
            "cK",
            "west",
        )
    )
    body.append(rf"\draw[muted] ({-half - 0.3},{y}) -- ({half + 0.3},{y});")
    s8 = 0.5 / 127
    for k in range(-127, 128):
        body.append(
            rf"\draw[cK,line width=0.25pt] ({x(k * s8):.3f},{y + 0.14}) -- ({x(k * s8):.3f},{y - 0.14});"
        )
    body.append(label(-half, y - 0.42, "$-127$", "cK", font=r"\tiny"))
    body.append(label(0, y - 0.42, "0", "cK", font=r"\tiny"))
    body.append(label(half, y - 0.42, "127", "cK", font=r"\tiny"))
    save("q_numberline", body)


# ---------------------------------------------------------------- 3. the same by hand
def worked() -> None:
    W = torch.tensor(
        [
            [0.50, -0.20, 0.10, 0.03],
            [-1.40, 0.72, 0.22, -0.62],
            [0.07, -0.02, 0.05, 0.01],
        ]
    )
    q, s, what = roundtrip(W, 4)
    assert q.tolist() == [[7, -3, 1, 0], [-7, 4, 1, -3], [7, -2, 5, 1]]
    top = W.abs().amax(1, keepdim=True)
    torch.testing.assert_close(s, top / 7)
    steps = W / s
    error = what - W
    assert (error.abs() <= s / 2 + 1e-6).all()
    cw, ch = 0.95, 0.5
    body = [
        matrix(W, 0, 0, "cX", cw=cw, ch=ch, digits=2, title=r"\textbf{1.} weights $W$"),
        arrow(3.95, -0.75, 4.75, -0.75),
        matrix(
            top, 4.9, 0, "cS", cw=1.2, ch=ch, digits=2, title=r"\textbf{2.} $\max|W|$"
        ),
        arrow(6.25, -0.75, 7.05, -0.75),
        label(6.65, -0.5, r"$\div 7$"),
        matrix(
            s, 7.2, 0, "cK", cw=1.2, ch=ch, digits=3, title=r"\textbf{3.} scale $s$"
        ),
    ]
    y = -2.7
    body += [
        matrix(
            steps,
            0,
            y,
            "cQ",
            cw=cw,
            ch=ch,
            digits=1,
            title=r"\textbf{4.} $W/s$ (in steps)",
        ),
        arrow(3.95, y - 0.75, 4.75, y - 0.75),
        label(4.35, y - 0.5, "round"),
        matrix(
            q, 4.9, y, "cO", cw=0.8, ch=ch, digits=0, title=r"\textbf{5.} $q$ (stored)"
        ),
        arrow(8.25, y - 0.75, 9.05, y - 0.75),
        label(8.65, y - 0.5, r"$\times s$"),
        matrix(
            what,
            9.2,
            y,
            "cV",
            cw=cw,
            ch=ch,
            digits=2,
            title=r"\textbf{6.} $\hat W = q\,s$ (used)",
        ),
    ]
    y = -5.4
    body += [
        matrix(error, 0, y, "cO", cw=1.1, ch=ch, digits=3, title=r"error $\hat W - W$"),
        matrix(s / 2, 5.2, y, "cK", cw=1.2, ch=ch, digits=3, title=r"limit $s/2$"),
        note(
            6.8,
            y - 0.75,
            "every error is at most half a step of its own row",
            "west",
            "muted",
        ),
    ]
    save("q_worked", body)

    # the effect on one output: a dot product, before and after
    x = torch.tensor([2.0, 1.0, 1.0, 1.0])
    w = W[0]
    w4 = what[0]
    w8 = roundtrip(W[:1], 8)[2][0]
    rows = []
    for name, v, color in [("float", w, "cX"), ("int8", w8, "cK"), ("int4", w4, "cO")]:
        y_val = float(x @ v)
        terms = " + ".join(
            f"{float(a):.0f}\\cdot {float(b):.3f}".replace("-", "{-}")
            for a, b in zip(x, v)
        )
        rows.append(
            rf"{{\color{{{color}}}\text{{{name}}}}} & y = {terms} = {y_val:.3f}\\[2pt]"
        )
    write_table(
        "q_dot",
        [
            r"\[\begin{array}{ll}",
            *[
                r.replace("cX", "black").replace("cK", "tK").replace("cO", "tO")
                for r in rows
            ],
            r"\end{array}\]",
        ],
    )
    NUMBERS["DotFloat"] = f"{float(x @ w):.3f}"
    NUMBERS["DotEight"] = f"{float(x @ w8):.3f}"
    NUMBERS["DotFour"] = f"{float(x @ w4):.3f}"
    NUMBERS["DotErrFour"] = f"{abs(float(x @ (w4 - w))):.3f}"


# ---------------------------------------------------------------- 4. why the error is small
def error_shape() -> None:
    w = torch.linspace(-1, 1, 1401)[None]
    _, s, what = roundtrip(w, 4)
    s = float(s)
    err = (what - w)[0]
    assert float(err.abs().max()) <= s / 2 + 1e-6
    half, hy = 4.6, 1.3
    body = [label(0, 1.95, r"error $\hat w - w$ for every $w$ in $[-1,1]$, int4", "cO")]
    body.append(rf"\draw[muted] ({-half},0) -- ({half},0);")
    for sign, text in [(1, "$+s/2$"), (-1, "$-s/2$")]:
        body.append(
            rf"\draw[muted,dashed] ({-half},{sign * hy}) -- ({half},{sign * hy});"
        )
        body.append(label(-half - 0.1, sign * hy, text, "muted", "east"))
    pts = [(float(v) * half, float(e) / (s / 2) * hy) for v, e in zip(w[0], err)]
    body.append(polyline(pts, "cO", 0.9))
    body.append(label(-half, -1.65, "$-1$", "muted"))
    body.append(label(half, -1.65, "$1$", "muted"))
    body.append(label(0, -1.65, "$w$", "muted"))
    # its distribution: flat
    ox = 7.0
    body.append(label(ox + 1.1, 1.95, "how often each error occurs", "cK"))
    bins = torch.histc(err, bins=10, min=-s / 2, max=s / 2)
    assert float(bins.min() / bins.max()) > 0.85  # flat, as the model assumes
    for i, n in enumerate(bins.tolist()):
        y0 = -hy + i * (2 * hy / 10)
        body.append(
            rf"\fill[cK] ({ox},{y0 + 0.02:.3f}) rectangle ++({2.2 * n / float(bins.max()):.3f},{2 * hy / 10 - 0.04:.3f});"
        )
    body.append(label(ox + 1.1, -1.65, r"uniform: variance $s^2/12$", "muted"))
    save("q_sawtooth", body)

    # predicted and measured output error, many random neurons
    torch.manual_seed(3)
    n = 128
    W = torch.randn(4000, n) * 0.02
    x = torch.randn(n)
    for bits, name in [(8, "Eight"), (4, "Four")]:
        _, scales, what = roundtrip(W, bits)
        measured = float(((what - W) @ x).pow(2).mean().sqrt())
        predicted = float(scales.pow(2).mean().sqrt()) * float(x.norm()) / math.sqrt(12)
        assert abs(measured / predicted - 1) < 0.1
        signal = float((W @ x).pow(2).mean().sqrt())
        NUMBERS[f"Meas{name}"] = f"{measured:.5f}"
        NUMBERS[f"Pred{name}"] = f"{predicted:.5f}"
        NUMBERS[f"Rel{name}"] = f"{100 * measured / signal:.1f}"


def error_bits(weight: torch.Tensor) -> None:
    errors = {b: rel_error(weight, b) for b in range(2, 9)}
    body = [
        label(5.6, 3.7, "relative weight error, one scale per row (log scale)", "white")
    ]
    low = math.log10(errors[8]) - 0.3
    span = math.log10(errors[2]) - low
    for i, (b, e) in enumerate(errors.items()):
        x = i * 1.65
        h = 3.0 * (math.log10(e) - low) / span
        color = {4: "cO", 8: "cK"}.get(b, "cQ")
        body.append(rf"\fill[{color}] ({x:.3f},0) rectangle ++(1.0,{h:.3f});")
        body.append(label(x + 0.5, h + 0.22, rf"{100 * e:.2g}\%", "white"))
        body.append(label(x + 0.5, -0.28, f"{b} bits", "muted"))
    save("q_bits", body)
    ratios = [errors[b] / errors[b + 1] for b in range(4, 8)]
    assert all(1.8 < r < 2.4 for r in ratios)
    NUMBERS["ErrFourRow"] = f"{100 * errors[4]:.1f}"
    NUMBERS["ErrEightRow"] = f"{100 * errors[8]:.2f}"


# ---------------------------------------------------------------- 5. outliers and groups
def outlier() -> None:
    w = torch.tensor([[0.12, -0.07, 0.05, -0.10, 0.90, 0.06, -0.11, 0.08]])
    cw = 0.95
    body = [
        matrix(
            w,
            0,
            0,
            "cX",
            cw=cw,
            digits=2,
            rows=["$w$"],
            title="one row, with one large weight",
        )
    ]
    errors = []
    for k, (g, name, color) in enumerate(
        [(None, "one scale per row", "cO"), (4, "one scale per 4", "cV")]
    ):
        q, s, what = roundtrip(w, 4, g)
        errors.append(float((what - w)[0, :4].abs().mean()))
        y = -1.1 - k * 2.4
        body += [
            label(0, y + 0.28, name, color, "west", r"\footnotesize"),
            matrix(q, 0, y, color, cw=cw, digits=0, rows=["$q$"]),
            matrix(
                what, 0, y - 0.5, color, cw=cw, digits=2, rows=[r"$\hat w$"], vmax=0.9
            ),
            matrix(
                (what - w).abs(),
                0,
                y - 1.0,
                "cS",
                cw=cw,
                digits=3,
                rows=["$|$error$|$"],
                vmax=0.07,
            ),
        ]
        n = s.shape[1]
        for j, sc in enumerate(s[0].tolist()):
            width = 8 * cw / n
            body.append(
                label(
                    8 * cw + 0.2,
                    y - 0.23 - j * 0.5,
                    rf"$s_{{{j + 1}}} = {sc:.4f}$",
                    color,
                    "west",
                )
            )
            body.append(
                rf"\draw[white,line width=1.2pt] ({j * width:.3f},{y}) rectangle ++({width:.3f},-0.46);"
            )
    assert errors[1] < errors[0] / 3
    save("q_outlier", body)
    NUMBERS["OutRow"] = f"{errors[0]:.3f}"
    NUMBERS["OutGroup"] = f"{errors[1]:.3f}"


def padding() -> None:
    w = torch.tensor([[0.3, -0.9, 0.5, 0.2, -0.1, 0.4, 0.2, -0.3, 0.6, -0.2]])
    g = 4
    q, s, _ = roundtrip(w, 4, g)
    assert s.shape == (1, 3) and q.shape == w.shape
    cw, body = 0.95, []
    body.append(
        label(
            0,
            0.35,
            "10 inputs, groups of 4: the row does not divide",
            "white",
            "west",
            r"\footnotesize",
        )
    )
    colors = ["cQ", "cK", "cV"]
    for i in range(12):
        x = i * cw + (i // g) * 0.25
        pad = i >= w.shape[1]
        text = "0" if pad else f"{float(w[0, i]):.1f}".replace("-", "$-$")
        body.append(
            cell(
                x,
                0,
                cw,
                0.55,
                "muted" if pad else colors[i // g],
                text,
                fill=10 if pad else 28,
                tcol="muted" if pad else "white",
            )
        )
        if not pad:
            body.append(
                cell(
                    x,
                    -1.9,
                    cw,
                    0.55,
                    colors[i // g],
                    f"{int(q[0, i])}".replace("-", "$-$"),
                )
            )
    for j in range(3):
        x = j * (g * cw + 0.25) + g * cw / 2
        body.append(arrow(x, -0.62, x, -0.95, colors[j]))
        body.append(
            label(x, -1.2, rf"$s_{{{j + 1}}} = {float(s[0, j]):.3f}$", colors[j])
        )
        body.append(arrow(x, -1.45, x, -1.82, colors[j]))
    body.append(label(12 * cw + 0.6, -0.28, r"\texttt{F.pad}", "muted", "west"))
    body.append(label(12 * cw + 0.6, -2.17, "padding dropped", "muted", "west"))
    save("q_padding", body)


# ---------------------------------------------------------------- 6. two int4 in one byte
def packing() -> None:
    a, b = -3, 5
    byte = ((a & 0xF) << 4) | (b & 0xF)
    bits = f"{byte:08b}"
    assert bits == "11010101"
    unpack = lambda nib: nib - 16 if nib >= 8 else nib
    assert (unpack(byte >> 4), unpack(byte & 0xF)) == (a, b)
    body = [
        cell(0.3, 2.0, 2.6, 0.6, "cQ", "$q_1 = -3$", r"\footnotesize", fill=26),
        cell(3.5, 2.0, 2.6, 0.6, "cK", "$q_2 = 5$", r"\footnotesize", fill=26),
        arrow(1.6, 1.35, 1.6, 0.12, "cQ"),
        arrow(4.8, 1.35, 4.8, 0.12, "cK"),
    ]
    for i, bit in enumerate(bits):
        x = i * 0.8
        body.append(
            cell(
                x, 0, 0.8, 0.65, "cQ" if i < 4 else "cK", bit, r"\footnotesize", fill=30
            )
        )
    body.append(label(1.6, -0.95, r"high 4 bits: $-3$", "cQ"))
    body.append(label(4.8, -0.95, "low 4 bits: $5$", "cK"))
    body.append(
        label(7.0, -0.32, rf"one byte: {byte}", "white", "west", r"\footnotesize")
    )
    save("q_packing", body)


# ---------------------------------------------------------------- 7. the module and the tree walk
def forward_flow() -> None:
    body = []
    body += box(0, 0, 2.6, 0.8, "cO", r"\texttt{qweight}", "int8, (out, in)")
    body += box(0, -1.6, 2.6, 0.8, "cK", r"\texttt{scales}", "fp16, (out, groups)")
    body += box(4.4, -0.8, 3.0, 0.8, "cV", r"$\hat W = q\cdot s$", "temporary, float")
    body += box(9.4, -0.8, 2.6, 0.8, "cQ", r"\texttt{F.linear}", r"$x\hat W^{\top}+b$")
    body += box(9.4, 0.9, 2.6, 0.7, "cX", "$x$ (float)")
    body += box(13.6, -0.8, 1.6, 0.8, "cS", "$y$", "float")
    body += [
        arrow(2.7, -0.4, 4.3, -1.05),
        arrow(2.7, -2.0, 4.3, -1.35),
        arrow(7.5, -1.2, 9.3, -1.2),
        arrow(10.7, 0.1, 10.7, -0.72),
        arrow(12.1, -1.2, 13.5, -1.2),
        label(1.3, 0.35, "stored", "muted"),
        label(5.9, 0.0, r"\texttt{dequantize\_weight}", "cV"),
    ]
    save("q_forward", body)


def layer_table(model: LabForCausalLM) -> None:
    rows = [
        r"\begin{tabular}{lrrrr}\toprule",
        r"Layer (block 0) & shape & groups of 128 & fp32 bytes & int4 bytes\\\midrule",
    ]
    for name, m in model.named_modules():
        if not isinstance(m, nn.Linear) or not (
            name.startswith("model.layers.0.") or name == "lm_head"
        ):
            continue
        out_f, in_f = m.weight.shape
        fp32 = 4 * out_f * in_f
        shown = name.replace("model.layers.0.", "")
        if name == "lm_head":
            rows.append(
                rf"\midrule \code{{{shown}}} & ${out_f}\times{in_f}$ & \multicolumn{{3}}{{l}}{{skipped: tied to the embeddings}}\\"
            )
            continue
        _, s, _ = roundtrip(m.weight.detach(), 4, 128)
        packed = out_f * in_f // 2 + 2 * s.numel()
        rows.append(
            rf"\code{{{shown}}} & ${out_f}\times{in_f}$ & {s.shape[1]} & {fp32:,} & {packed:,}\\".replace(
                ",", r"\,"
            )
        )
    rows.append(r"\bottomrule\end{tabular}")
    write_table("q_layers", rows)


# ---------------------------------------------------------------- 8. non-uniform levels (NF4 idea)
def nf4_idea(weight: torch.Tensor) -> None:
    norm = (
        weight / weight.abs().amax(1, keepdim=True)
    ).flatten()  # each row in [-1, 1]
    uniform = torch.arange(-7, 8) / 7.0
    dist = NormalDist()
    quant = torch.tensor([dist.inv_cdf((i + 0.5) / 16) for i in range(16)])
    quant = quant / quant.abs().max()

    def error(levels: torch.Tensor) -> float:
        nearest = levels[(norm[:, None] - levels[None]).abs().argmin(1)]
        return float((nearest - norm).norm() / norm.norm())

    half, hy = 7.0, 2.0
    hist = torch.histc(norm, bins=80, min=-1, max=1)
    body = [
        label(
            0,
            hy + 0.55,
            r"weights of one layer of the trained model, each row divided by its $\max|w|$",
            "white",
        )
    ]
    for i, n in enumerate(hist.tolist()):
        x = -half + i * (2 * half / 80)
        body.append(
            rf"\fill[cX] ({x:.3f},0) rectangle ++({2 * half / 80 - 0.02:.3f},{hy * n / float(hist.max()):.3f});"
        )
    for k, (levels, name, color) in enumerate(
        [(uniform, "int4: equal steps", "cO"), (quant, "normal quantiles", "cV")]
    ):
        y = -0.55 - k * 0.95
        body.append(rf"\draw[muted] ({-half},{y}) -- ({half},{y});")
        for v in levels.tolist():
            body.append(
                rf"\draw[{color},line width=1.8pt] ({v * half:.3f},{y + 0.2}) -- ({v * half:.3f},{y - 0.2});"
            )
        body.append(label(half + 0.2, y, name, color, "west"))
    save("q_nf4", body)
    NUMBERS["NfUniform"] = f"{100 * error(uniform):.1f}"
    NUMBERS["NfQuantile"] = f"{100 * error(quant):.1f}"
    NUMBERS["NfWinner"] = "smaller" if error(quant) < error(uniform) else "larger"


# ---------------------------------------------------------------- 9. measured on the trained model
CONFIGS = [
    ("float (fp32)", "Float", None, None),
    ("int8, per row", "Eight", 8, None),
    ("int4, per row", "Row", 4, None),
    ("int4, groups of 128", "Gbig", 4, 128),
    ("int4, groups of 32", "Gmid", 4, 32),
    ("int4, groups of 8", "Gsmall", 4, 8),
    ("3 bits, groups of 32", "Three", 3, 32),
    ("2 bits, groups of 32", "Two", 2, 32),
]


def measure() -> None:
    data = TokenData(ROOT / "data", "shakespeare_char")
    base = LabForCausalLM.from_pretrained(RUN).eval()
    block = base.config.max_position_embeddings
    batches = data.fixed_val_batches(50, 32, block, seed=1234)
    weights = {
        n: m.weight.detach().clone()
        for n, m in base.named_modules()
        if isinstance(m, nn.Linear) and n != "lm_head"
    }
    total_norm = math.sqrt(sum(float(w.pow(2).sum()) for w in weights.values()))
    results = {}
    for name, key, bits, g in CONFIGS:
        model = LabForCausalLM.from_pretrained(RUN).eval()
        err = 0.0
        if bits:
            quantize_model(model, bits, g)
            for n, m in model.named_modules():
                if isinstance(m, QuantLinear):
                    what = dequantize_weight(
                        m.qweight, m.scales, group_size=m.group_size
                    )
                    err += float((what - weights[n]).pow(2).sum())
            assert set(weights) == {
                n for n, m in model.named_modules() if isinstance(m, QuantLinear)
            }
        loss = evaluate_loss(model, batches, "cpu", contextlib.nullcontext(), 1.0)[
            "val_loss"
        ]
        results[key] = (
            name,
            model_size_bytes(model),
            math.sqrt(err) / total_norm,
            loss,
        )

    base_size, base_loss = results["Float"][1], results["Float"][3]
    loss = {k: v[3] for k, v in results.items()}
    err = {k: v[2] for k, v in results.items()}
    # the claims of the chapter
    assert abs(loss["Eight"] - base_loss) < 0.002
    assert all(
        0 < loss[k] - base_loss < 0.02 for k in ("Row", "Gbig", "Gmid", "Gsmall")
    )
    assert err["Gsmall"] < err["Gmid"] < err["Gbig"] <= err["Row"] + 1e-9
    assert loss["Two"] - base_loss > 0.2

    rows = [
        r"\begin{tabular}{lrrrrr}\toprule",
        r"Weights & model (KB) & smaller by & weight error & val loss & change\\\midrule",
    ]
    for key, (name, size, e, value) in results.items():
        change = "--" if key == "Float" else f"${value - base_loss:+.4f}$"
        rows.append(
            rf"{name} & {size / 1e3:.0f} & {base_size / size:.1f}$\times$ & "
            rf"{100 * e:.2f}\% & {value:.4f} & {change}\\"
        )
        NUMBERS[f"Loss{key}"] = f"{value:.4f}"
    rows.append(r"\bottomrule\end{tabular}")
    write_table("q_measured", rows)

    # loss against size
    wx, hy = 10.0, 3.4
    top = loss["Three"] + 0.008
    bottom = base_loss - 0.004
    px = lambda size: wx * size / base_size
    py = lambda v: hy * (min(v, top) - bottom) / (top - bottom)
    body = [
        rf"\draw[muted!70] (0,0) -- ({wx + 0.4},0) (0,0) -- (0,{hy + 0.5});",
        label(wx + 0.4, -0.8, "model size", "muted", "east"),
        label(0, hy + 0.75, "validation loss", "muted", "west"),
        rf"\draw[muted,dashed] (0,{py(base_loss):.3f}) -- ({wx + 0.4},{py(base_loss):.3f});",
    ]
    marks = {
        "Float": ("cX", "float", (0, 0.3)),
        "Eight": ("cK", "int8", (0, 0.3)),
        "Gsmall": ("cV", "int4 g8", (0.45, 0.25)),
        "Row": ("cO", "int4 row", (0.05, 0.75)),
        "Gmid": ("cQ", "int4 g32", (0.55, 0.35)),
        "Three": ("cS", "3 bits", (-0.2, 0.3)),
        "Two": ("muted", "2 bits (off scale)", (0.2, 0.3)),
    }
    for key, (color, text, (dx, dy)) in marks.items():
        x, y = px(results[key][1]), py(loss[key])
        body.append(rf"\fill[{color}] ({x:.3f},{y:.3f}) circle (2.6pt);")
        body.append(label(x + dx, y + dy, f"{text}", color))
    for key in ("Float", "Eight", "Row"):
        size = results[key][1]
        body.append(
            label(
                px(size),
                -0.4 if key != "Row" else -0.8,
                f"{size / 1e3:.0f} KB",
                "muted",
            )
        )
    for v in (base_loss, loss["Three"]):
        body.append(label(-0.1, py(v), f"{v:.3f}", "muted", "east"))
    save("q_tradeoff", body)


# ---------------------------------------------------------------- run
def run() -> None:
    trained = LabForCausalLM.from_pretrained(RUN).eval()
    weight = trained.model.layers[0].mlp.gate_proj.weight.detach()
    memory()
    number_line()
    worked()
    error_shape()
    error_bits(weight)
    outlier()
    padding()
    packing()
    forward_flow()
    layer_table(trained)
    nf4_idea(weight)
    measure()
    (OUT / "quant_numbers.tex").write_text(
        "% Generated by quant_figures.py. Do not edit.\n"
        + "\n".join(
            rf"\newcommand{{\qn{k}}}{{{v}}}" for k, v in sorted(NUMBERS.items())
        )
        + "\n",
        encoding="utf-8",
    )
