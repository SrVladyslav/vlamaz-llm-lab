"""Numbers and figures of the chapters on training, generation and experiments.

Run through compute_numbers.py. Every claim is checked against the code in src/: the data windows come
from TokenData, the loss from LabForCausalLM and evaluate_loss, the learning rate from the lr_at in
src/train.py, and the generation loop is instrumented, not re-implemented.
"""

from __future__ import annotations

import ast
import contextlib
import gc
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from draw import OUT, save
from model_figures import IDS, VOCAB, build, spaced, trace

from src.compare import fmt
from src.config import ModelConfig, load_config
from src.data import TokenData
from src.evaluate import evaluate_loss
from src.model import LabForCausalLM

ROOT = Path(__file__).resolve().parents[2]
NUMBERS: dict[str, str] = {}  # name -> text, written as LaTeX macros at the end


# ---------------------------------------------------------------- small helpers
def load_function(path: str, name: str):
    """Compiles one function out of a source file without importing the file (train.py's imports
    only work when it is run as a script)."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    namespace = {"math": math}
    exec(compile(ast.Module([node], []), path, "exec"), namespace)  # noqa: S102 - our own source
    return namespace[name]


def cell(x, y, w, h, color, text="", font=r"\scriptsize", fill=22, tcol="white") -> str:
    out = rf"\fill[{color}!{fill}!panelbg] ({x:.3f},{y:.3f}) rectangle ++({w:.3f},{-h:.3f});"
    out += rf"\draw[{color},line width=0.5pt] ({x:.3f},{y:.3f}) rectangle ++({w:.3f},{-h:.3f});"
    if text:
        out += rf"\node[font={font},text={tcol}] at ({x + w / 2:.3f},{y - h / 2:.3f}) {{{text}}};"
    return out


def arrow(x0, y0, x1, y1, color="muted", width=0.9) -> str:
    return (
        rf"\draw[-{{Stealth[length=2mm]}},{color},line width={width}pt] "
        rf"({x0:.3f},{y0:.3f}) -- ({x1:.3f},{y1:.3f});"
    )


def label(x, y, text, color="muted", anchor="center", font=r"\scriptsize") -> str:
    return rf"\node[anchor={anchor},font={font},text={color}] at ({x:.3f},{y:.3f}) {{{text}}};"


def polyline(points, color, width=1.4) -> str:
    return (
        rf"\draw[{color},line width={width}pt] "
        + " -- ".join(f"({x:.3f},{y:.3f})" for x, y in points)
        + ";"
    )


def tex_sci(v: float, digits: int = 2) -> str:
    mant, exp = f"{v:.{digits}e}".split("e")
    return rf"{mant}\times10^{{{int(exp)}}}"


def mil(v: float) -> str:
    return rf"{v / 1e6:.2f}\,\mathrm{{M}}"


def write_table(name: str, rows: list[str]) -> None:
    (OUT / f"{name}.tex").write_text("\n".join(rows), encoding="utf-8")


def default_model(vocab: int, **kw) -> LabForCausalLM:
    """A model with the repository's own initialisation (no toy weights)."""
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=vocab,
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=2,
        max_position_embeddings=128,
        attn_implementation="eager",
        **kw,
    )
    return LabForCausalLM(cfg).eval()


# ---------------------------------------------------------------- 1. a batch of windows
def windows() -> None:
    n_stream, block, batch = 20, 5, 3
    g = torch.Generator().manual_seed(0)
    stream = torch.randint(0, len(VOCAB), (n_stream,), generator=g)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "toy"
        folder.mkdir()
        np.array(stream, dtype=np.uint16).tofile(folder / "train.bin")
        (folder / "meta.json").write_text(json.dumps({"vocab_size": len(VOCAB)}))
        data = TokenData(tmp, "toy")
        got = data.get_batch("train", batch, block, torch.Generator().manual_seed(7))
        del data
        gc.collect()  # Windows cannot delete a folder while a memmap is open
    starts = torch.randint(
        n_stream - block, (batch,), generator=torch.Generator().manual_seed(7)
    ).tolist()
    for row, s in zip(got, starts):
        assert torch.equal(row, stream[s : s + block])

    cw = 0.74
    colors = ["cQ", "cK", "cV"]
    body = [
        label(
            0,
            0.5,
            "the token stream (one long array on disk)",
            "white",
            "west",
            r"\footnotesize",
        )
    ]
    for i, t in enumerate(stream.tolist()):
        body.append(cell(i * cw, 0, cw, 0.42, "cX", VOCAB[t], r"\tiny", fill=14))
        body.append(label(i * cw + cw / 2, 0.14, str(i), "muted", font=r"\tiny"))
    for k, s in enumerate(starts):
        y = -0.95 - k * 0.62
        body.append(
            rf"\draw[{colors[k]},line width=1.4pt] ({s * cw:.3f},0.02) rectangle ++({block * cw:.3f},-0.44);"
        )
        body.append(
            arrow(
                s * cw + block * cw / 2,
                -0.42,
                s * cw + block * cw / 2,
                y + 0.2,
                colors[k],
                0.7,
            )
        )
        for j in range(block):
            body.append(
                cell(
                    (s + j) * cw,
                    y,
                    cw,
                    0.42,
                    colors[k],
                    VOCAB[int(stream[s + j])],
                    r"\tiny",
                    fill=30,
                )
            )
        body.append(label(-0.1, y - 0.21, f"start {s}", colors[k], "east"))
    # the batch that train.py receives
    y0 = -3.4
    body.append(
        label(
            0,
            y0 + 0.5,
            rf"\texttt{{get\_batch}} returns a $({batch}\times{block})$ matrix of token ids",
            "white",
            "west",
            r"\footnotesize",
        )
    )
    for k, row in enumerate(got.tolist()):
        for j, t in enumerate(row):
            body.append(
                cell(
                    j * 1.0,
                    y0 - k * 0.5,
                    1.0,
                    0.46,
                    colors[k],
                    VOCAB[t],
                    r"\scriptsize",
                    fill=30,
                )
            )
    body.append(
        label(
            5.6,
            y0 - 0.7,
            r"the same matrix is used as \texttt{input\_ids} and as \texttt{labels}",
            "muted",
            "west",
        )
    )
    body.append(
        label(
            5.6, y0 - 1.1, "the shift by one happens inside the model", "muted", "west"
        )
    )
    save("tr_windows", body)
    NUMBERS["winStarts"] = ", ".join(map(str, starts))


# ---------------------------------------------------------------- 2. the shift and the loss
def shift_and_loss() -> None:
    vocab = len(VOCAB)
    model = default_model(vocab)
    ids = IDS[:, :5]
    with torch.no_grad():
        out = model(ids, labels=ids)
        logits = out.logits[0]
    logp = F.log_softmax(logits.float(), -1)
    p_true = [float(logp[t, int(ids[0, t + 1])].exp()) for t in range(4)]
    nll = [-math.log(p) for p in p_true]
    mean = sum(nll) / 4
    assert (
        abs(mean - out.loss.item()) < 1e-5
    )  # the loss is the mean of these four numbers
    assert (
        abs(out.loss.item() - math.log(vocab)) < 0.05
    )  # an untrained model is close to uniform

    cw = 2.2
    body = [label(-0.2, 0.0, "model sees", "cX", "east", r"\footnotesize")]
    body.append(label(-0.2, -1.5, "must predict", "cO", "east", r"\footnotesize"))
    body.append(
        label(-0.2, -2.5, r"$p(\text{true next})$", "cK", "east", r"\footnotesize")
    )
    body.append(label(-0.2, -3.3, r"$-\ln p$", "cS", "east", r"\footnotesize"))
    for t in range(5):
        body.append(
            cell(
                t * cw,
                0.25,
                cw - 0.1,
                0.5,
                "cX",
                VOCAB[int(ids[0, t])],
                r"\footnotesize",
                fill=30,
            )
        )
        body.append(
            label(
                t * cw + cw / 2 - 0.05,
                0.6 + 0.1,
                f"position {t}",
                "muted",
                font=r"\tiny",
            )
        )
    for t in range(4):
        x = t * cw + cw / 2 - 0.05
        body.append(arrow(x, -0.3, x, -1.0, "muted", 0.7))
        body.append(label(x + 0.55, -0.65, r"\tiny causal", "muted"))
        body.append(
            cell(
                t * cw,
                -1.2,
                cw - 0.1,
                0.5,
                "cO",
                VOCAB[int(ids[0, t + 1])],
                r"\footnotesize",
                fill=30,
            )
        )
        body.append(label(x, -2.5, f"{p_true[t]:.3f}", "white", font=r"\footnotesize"))
        body.append(label(x, -3.3, f"{nll[t]:.3f}", "white", font=r"\footnotesize"))
    body.append(
        cell(
            4 * cw,
            -1.2,
            cw - 0.1,
            0.5,
            "maskfill",
            "no target",
            r"\scriptsize",
            fill=100,
            tcol="muted",
        )
    )
    body.append(
        rf"\draw[cS,line width=0.8pt] (-0.1,-3.8) -- ({4 * cw - 0.2:.3f},-3.8);"
    )
    body.append(
        label(
            2 * cw - 0.1,
            -4.25,
            rf"loss $=\frac14\,(\ldots)={mean:.3f}$, and $\ln {vocab}={math.log(vocab):.3f}$",
            "cS",
            font=r"\footnotesize",
        )
    )
    save("tr_shift", body)
    NUMBERS["lossVocab"] = str(vocab)
    NUMBERS["lossLnV"] = f"{math.log(vocab):.3f}"
    NUMBERS["lossMean"] = f"{mean:.3f}"

    # the sanity check of the README: V = 65
    big = default_model(65)
    x = torch.randint(0, 65, (4, 16), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        initial = big(x, labels=x).loss.item()
    assert abs(initial - math.log(65)) < 0.05
    NUMBERS["lossInit"] = f"{initial:.2f}"
    NUMBERS["lossLnSixtyFive"] = f"{math.log(65):.2f}"


# ---------------------------------------------------------------- 3. loss, perplexity, bits per byte
def loss_units() -> None:
    model = default_model(65)
    g = torch.Generator().manual_seed(2)
    batches = [torch.randint(0, 65, (4, 16), generator=g) for _ in range(3)]
    rows = [
        r"\begin{tabular}{lccc}\toprule & \code{val_loss} & \code{val_ppl} & \code{val_bpb}\\",
        r"Unit & nats per token & ``choices per token'' & bits per byte\\\midrule",
    ]
    results = {}
    for name, b in (
        ("1 byte per token (characters)", 1.0),
        ("4 bytes per token (a subword vocabulary)", 4.0),
    ):
        m = evaluate_loss(model, batches, "cpu", contextlib.nullcontext(), b)
        results[b] = m
        assert abs(m["val_ppl"] - math.exp(m["val_loss"])) < 1e-6
        assert abs(m["val_bpb"] - m["val_loss"] / math.log(2) / b) < 1e-9
        rows.append(
            rf"{name} & {m['val_loss']:.3f} & {m['val_ppl']:.1f} & {m['val_bpb']:.3f}\\"
        )
    rows.append(r"\bottomrule\end{tabular}")
    write_table("tr_loss_units", rows)
    assert abs(results[1.0]["val_bpb"] / results[4.0]["val_bpb"] - 4.0) < 1e-9
    NUMBERS["unitsLoss"] = f"{results[1.0]['val_loss']:.3f}"
    NUMBERS["unitsPpl"] = f"{results[1.0]['val_ppl']:.1f}"


# ---------------------------------------------------------------- 4. the learning-rate schedule
def schedule() -> None:
    lr_at = load_function("src/train.py", "lr_at")
    cfg = load_config(ROOT / "configs/experiments/tinystories_llama.yaml")
    tc = cfg.train
    peak, floor, W, M = tc.lr, tc.min_lr, tc.warmup_iters, tc.max_iters
    # the formulas of the docstring, computed independently of lr_at
    assert lr_at(0, tc) == peak * 1 / W
    assert abs(lr_at(W - 1, tc) - peak) < 1e-12
    assert abs(lr_at(W, tc) - peak) < 1e-12
    mid = W + (M - W) // 2
    assert abs(lr_at(mid, tc) - (floor + 0.5 * (peak - floor))) < 1e-12
    assert abs(lr_at(M, tc) - floor) < 1e-12
    assert lr_at(M + 500, tc) == lr_at(M, tc)  # past the end it stays at the floor

    ox, oy, wx, hy = 0.0, 0.0, 12.0, 3.6
    sx, sy = wx / M, hy / peak
    steps = sorted(set(range(0, W + 1, 5)) | set(range(0, M + 1, 50)))
    pts = [(ox + it * sx, oy + lr_at(it, tc) * sy) for it in steps]
    body = [
        rf"\draw[muted!70] ({ox},{oy}) -- ({ox + wx + 0.2},{oy}) ({ox},{oy}) -- ({ox},{oy + hy + 0.3});",
        label(ox + wx, oy - 0.45, "optimizer step", "muted", "east"),
        label(ox, oy + hy + 0.55, "learning rate", "muted", "west"),
    ]
    for it in (0, 2000, 4000, 6000, 8000, 10000):
        body.append(
            label(
                ox + it * sx,
                oy - 0.25,
                f"{it:,}".replace(",", r"\,"),
                "muted",
                font=r"\tiny",
            )
        )
    for v in (floor, peak):
        body.append(
            rf"\draw[muted!35,dashed] ({ox},{oy + v * sy:.3f}) -- ({ox + wx},{oy + v * sy:.3f});"
        )
        body.append(
            label(
                ox - 0.1, oy + v * sy, rf"${tex_sci(v, 0)}$", "muted", "east", r"\tiny"
            )
        )
    body.append(polyline(pts, "cQ", 1.8))
    marks = [
        (0, "cO", "step 0"),
        (W - 1, "cK", "end of warm-up"),
        (mid, "cV", "half-way"),
        (M, "cS", "last step"),
    ]
    for it, c, text in marks:
        x, y = ox + it * sx, oy + lr_at(it, tc) * sy
        body.append(rf"\fill[{c}] ({x:.3f},{y:.3f}) circle (0.09);")
    body.append(label(ox + 0.1, oy + 0.55, r"step 0", "cO", "west", r"\tiny"))
    body.append(
        label(
            ox + W * sx + 0.15,
            oy + hy + 0.12,
            f"warm-up ends at step {W}",
            "cK",
            "west",
            r"\tiny",
        )
    )
    body.append(
        label(
            ox + mid * sx,
            oy + lr_at(mid, tc) * sy + 0.4,
            "half-way",
            "cV",
            font=r"\tiny",
        )
    )
    body.append(label(ox + M * sx, oy + 0.5, "last step", "cS", "east", r"\tiny"))
    save("tr_lr", body)

    cos_half = 0.5 * (1 + math.cos(math.pi * 0.5))
    assert abs(cos_half - 0.5) < 1e-12
    NUMBERS.update(
        lrPeak=tex_sci(peak, 0),
        lrFloor=tex_sci(floor, 0),
        lrWarm=str(W),
        lrMax=f"{M:,}".replace(",", r"\,"),
        lrZero=tex_sci(lr_at(0, tc), 2),
        lrEndWarm=tex_sci(lr_at(W - 1, tc), 2),
        lrMid=tex_sci(lr_at(mid, tc), 2),
        lrMidStep=f"{mid:,}".replace(",", r"\,"),
        lrLast=tex_sci(lr_at(M, tc), 2),
    )


# ---------------------------------------------------------------- 5. gradient accumulation
def accumulation() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=16,
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=2,
        max_position_embeddings=16,
        attn_implementation="eager",
    )
    model = LabForCausalLM(cfg)
    x = torch.randint(0, 16, (8, 16), generator=torch.Generator().manual_seed(3))

    def grads(chunks: int) -> list[torch.Tensor]:
        model.zero_grad(set_to_none=True)
        for part in x.chunk(chunks):
            (model(part, labels=part).loss / chunks).backward()  # the line of train.py
        return [p.grad.clone() for p in model.parameters()]

    whole, split = grads(1), grads(2)
    diff = max(float((a - b).abs().max()) for a, b in zip(whole, split))
    assert diff < 1e-6

    cfg = load_config(ROOT / "configs/experiments/tinystories_llama.yaml")
    tc, mc = cfg.train, cfg.model
    per_step = tc.batch_size * tc.grad_accum * mc.max_position_embeddings
    assert per_step == 16384 and tc.max_iters * per_step == 163_840_000

    body = []
    for k in range(tc.grad_accum):
        x0 = k * 6.4
        body.append(
            cell(
                x0,
                0,
                5.6,
                0.7,
                "cQ",
                rf"micro-batch {k + 1}: {tc.batch_size} $\times$ {mc.max_position_embeddings} tokens",
                r"\scriptsize",
                fill=25,
            )
        )
        body.append(arrow(x0 + 2.8, -0.7, x0 + 2.8, -1.3))
        body.append(
            cell(
                x0,
                -1.3,
                5.6,
                0.7,
                "cO",
                rf"loss$_{k + 1}$ $/$ {tc.grad_accum}",
                r"\scriptsize",
                fill=25,
            )
        )
        body.append(arrow(x0 + 2.8, -2.0, x0 + 2.8, -2.6))
        body.append(
            cell(
                x0,
                -2.6,
                5.6,
                0.7,
                "cV",
                r"\texttt{.backward()} \emph{adds} to \texttt{.grad}",
                r"\scriptsize",
                fill=25,
            )
        )
        body.append(arrow(x0 + 2.8, -3.3, 4.2 + 3.4 * k, -4.0))
    body.append(
        cell(
            2.8,
            -4.0,
            6.8,
            0.8,
            "cK",
            r"one \texttt{opt.step()}: the update of one big batch",
            r"\scriptsize",
            fill=25,
        )
    )
    body.append(
        label(
            6.2,
            -4.35 - 0.75,
            rf"{tc.batch_size * tc.grad_accum} windows $\times$ {mc.max_position_embeddings} tokens $=$ {spaced(per_step)} tokens per step",
            "white",
            font=r"\footnotesize",
        )
    )
    save("tr_accum", body)
    NUMBERS.update(
        accumDiff=tex_sci(diff, 1) if diff > 0 else "0",
        accumTokens=spaced(per_step),
        accumTotal=spaced(tc.max_iters * per_step),
        accumBatch=str(tc.batch_size),
        accumSteps=str(tc.grad_accum),
        accumCtx=str(mc.max_position_embeddings),
    )


# ---------------------------------------------------------------- 6. which tensors are decayed
def optimizer_groups() -> None:
    cfg = load_config(ROOT / "configs/presets/llama.yaml")
    cfg.model.vocab_size = 65
    model = LabForCausalLM(cfg.model)
    opt = model.configure_optimizer(0.1, 1e-3, (0.9, 0.95), "cpu")
    assert [g["weight_decay"] for g in opt.param_groups] == [0.1, 0.0]
    decayed, plain = opt.param_groups
    n_d, n_p = (
        sum(p.numel() for p in decayed["params"]),
        sum(p.numel() for p in plain["params"]),
    )
    assert n_d + n_p == model.num_parameters()
    assert all(p.dim() >= 2 for p in decayed["params"]) and all(
        p.dim() < 2 for p in plain["params"]
    )
    rows = [
        r"\begin{tabular}{lrrr}\toprule Group & tensors & parameters & share\\\midrule",
        rf"matrices (\code{{dim >= 2}}), decay 0.1 & {len(decayed['params'])} & {spaced(n_d)} & {100 * n_d / (n_d + n_p):.2f}\%\\",
        rf"gains and biases (\code{{dim < 2}}), decay 0 & {len(plain['params'])} & {spaced(n_p)} & {100 * n_p / (n_d + n_p):.2f}\%\\",
        r"\bottomrule\end{tabular}",
    ]
    write_table("tr_groups", rows)


# ---------------------------------------------------------------- 7. FLOPs and MFU
def compute_cost() -> None:
    cfg = load_config(ROOT / "configs/experiments/tinystories_llama.yaml")
    cfg.model.vocab_size = 50257  # the GPT-2 tokenizer of TinyStories
    mc, tc = cfg.model, cfg.train
    model = LabForCausalLM(mc)
    n_total, n_ne = (
        model.num_parameters(),
        model.num_parameters(exclude_embeddings=True),
    )
    n_used = model.num_active_parameters() - model.model.embed_tokens.weight.numel()
    L, Cc, Tt = mc.num_hidden_layers, mc.hidden_size, mc.max_position_embeddings
    weights, attention = 6 * n_used, 12 * L * Cc * Tt
    flops = model.flops_per_token()
    assert flops == weights + attention
    # the output head multiplies a (C,) vector by a (V, C) matrix: 2VC forward, 6VC with the backward
    head = 6 * mc.vocab_size * Cc
    per_step = tc.batch_size * tc.grad_accum * Tt
    total = flops * tc.max_iters * per_step
    peak = tc.gpu_peak_tflops * 1e12
    tok_s_30 = 0.30 * peak / flops
    NUMBERS.update(
        tsTotalParams=mil(n_total),
        tsNonEmbParams=mil(n_ne),
        tsNUsed=spaced(n_used),
        tsLayers=str(L),
        tsHidden=str(Cc),
        tsCtx=str(Tt),
        tsWeightsFlops=mil(weights),
        tsAttnFlops=mil(attention),
        tsFlops=mil(flops),
        tsTotalFlops=tex_sci(total, 2),
        tsPeak=f"{tc.gpu_peak_tflops:g}",
        tsMinSeconds=f"{total / peak:.0f}",
        tsTokThirty=spaced(round(tok_s_30, -2)),
        tsKvBytes=spaced(model.kv_cache_bytes_per_token()),
        tsSecondsThirty=spaced(round(total / (0.30 * peak))),
        tsTokPerParam=f"{tc.max_iters * per_step / n_ne:.1f}",
        tsEmbParams=spaced(n_total - n_ne),
        tsHeadFlops=mil(head),
        tsFlopsWithHead=mil(flops + head),
        tsHeadRatio=f"{(flops + head) / flops:.2f}",
    )


# ---------------------------------------------------------------- 8. weight-init scale
def init_scale() -> None:
    for layers in (2, 4, 12):
        cfg = ModelConfig(
            vocab_size=64,
            hidden_size=128,
            num_attention_heads=4,
            num_hidden_layers=layers,
            max_position_embeddings=16,
            mlp_type="gated",
            hidden_act="silu",
        )
        torch.manual_seed(layers)
        model = LabForCausalLM(cfg)
        target = 0.02 / math.sqrt(2 * layers)
        for name, p in model.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                assert abs(float(p.detach().std()) / target - 1) < 0.05, (
                    name,
                    float(p.detach().std()),
                    target,
                )
            elif name.endswith(("q_proj.weight", "up_proj.weight")):
                assert abs(float(p.detach().std()) / 0.02 - 1) < 0.05
    # units of sigma^2, with Var(x_0) = sigma^2 and 2L independent terms of variance sigma^2
    ox, oy, wx, hy, top = 0.0, 0.0, 12.0, 3.4, 49
    sx, sy = wx / 48, hy / top
    body = [
        rf"\draw[muted!70] ({ox},{oy}) -- ({ox + wx + 0.2},{oy}) ({ox},{oy}) -- ({ox},{oy + hy + 0.3});",
        label(ox + wx, oy - 0.45, "layers $L$", "muted", "east"),
        label(
            ox,
            oy + hy + 0.55,
            r"variance of the residual stream, in units of $\sigma^2$",
            "muted",
            "west",
        ),
    ]
    for L_ in (1, 12, 24, 36, 48):
        body.append(label(ox + L_ * sx, oy - 0.25, str(L_), "muted", font=r"\tiny"))
    for v in (1, 25, 49):
        body.append(label(ox - 0.1, oy + v * sy, str(v), "muted", "east", r"\tiny"))
    naive = [(ox + L_ * sx, oy + (1 + 2 * L_) * sy) for L_ in range(1, 25)]
    scaled = [(ox + L_ * sx, oy + 2 * sy) for L_ in range(1, 49)]
    body.append(polyline(naive, "cO", 1.8))
    body.append(polyline(scaled, "cV", 1.8))
    body.append(
        label(
            ox + 24 * sx + 0.15,
            oy + 49 * sy,
            r"$\sigma^2\,(1+2L)$: every weight with std $\sigma$",
            "cO",
            "west",
            r"\tiny",
        )
    )
    body.append(
        label(
            ox + 48 * sx,
            oy + 2 * sy + 0.35,
            r"$2\sigma^2$: the writing weights with std $\sigma/\sqrt{2L}$",
            "cV",
            "east",
            r"\tiny",
        )
    )
    save("tr_init", body)


# ---------------------------------------------------------------- 9. temperature and top-k
def sampling() -> None:
    model = build("llama")
    logits = trace(model)["logits"][-1].float()  # what the model says after "man"

    def dist(temperature=1.0, top_k=None) -> torch.Tensor:
        z = logits / temperature
        if top_k is not None:
            kth = torch.topk(z[None], min(top_k, z.numel())).values[:, -1:]
            z = z.masked_fill(z < kth[0], float("-inf"))
        return F.softmax(z, -1)

    # the same operations as generation.py, run by the real function with a fixed seed
    from src.infer.generation import generate

    greedy = generate(model, IDS, 1, do_sample=False)[0, -1].item()
    assert greedy == int(logits.argmax())
    assert generate(model, IDS, 1, do_sample=True, top_k=1)[0, -1].item() == greedy
    counts = torch.zeros(len(VOCAB))
    for seed in range(400):
        torch.manual_seed(seed)
        with torch.no_grad():
            counts[generate(model, IDS, 1, temperature=0.5, top_k=3)[0, -1]] += 1
    empirical = counts / counts.sum()
    expected = dist(0.5, 3)
    assert float((empirical - expected).abs().max()) < 0.1  # 400 draws of the real loop

    panels = [
        (r"$T=1$", dist(), "cQ"),
        (r"$T=0.5$: sharper", dist(0.5), "cK"),
        (r"$T=2$: flatter", dist(2.0), "cO"),
        (r"$T=1$, top-$k=3$", dist(1.0, 3), "cV"),
    ]
    body = []
    bw, bh = 0.4, 2.2
    for k, (title, p, color) in enumerate(panels):
        ox = k * 4.4
        body.append(label(ox + 4 * bw * 1.1, 2.15, title, color, font=r"\footnotesize"))
        body.append(rf"\draw[muted!60] ({ox},0) -- ({ox + 8 * bw * 1.1 + 0.1:.3f},0);")
        for j, v in enumerate(p.tolist()):
            x = ox + j * bw * 1.1 + 0.05
            body.append(
                rf"\fill[{color}] ({x:.3f},0) rectangle ++({bw},{max(v, 0.002) * bh / 0.6:.3f});"
            )
            body.append(
                rf"\node[font=\tiny,text=muted,rotate=90,anchor=east] at ({x + bw / 2:.3f},-0.05) {{{VOCAB[j]}}};"
            )
            if v > 0.07:
                body.append(
                    label(
                        x + bw / 2,
                        max(v, 0.002) * bh / 0.6 + 0.17,
                        f"{v:.2f}",
                        "white",
                        font=r"\tiny",
                    )
                )
    save("tr_sampling", body)
    NUMBERS["sampleTop"] = VOCAB[greedy]


# ---------------------------------------------------------------- 10. what the cache saves
def cache_cost() -> None:
    from src.infer.generation import generate

    model = default_model(16)
    prompt = torch.zeros((1, 1), dtype=torch.long)

    def tokens_per_call(use_cache: bool, n_new: int) -> list[int]:
        seen: list[int] = []
        handle = model.model.register_forward_pre_hook(
            lambda module, args, kwargs: seen.append(
                (args[0] if args else kwargs["input_ids"]).shape[1]
            ),
            with_kwargs=True,
        )
        with torch.no_grad():
            generate(model, prompt, n_new, do_sample=False, use_cache=use_cache)
        handle.remove()
        return seen

    with_cache, without = tokens_per_call(True, 20), tokens_per_call(False, 20)
    assert with_cache == [1] * 20 and without == list(range(1, 21))
    sums = {
        n: (sum(tokens_per_call(True, n)), sum(tokens_per_call(False, n)))
        for n in (100,)
    }
    assert sums[100] == (100, 5050)
    same = generate(model, prompt, 20, do_sample=False, use_cache=True)
    assert torch.equal(
        same, generate(model, prompt, 20, do_sample=False, use_cache=False)
    )

    ox, oy, wx, hy = 0.0, 0.0, 11.0, 3.4
    sx, sy = wx / 20, hy / 20
    body = [
        rf"\draw[muted!70] ({ox},{oy}) -- ({ox + wx + 0.2},{oy}) ({ox},{oy}) -- ({ox},{oy + hy + 0.3});",
        label(ox + wx, oy - 0.45, "generation step $s$", "muted", "east"),
        label(
            ox,
            oy + hy + 0.55,
            "tokens the model processes in that step",
            "muted",
            "west",
        ),
    ]
    for s in (1, 5, 10, 15, 20):
        body.append(label(ox + s * sx, oy - 0.25, str(s), "muted", font=r"\tiny"))
    for v in (1, 10, 20):
        body.append(label(ox - 0.1, oy + v * sy, str(v), "muted", "east", r"\tiny"))
    body.append(
        polyline(
            [(ox + (i + 1) * sx, oy + v * sy) for i, v in enumerate(without)], "cO", 1.8
        )
    )
    body.append(
        polyline(
            [(ox + (i + 1) * sx, oy + v * sy) for i, v in enumerate(with_cache)],
            "cV",
            1.8,
        )
    )
    body.append(
        label(
            ox + 20 * sx,
            oy + 20 * sy + 0.2,
            "no cache: the whole text again",
            "cO",
            "east",
            r"\tiny",
        )
    )
    body.append(
        label(
            ox + 20 * sx,
            oy + 1.3 * sy + 0.35,
            "KV cache: only the new token",
            "cV",
            "east",
            r"\tiny",
        )
    )
    save("tr_cache_cost", body)
    NUMBERS.update(cacheWith=str(sums[100][0]), cacheWithout=spaced(sums[100][1]))


# ---------------------------------------------------------------- 11. the presets and the experiment
def presets() -> None:
    names = ("gpt2", "llama", "bloom", "deepseek")
    rows = [
        r"\begin{tabular}{lllllllrr}\toprule Preset & attention & positions & norm & MLP "
        + r"& activation & loops & params, no embeddings & KV bytes/token\\\midrule"
    ]
    seen = {}
    for name in names:
        cfg = load_config(ROOT / f"configs/presets/{name}.yaml")
        cfg.model.vocab_size = 65  # shakespeare_char
        mc = cfg.model
        model = LabForCausalLM(mc)
        if mc.attn_type == "mla":
            att = "MLA"
        else:
            hkv, h = mc.num_key_value_heads, mc.num_attention_heads
            att = "MHA" if hkv == h else ("MQA" if hkv == 1 else rf"GQA ({h}/{hkv})")
        n_ne, kv = (
            model.num_parameters(exclude_embeddings=True),
            model.kv_cache_bytes_per_token(),
        )
        seen[name] = (n_ne, kv, att)
        act = {"gelu_pytorch_tanh": "GELU (tanh)", "gelu": "GELU", "silu": "SiLU"}[
            mc.hidden_act
        ]
        mlp = {"mlp": "dense", "gated": "gated"}[mc.mlp_type]
        norm = {"layernorm": "LayerNorm", "rmsnorm": "RMSNorm"}[mc.norm_type]
        layers = (
            rf"{mc.num_hidden_layers}$\times${mc.num_loops}"
            if mc.num_loops > 1
            else str(mc.num_hidden_layers)
        )
        rows.append(
            rf"\code{{{name}}} ({layers} layers) & {att} & {mc.position_embedding_type} & {norm} & {mlp} & {act} "
            rf"& {mc.num_loops} & {spaced(n_ne)} & {spaced(kv)}\\"
        )
        assert cfg.train.dataset == "shakespeare_char" and cfg.train.max_iters == 2000
    rows.append(r"\bottomrule\end{tabular}")
    write_table("tr_presets", rows)
    NUMBERS["presetMlaKv"] = spaced(seen["deepseek"][1])

    # the planned ablation of the TinyStories file: how many key/value heads
    path = ROOT / "configs/experiments/tinystories_llama.yaml"
    try:
        load_config(
            path, ["model.num_key_value_heads=4"]
        )  # what the comment in the file suggests
        raise SystemExit(
            "6 heads are not a multiple of 4 key/value heads: this must be rejected"
        )
    except AssertionError:
        pass
    rows = [
        r"\begin{tabular}{lrrr}\toprule Variant & params, no embeddings & KV bytes/token & KV cache, 256 tokens\\\midrule"
    ]
    ablation = {}
    for name, hkv in (
        ("MHA, 6 key/value heads", 6),
        ("GQA, 2 (the file)", 2),
        ("MQA, 1", 1),
    ):
        cfg = load_config(
            path, [f"model.num_key_value_heads={hkv}", "model.vocab_size=50257"]
        )
        with torch.device("meta"):
            model = LabForCausalLM(cfg.model)
        n_ne, kv = (
            model.num_parameters(exclude_embeddings=True),
            model.kv_cache_bytes_per_token(),
        )
        ablation[hkv] = (n_ne, kv)
        rows.append(
            rf"{name} & {spaced(n_ne)} & {spaced(kv)} & {kv * 256 / 2**20:.2f} MiB\\"
        )
    rows.append(r"\bottomrule\end{tabular}")
    write_table("tr_ablation", rows)
    assert ablation[6][1] == 3 * ablation[2][1] == 6 * ablation[1][1]
    NUMBERS["ablMhaKv"] = spaced(ablation[6][1])
    NUMBERS["ablGqaKv"] = spaced(ablation[2][1])
    NUMBERS["ablMqaKv"] = spaced(ablation[1][1])

    # the three-seed summary, with the repository's own formatter
    values = [2.00, 2.10, 2.20]
    assert fmt(values) == "2.1000 ± 0.1000"
    NUMBERS["fmtExample"] = fmt(values).replace("±", r"$\pm$")


# ---------------------------------------------------------------- 12. the whole pipeline
def pipeline() -> None:
    steps = [
        ("data.py", "download, tokenize", "train.bin, val.bin,\\\\meta.json", "cQ"),
        (
            "train.py",
            "train, keep the best",
            "runs/NAME/model,\\\\log.jsonl, summary.json",
            "cK",
        ),
        ("bench.py", "measure the best model", "one result JSON\\\\per run", "cV"),
        ("compare.py", "group seeds, mean $\\pm$ std", "one markdown table", "cO"),
    ]
    body, w, gap = [], 3.3, 0.85
    for i, (file, what, out, color) in enumerate(steps):
        x = i * (w + gap)
        body.append(
            cell(x, 0, w, 0.9, color, rf"\texttt{{{file}}}", r"\footnotesize", fill=26)
        )
        body.append(label(x + w / 2, -1.3, what, "white", font=r"\scriptsize"))
        body.append(
            rf"\node[font=\tiny,text=muted,align=center] at ({x + w / 2:.3f},-2.3) {{{out}}};"
        )
        if i:
            body.append(arrow(x - gap + 0.05, -0.45, x - 0.05, -0.45, "muted", 1.2))
    save("tr_pipeline", body)


def run() -> None:
    windows()
    shift_and_loss()
    loss_units()
    schedule()
    accumulation()
    optimizer_groups()
    compute_cost()
    init_scale()
    sampling()
    cache_cost()
    presets()
    pipeline()
    macros = [
        f"\\newcommand{{\\{k}}}{{\\ensuremath{{{v}}}}}"
        if "\\times" in v or "\\mathrm" in v
        else f"\\newcommand{{\\{k}}}{{{v}}}"
        for k, v in sorted(NUMBERS.items())
    ]
    (OUT / "train_numbers.tex").write_text(
        "% Generated by training_figures.py. Do not edit.\n"
        + "\n".join(m.replace("_", "") for m in macros)
        + "\n",
        encoding="utf-8",
    )
