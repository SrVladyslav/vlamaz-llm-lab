"""Numbers and figures of the fine-tuning chapter. Run through compute_numbers.py.

The pictures come from src/finetune/lora.py. The experiment fine-tunes the trained model in
runs/llama on an upper-case copy of Tiny Shakespeare. It does about 20 short training runs: a few
minutes on a GPU, around 45 minutes on a laptop CPU (not tried in full; the asserts were checked on a
GPU). Every claim the chapter makes about the
results is asserted here.
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
from draw import OUT, matrix, op, save
from torch import nn
from training_figures import arrow, cell, label, polyline, write_table

from src.data import TokenData, load_tokenizer
from src.evaluate import evaluate_loss
from src.finetune import LoRALinear, apply_lora, count_trainable, merge_lora
from src.model import LabForCausalLM
from src.utils import pick_device, set_seed

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/llama/model"
DEVICE = pick_device("auto")
NUMBERS: dict[str, str] = {}  # written as LaTeX macros \ft...

QV = ("q_proj", "v_proj")
ALL = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# key, name in the tables, colour, what is trained
METHODS = [
    ("Head", "output head only", "cS", {"head": True}),
    ("Qv", r"LoRA $r{=}8$ on \code{q_proj}, \code{v_proj}", "cK", {"targets": QV}),
    ("One", r"LoRA $r{=}1$ on all seven", "cV", {"targets": ALL, "r": 1}),
    ("Two", r"LoRA $r{=}2$ on all seven", "cV", {"targets": ALL, "r": 2}),
    ("Four", r"LoRA $r{=}4$ on all seven", "cV", {"targets": ALL, "r": 4}),
    ("Eight", r"LoRA $r{=}8$ on all seven", "cV", {"targets": ALL, "r": 8}),
    ("Sixteen", r"LoRA $r{=}16$ on all seven", "cV", {"targets": ALL, "r": 16}),
    ("Full", "full fine-tuning", "cO", {"full": True}),
]
SHORT = {
    "Head": "head only",
    "Qv": "r=8, q and v",
    "One": "r=1, all",
    "Two": "r=2, all",
    "Four": "r=4, all",
    "Eight": "r=8, all",
    "Sixteen": "r=16, all",
    "Full": "full",
}
RANKS = {"One": 1, "Two": 2, "Four": 4, "Eight": 8, "Sixteen": 16}
# (steps, learning rate): the first one is the main table, the others check how robust it is
SETTINGS = [(200, 1e-3), (200, 3e-4), (200, 3e-3), (800, 1e-3)]
ROBUST = ["Head", "Qv", "One", "Eight", "Full"]


def tex_int(v: int) -> str:
    return f"{v:,}".replace(",", r"\,")


# ---------------------------------------------------------------- 1. the memory bill
def llama_lora_params(r: int) -> int:
    """r * (in + out), summed over the seven matrices of each of the 32 layers of Llama 3 8B."""
    C, kv, ff = 4096, 1024, 14336
    shapes = [(C, C), (C, kv), (C, kv), (C, C), (C, ff), (C, ff), (ff, C)]  # (in, out)
    return 32 * sum(r * (i + o) for i, o in shapes)


def memory() -> None:
    params = 8.03e9  # Llama 3 8B
    lora = llama_lora_params(8)
    assert lora == 20_971_520
    per_cm = 128 / 9.0  # gigabytes per centimetre
    full = [("weights", "cX"), ("gradients", "cO"), ("Adam $m$", "cK")]
    full.append(("Adam $v$", "cV"))
    body = [label(-0.2, 0.75, "memory to train Llama 3 8B", "white", "west")]
    x = 0.0
    for name, color in full:
        width = params * 4 / 1e9 / per_cm
        body.append(cell(x, 0.3, width, 0.6, color, name, r"\scriptsize", fill=45))
        x += width
    total_full = 4 * params * 4 / 1e9
    body.append(label(-0.2, 0, "full", "white", "east"))
    body.append(label(x + 0.15, 0, f"{total_full:.0f} GB", "white", "west"))
    frozen = params * 2 / 1e9 / per_cm
    body.append(cell(0, -0.7, frozen, 0.6, "muted", "frozen", r"\scriptsize", fill=30))
    train_gb = 4 * lora * 4 / 1e9
    sliver = train_gb / per_cm
    body.append(rf"\fill[cO] ({frozen:.3f},-0.7) rectangle ++({sliver:.3f},-0.6);")
    body.append(label(-0.2, -1.0, "LoRA $r{=}8$", "white", "east"))
    body.append(
        label(
            frozen + sliver + 0.15,
            -1.0,
            f"{params * 2 / 1e9:.0f} GB frozen (bf16) + {train_gb:.2f} GB for $A$, $B$ "
            "and their three companions",
            "white",
            "west",
        )
    )
    save("ft_memory", body)
    NUMBERS["LlamaLora"] = f"{lora / 1e6:.0f}"
    NUMBERS["LlamaRatio"] = f"{params / lora:.0f}"
    NUMBERS["LlamaFullGB"] = f"{total_full:.0f}"
    NUMBERS["LlamaLoraGB"] = f"{train_gb:.2f}"


# ---------------------------------------------------------------- 2. what is trained
def choices() -> None:
    names = ["output head", "layer 4", "layer 3", "layer 2", "layer 1", "embeddings"]
    body = []
    for col, (title, mode) in enumerate(
        [("head only", "head"), ("full fine-tuning", "full"), ("LoRA", "lora")]
    ):
        ox = col * 5.0
        body.append(label(ox + 1.3, 0.55, title, "white", font=r"\footnotesize"))
        for i, name in enumerate(names):
            ends = i in (0, len(names) - 1)
            trained = mode == "full" or (mode == "head" and ends)
            color = "cO" if trained else "cX"
            body.append(
                cell(ox, -i * 0.55, 2.6, 0.45, color, name, fill=38 if trained else 10)
            )
            if mode == "lora" and not ends:
                body.append(
                    cell(ox + 2.75, -i * 0.55, 0.85, 0.45, "cV", "$A,B$", fill=45)
                )
    body.append(label(1.3, -3.6, "trained: one matrix, shared by both ends", "cO"))
    body.append(label(6.3, -3.6, "trained: everything", "cO"))
    body.append(label(11.8, -3.6, "trained: small side matrices", "cV"))
    save("ft_choices", body)


# ---------------------------------------------------------------- 3. squeeze to r, expand again
def squeeze() -> None:
    A = torch.tensor([[1.0, 0.5]])
    B = torch.tensor([[0.6], [1.0]])
    points = torch.tensor([[1.0, 1.0], [-1.0, 2.0], [1.5, -1.0]])
    z = points @ A.T
    out = z @ B.T
    torch.testing.assert_close(z[:, 0], torch.tensor([1.5, 0.0, 1.0]))
    assert int(torch.linalg.matrix_rank(B @ A)) == 1
    colors = ["cO", "cK", "cV"]
    u = 0.85  # cm per unit

    def grid(ox: float) -> list[str]:
        lines = []
        for k in range(-2, 3):
            lines.append(
                rf"\draw[cX!30,thin] ({ox + k * u:.3f},{-2.2 * u}) -- ({ox + k * u:.3f},{2.4 * u});"
            )
            lines.append(
                rf"\draw[cX!30,thin] ({ox - 2.3 * u:.3f},{k * u}) -- ({ox + 2.3 * u:.3f},{k * u});"
            )
        lines.append(rf"\draw[cX] ({ox - 2.3 * u:.3f},0) -- ({ox + 2.3 * u:.3f},0);")
        lines.append(rf"\draw[cX] ({ox:.3f},{-2.2 * u}) -- ({ox:.3f},{2.4 * u});")
        return lines

    body = grid(0)
    body.append(label(0, 2.6, "input $x$: a plane (2 numbers)", "white"))
    # the direction A cannot see: A x = 0
    body.append(
        rf"\draw[cK,dashed] ({1.1 * u:.3f},{-2.2 * u:.3f}) -- ({-1.1 * u:.3f},{2.2 * u:.3f});"
    )
    for p, color in zip(points.tolist(), colors):
        body.append(rf"\fill[{color}] ({p[0] * u:.3f},{p[1] * u:.3f}) circle (2.6pt);")
    # one number
    mid = 5.4
    body.append(label(mid, 2.6, "$Ax$: one number ($r=1$)", "white"))
    body.append(rf"\draw[muted] ({mid},{-2.2 * u}) -- ({mid},{2.4 * u});")
    for k in range(-2, 3):
        body.append(rf"\draw[muted] ({mid - 0.08},{k * u}) -- ({mid + 0.08},{k * u});")
        body.append(
            label(mid - 0.2, k * u, str(k).replace("-", "$-$"), "muted", "east")
        )
    for value, color in zip(z[:, 0].tolist(), colors):
        body.append(rf"\fill[{color}] ({mid},{value * u:.3f}) circle (2.6pt);")
        body.append(label(mid + 0.2, value * u, f"{value:g}", color, "west"))
    # back to a plane, but only along one line
    ox = 10.8
    body += grid(ox)
    body.append(label(ox, 2.6, "$B(Ax)$: back in the plane, on one line", "white"))
    body.append(
        rf"\draw[muted,line width=1pt] ({ox - 1.3 * u:.3f},{-2.17 * u:.3f}) -- ({ox + 1.4 * u:.3f},{2.33 * u:.3f});"
    )
    for p, color in zip(out.tolist(), colors):
        body.append(
            rf"\fill[{color}] ({ox + p[0] * u:.3f},{p[1] * u:.3f}) circle (2.6pt);"
        )
    body.append(arrow(2.15, 0.4, 4.45, 0.4, "cQ", 1.2))
    body.append(label(3.3, 0.7, r"$A = (1\ \ 0.5)$", "cQ"))
    body.append(arrow(6.3, 0.4, 8.6, 0.4, "cV", 1.2))
    body.append(label(7.45, 0.7, r"$B = (0.6\ \ 1)^{\top}$", "cV"))
    body.append(label(0, -2.3, "dashed: every point here gives $Ax=0$", "cK"))
    save("ft_squeeze", body)


# ---------------------------------------------------------------- 4. B A as a sum of outer products
def outer() -> None:
    B = torch.tensor([[1.0, 0], [0, 2], [-1, 1]])
    A = torch.tensor([[1.0, 0, -1, 2], [0, 1, 1, 0]])
    parts = [B[:, i : i + 1] @ A[i : i + 1] for i in range(2)]
    torch.testing.assert_close(sum(parts), B @ A)
    assert int(torch.linalg.matrix_rank(B @ A)) == 2
    body = []
    for i, part in enumerate(parts):
        y = -i * 2.3
        body += [
            matrix(B[:, i : i + 1], 0, y, "cV", digits=0, title=rf"column $b_{i + 1}$"),
            matrix(
                A[i : i + 1], 1.4, y - 0.46, "cQ", digits=0, title=rf"row $a_{i + 1}$"
            ),
            op(4.7, y - 0.69, "$=$"),
            matrix(
                part, 5.3, y, "cK", digits=0, title=rf"$b_{i + 1}a_{i + 1}$ (rank 1)"
            ),
        ]
    body += [
        op(8.7, -1.85, r"$\Rightarrow$"),
        matrix(B @ A, 9.5, -1.15, "cO", digits=0, title=r"$BA = b_1a_1 + b_2a_2$"),
    ]
    save("ft_outer", body)


# ---------------------------------------------------------------- 5. how many numbers
def sizes() -> None:
    m = n = 4096
    r = 8
    full, small = m * n, r * (m + n)
    assert (full, small, full // small) == (16_777_216, 65_536, 256)
    side, thick = 3.6, 0.28
    body = [
        cell(0, 0, side, side, "cX", r"$W$: $m\times n$", r"\footnotesize", fill=22),
        label(side / 2, -side - 0.35, f"{full:,} numbers", "cX"),
        op(side + 0.8, -side / 2, "vs"),
        cell(5.4, 0, thick, side, "cV", fill=55),
        label(5.4 + thick / 2, -side - 0.35, r"$B$: $m\times r$", "cV"),
        op(6.25, -side / 2, r"$\cdot$"),
        cell(6.8, -side / 2 + thick / 2, side, thick, "cQ", fill=55),
        label(6.8 + side / 2, -side / 2 - 0.4, r"$A$: $r\times n$", "cQ"),
        label(8.6, -side - 0.35, f"together {small:,} numbers", "white"),
        label(
            8.6,
            0.1,
            r"$m=n=4096$, $r=8$ (the thin sides are drawn 32 times too thick)",
            "muted",
        ),
    ]
    save("ft_sizes", body)


# ---------------------------------------------------------------- 6. the forward pass by hand
def worked() -> None:
    W = torch.tensor([[1.0, 0, 1, 0], [0, 1, 0, 1], [1, -1, 0, 0]])
    A = torch.tensor([[1.0, 1, 0, -1], [0, -1, 1, 1]])
    B = torch.tensor([[1.0, 0], [0, 1], [-0.5, 1]])
    x = torch.tensor([1.0, 2, 0, 1])
    base = nn.Linear(4, 3, bias=False)
    with torch.no_grad():
        base.weight.copy_(W)
    layer = LoRALinear(base, r=2, lora_alpha=4)
    with torch.no_grad():
        layer.lora_A.copy_(A)
        layer.lora_B.copy_(B)
        y_code = layer(x)
    z = A @ x
    up = B @ z
    delta = layer.scaling * up
    y = W @ x + delta
    torch.testing.assert_close(y, y_code)
    assert z.tolist() == [2, -1] and y.tolist() == [5, 1, -5]
    col = lambda v: v[:, None]
    cw = 0.7
    body = [
        label(-0.3, -0.46, r"\textbf{down}", "cQ", "east"),
        matrix(A, 0, 0, "cQ", cw=cw, digits=0, title="$A$ ($r\\times$in)"),
        matrix(col(x), 3.3, 0.46, "cX", cw=cw, digits=0, title="$x$"),
        op(4.55, -0.46, "$=$"),
        matrix(col(z), 5.1, 0, "cK", cw=cw, digits=0, title="$Ax$: $r$ numbers"),
        label(-0.3, -2.75, r"\textbf{up}", "cV", "east"),
        matrix(B, 0, -2.05, "cV", cw=cw, digits=1, title="$B$ (out$\\times r$)"),
        matrix(col(z), 1.9, -2.28, "cK", cw=cw, digits=0, title="$Ax$"),
        op(3.05, -2.74, "$=$"),
        matrix(col(up), 3.5, -2.05, "cV", cw=cw, digits=0, title="$BAx$"),
        arrow(4.4, -2.74, 6.0, -2.74, "muted"),
        label(5.2, -2.45, r"$\times\,\alpha/r=2$", "white"),
        matrix(col(delta), 6.2, -2.05, "cK", cw=cw, digits=0, title="correction"),
        label(-0.3, -4.95, r"\textbf{add}", "cO", "east"),
        matrix(col(W @ x), 0, -4.25, "cX", cw=cw, digits=0, title="$Wx$ (frozen)"),
        op(1.35, -4.94, "$+$"),
        matrix(col(delta), 2.0, -4.25, "cK", cw=cw, digits=0, title="correction"),
        op(3.35, -4.94, "$=$"),
        matrix(col(y), 4.0, -4.25, "cO", cw=cw, digits=0, title="$y$"),
    ]
    save("ft_worked", body)

    merged = layer.merged()
    torch.testing.assert_close(merged.weight, W + layer.scaling * B @ A)
    torch.testing.assert_close(merged(x), y)
    body = [
        matrix(W, 0, 0, "cX", cw=cw, digits=0, title="$W$"),
        op(3.2, -0.69, "$+$"),
        matrix(layer.scaling * B @ A, 3.7, 0, "cK", cw=cw, digits=0, title=r"$2\,BA$"),
        op(6.9, -0.69, "$=$"),
        matrix(merged.weight.detach(), 7.4, 0, "cO", cw=cw, digits=0, title="$W'$"),
        matrix(col(x), 10.5, 0.23, "cX", cw=cw, digits=0, title="$x$"),
        op(11.65, -0.69, "$=$"),
        matrix(col(y), 12.1, 0, "cO", cw=cw, digits=0, title="same $y$"),
    ]
    save("ft_merge", body)


# ---------------------------------------------------------------- 7. why B = 0 and A random
def gradients() -> None:
    set_seed(0)
    x = torch.randn(16, 4)
    target = torch.randn(16, 3)
    base = nn.Linear(4, 3, bias=False)

    def step(a_random: bool, b_random: bool):
        layer = LoRALinear(copy.deepcopy(base), r=2, lora_alpha=4)
        with torch.no_grad():
            if not a_random:
                layer.lora_A.zero_()
            if b_random:
                nn.init.normal_(layer.lora_B)
        same = torch.equal(layer(x), base(x))
        opt = torch.optim.SGD([layer.lora_A, layer.lora_B], lr=0.1)
        norms = []
        for _ in range(2):
            opt.zero_grad()
            (layer(x) - target).pow(2).mean().backward()
            norms.append(
                (float(layer.lora_A.grad.norm()), float(layer.lora_B.grad.norm()))
            )
            opt.step()
        return same, norms

    cases = [
        (r"$A$ random, $B=0$ (the code)", step(True, False)),
        (r"$A=0$, $B=0$", step(False, False)),
        (r"$A$ random, $B$ random", step(True, True)),
    ]
    code, zeros, both = (c[1] for c in cases)
    assert code[0] and code[1][0][0] == 0 and code[1][0][1] > 0 and code[1][1][0] > 0
    assert zeros[0] and all(a == 0 and b == 0 for a, b in zeros[1])
    assert not both[0]
    rows = [
        r"\begin{tabular}{lccccc}\toprule",
        r"& same output & \multicolumn{2}{c}{first step} & \multicolumn{2}{c}{second step}\\",
        r"Start & as $W$ alone? & $\|\nabla_A\|$ & $\|\nabla_B\|$ & $\|\nabla_A\|$ & $\|\nabla_B\|$\\\midrule",
    ]
    for name, (same, norms) in cases:
        values = " & ".join(
            "0" if v == 0 else f"{v:.3f}" for pair in norms for v in pair
        )
        rows.append(rf"{name} & {'yes' if same else 'no'} & {values}\\")
    rows.append(r"\bottomrule\end{tabular}")
    write_table("ft_gradients", rows)

    # the init of A: uniform in [-1/sqrt(in), +1/sqrt(in)]
    big = LoRALinear(nn.Linear(1024, 8), r=64)
    bound = 1 / math.sqrt(1024)
    assert float(big.lora_A.detach().abs().max()) <= bound
    assert abs(float(big.lora_A.detach().std()) / (bound / math.sqrt(3)) - 1) < 0.02


# ---------------------------------------------------------------- 8. the experiment
def upper_case_data(folder: Path, data: TokenData) -> TokenData:
    """Tiny Shakespeare in capitals, written in the same files TokenData reads."""
    tok = load_tokenizer(data.meta)
    target = folder / "upper"
    target.mkdir()
    for split in ("train", "val"):
        ids = np.fromfile(data.dir / f"{split}.bin", dtype=np.uint16)
        text = tok.decode(ids).upper()
        np.array(tok.encode(text), dtype=np.uint16).tofile(target / f"{split}.bin")
    (target / "meta.json").write_text(json.dumps(data.meta))
    return TokenData(folder, "upper")


def load() -> LabForCausalLM:
    return LabForCausalLM.from_pretrained(RUN, device=DEVICE)


def loss_of(model: nn.Module, batches) -> float:
    ctx = contextlib.nullcontext()
    return evaluate_loss(model, batches, DEVICE, ctx, 1.0)["val_loss"]


def finetune(
    data: TokenData,
    steps: int,
    lr: float,
    targets=None,
    r: int = 8,
    head: bool = False,
    full: bool = False,
) -> nn.Module:
    """The same seed and the same batches for every method: only what is trained differs."""
    set_seed(0)  # the values of A and the dropout masks
    model = load()
    if targets:
        apply_lora(model, targets, r=r, lora_alpha=2 * r)  # alpha / r = 2 for every r
    elif head:
        model.requires_grad_(False)
        model.lm_head.weight.requires_grad_(True)
    else:
        assert full
    model.to(DEVICE).train()
    opt = model.configure_optimizer(0.0, lr, (0.9, 0.95), DEVICE)
    g = torch.Generator().manual_seed(1)
    for _ in range(steps):
        ids = data.get_batch("train", 32, 128, generator=g).to(DEVICE)
        opt.zero_grad(set_to_none=True)
        model(ids, labels=ids).loss.backward()
        nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        opt.step()
    return model


def block_linears(model: nn.Module) -> dict[str, nn.Linear]:
    return {
        n: m
        for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and n != "lm_head"
    }


def experiment() -> None:
    data = TokenData(ROOT / "data", "shakespeare_char")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        upper = upper_case_data(Path(tmp), data)
        new = upper.fixed_val_batches(50, 32, 128, seed=1234)
        old = data.fixed_val_batches(50, 32, 128, seed=1234)
        base = load()
        base_new, base_old = loss_of(base, new), loss_of(base, old)
        assert base_new > math.log(65)  # worse than guessing among the 65 characters

        results, models = {}, {}
        steps, lr = SETTINGS[0]
        for key, _, _, what in METHODS:
            model = finetune(upper, steps, lr, **what)
            trainable, total = count_trainable(model)
            results[key] = (trainable, total, loss_of(model, new), loss_of(model, old))
            models[key] = model
        robust = {key: [results[key][2]] for key in ROBUST}
        robust_old = {key: [results[key][3]] for key in ROBUST}
        for steps, lr in SETTINGS[1:]:
            for key, _, _, what in METHODS:
                if key in ROBUST:
                    model = finetune(upper, steps, lr, **what)
                    robust[key].append(loss_of(model, new))
                    robust_old[key].append(loss_of(model, old))

        report_results(results, base_new, base_old)
        report_robust(robust, robust_old)
        check_adapter(models["Eight"], new, old, base_new, base_old)
        spectrum(base, models["Full"])
        truncation(base, models["Full"], results, new)


def report_results(results: dict, base_new: float, base_old: float) -> None:
    n_base = sum(p.numel() for p in load().parameters())
    # the trained numbers are exactly r * (in + out), summed over the wrapped layers
    shapes = [m.weight.shape for m in block_linears(load()).values()]
    assert results["Eight"][0] == sum(8 * (o + i) for o, i in shapes)
    new = {k: v[2] for k, v in results.items()}
    # the claims of the chapter, main setting
    ranks = [new[k] for k in RANKS]
    assert all(a > b for a, b in itertools.pairwise(ranks))  # more rank, less loss
    assert new["Full"] < new["Sixteen"] - 0.05
    assert new["One"] < new["Qv"] and results["One"][0] < results["Qv"][0]
    assert all(v[3] > base_old + 0.5 for v in results.values())  # everybody forgets
    assert max(results, key=lambda k: results[k][3]) == "Full"

    rows = [
        r"\begin{tabular}{lrrcc}\toprule",
        r"& \multicolumn{2}{c}{trained numbers} & \multicolumn{2}{c}{validation loss}\\",
        r"What is trained & count & share & capitals (new) & normal (old)\\\midrule",
        rf"nothing & 0 & 0\% & {base_new:.3f} & {base_old:.3f}\\",
    ]
    for key, name, _, _ in METHODS:
        trainable, _, value, forgot = results[key]
        share = 100 * trainable / n_base
        rows.append(
            rf"{name} & {tex_int(trainable)} & {share:.1f}\% & {value:.3f} & {forgot:.3f}\\"
        )
        NUMBERS[f"New{key}"] = f"{value:.2f}"
        NUMBERS[f"Old{key}"] = f"{forgot:.2f}"
        NUMBERS[f"Count{key}"] = tex_int(trainable)
        NUMBERS[f"Share{key}"] = f"{share:.1f}"
    rows.append(r"\bottomrule\end{tabular}")
    write_table("ft_results", rows)
    NUMBERS["BaseNew"] = f"{base_new:.2f}"
    NUMBERS["BaseOld"] = f"{base_old:.2f}"
    NUMBERS["Params"] = tex_int(n_base)

    # loss on the new text against the number of trained values (log scale)
    wx, hy = 11.0, 3.4
    low, high = math.log10(6e3), math.log10(1e6)
    px = lambda n: wx * (math.log10(n) - low) / (high - low)
    bottom, top = 1.65, 2.35
    py = lambda v: hy * (v - bottom) / (top - bottom)
    body = [
        rf"\draw[muted!70] (0,0) -- ({wx + 0.3},0) (0,0) -- (0,{hy + 0.4});",
        label(wx + 0.3, -0.75, "trained numbers (log scale)", "muted", "east"),
        label(0, hy + 0.65, "loss on the capitals (lower is better)", "muted", "west"),
    ]
    for n, text in [(1e4, "10\\,000"), (1e5, "100\\,000"), (7.34e5, "all")]:
        body.append(rf"\draw[muted!70] ({px(n):.3f},0) -- ({px(n):.3f},-0.1);")
        body.append(label(px(n), -0.35, text, "muted"))
    for v in (1.8, 2.0, 2.2):
        body.append(
            rf"\draw[muted!25!panelbg] (0,{py(v):.3f}) -- ({wx + 0.3},{py(v):.3f});"
        )
        body.append(label(-0.1, py(v), f"{v:.1f}", "muted", "east"))
    line = [(px(results[k][0]), py(new[k])) for k in RANKS]
    body.append(polyline(line, "cV", 1.0))
    offsets = {  # where each name goes, next to its dot
        "Head": (0.0, 0.32),
        "Qv": (1.15, 0.05),
        "One": (-0.2, -0.34),
        "Two": (-0.2, -0.34),
        "Four": (-0.2, -0.34),
        "Eight": (-0.2, -0.34),
        "Sixteen": (-0.1, -0.34),
        "Full": (-0.1, 0.32),
    }
    for key, _, color, _ in METHODS:
        x, y = px(results[key][0]), py(new[key])
        assert 0 <= x <= wx + 0.3 and 0 <= y <= hy + 0.3
        dx, dy = offsets[key]
        body.append(rf"\fill[{color}] ({x:.3f},{y:.3f}) circle (2.6pt);")
        body.append(label(x + dx, y + dy, SHORT[key], color))
    save("ft_scatter", body)

    # new text against old text
    unit = 1.15  # cm per unit of loss
    body = [
        label(0, 0.95, "loss on the capitals (the new task)", "cO", "west"),
        label(0, 0.55, "loss on normal text (what it knew before)", "cX", "west"),
    ]
    entries = [("nothing", base_new, base_old)]
    entries += [(SHORT[k], results[k][2], results[k][3]) for k, *_ in METHODS]
    for i, (name, a, b) in enumerate(entries):
        y = -i * 0.72
        body.append(label(-0.2, y - 0.12, name, "white", "east"))
        for k, (value, color) in enumerate([(a, "cO"), (b, "cX")]):
            top_y = y - k * 0.24
            body.append(
                rf"\fill[{color}] (0,{top_y + 0.1:.3f}) rectangle ++({value * unit:.3f},-0.2);"
            )
            body.append(
                label(
                    value * unit + 0.1, top_y, f"{value:.2f}", color, "west", r"\tiny"
                )
            )
    bottom_y = -len(entries) * 0.72 + 0.3
    body.append(
        rf"\draw[muted,dashed] ({base_old * unit:.3f},0.3) -- ({base_old * unit:.3f},{bottom_y:.3f});"
    )
    body.append(label(base_old * unit, bottom_y - 0.25, "before: old text", "muted"))
    save("ft_forget", body)


def report_robust(robust: dict, robust_old: dict) -> None:
    for i in range(len(SETTINGS)):
        new = {k: v[i] for k, v in robust.items()}
        old = {k: v[i] for k, v in robust_old.items()}
        # what holds in every setting
        assert new["Full"] < new["Eight"] + 0.02  # full is best, or level with r=8
        assert new["Eight"] < new["One"] < new["Qv"]
        assert max(old, key=old.get) == "Full"
    # the head alone catches up with LoRA when it gets four times the steps
    assert abs(robust["Head"][3] - robust["Eight"][3]) < 0.05
    names = {k: name for k, name, _, _ in METHODS}
    rows = [
        r"\begin{tabular}{lcccc}\toprule",
        r"steps & " + " & ".join(str(s) for s, _ in SETTINGS) + r"\\",
        r"learning rate & "
        + " & ".join(
            rf"${lr / 10 ** math.floor(math.log10(lr)):.0f}\cdot10^{{{math.floor(math.log10(lr))}}}$"
            for _, lr in SETTINGS
        )
        + r"\\\midrule",
    ]
    for key in ROBUST:
        values = " & ".join(f"{v:.3f}" for v in robust[key])
        rows.append(rf"{names[key]} & {values}\\")
    rows.append(r"\bottomrule\end{tabular}")
    write_table("ft_robust", rows)


def check_adapter(model, new, old, base_new: float, base_old: float) -> None:
    """Merging keeps the answers; switching the adapter off gives the base model back."""
    merged = merge_lora(copy.deepcopy(model))
    assert not any(isinstance(m, LoRALinear) for m in merged.modules())
    assert abs(loss_of(merged, new) - loss_of(model, new)) < 1e-4
    off = copy.deepcopy(model)
    for m in off.modules():
        if isinstance(m, LoRALinear):
            m.scaling = 0.0
    assert abs(loss_of(off, new) - base_new) < 1e-4
    assert abs(loss_of(off, old) - base_old) < 1e-4


# ---------------------------------------------------------------- 9. how low is the rank really?
def energy(matrix_: torch.Tensor) -> torch.Tensor:
    """Share of the squared size of a matrix held by its best rank-k part, k = 1, 2, ..."""
    s = torch.linalg.svdvals(matrix_).pow(2)
    return s.cumsum(0) / s.sum()


def spectrum(base: nn.Module, full: nn.Module) -> None:
    before, after = block_linears(base), block_linears(full)
    deltas = {
        n: (after[n].weight - before[n].weight).detach().float().cpu() for n in before
    }
    g = torch.Generator().manual_seed(0)
    ks = [1, 4, 8, 16, 32]
    rows = [
        r"\begin{tabular}{llccccc}\toprule",
        r"Matrix & shape & " + " & ".join(f"$k={k}$" for k in ks) + r"\\\midrule",
    ]
    curves = {}
    for short in ALL:
        group = [d for n, d in deltas.items() if n.endswith(short)]
        assert len(group) == 4
        n = min(64, *group[0].shape)
        mine = torch.stack([energy(d)[:n] for d in group]).mean(0)
        noise = energy(torch.randn(group[0].shape, generator=g))[:n]
        assert mine[7] > noise[7] + 0.05  # more concentrated than noise
        curves[short] = (mine, noise)
        out, inp = group[0].shape
        values = " & ".join(
            f"{100 * float(mine[k - 1]):.0f} ({100 * float(noise[k - 1]):.0f})"
            for k in ks
        )
        rows.append(rf"\code{{{short}}} & ${out}\times{inp}$ & {values}\\")
    rows.append(r"\bottomrule\end{tabular}")
    write_table("ft_spectrum_table", rows)
    NUMBERS["QEight"] = f"{100 * float(curves['q_proj'][0][7]):.0f}"
    NUMBERS["DownEight"] = f"{100 * float(curves['down_proj'][0][7]):.0f}"

    wx, hy = 10.0, 3.6
    body = [
        rf"\draw[muted!70] (0,0) -- ({wx + 0.3},0) (0,0) -- (0,{hy + 0.3});",
        label(wx + 0.3, -0.75, "rank $k$ kept", "muted", "east"),
        label(
            0,
            hy + 0.7,
            "share of the update held by its best rank-$k$ part",
            "muted",
            "west",
        ),
    ]
    for k in (1, 8, 16, 32, 64):
        body.append(label(wx * k / 64, -0.35, str(k), "muted"))
    for v in (0.5, 1.0):
        body.append(rf"\draw[muted!25!panelbg] (0,{v * hy}) -- ({wx},{v * hy});")
        body.append(label(-0.1, v * hy, f"{100 * v:.0f}\\%", "muted", "east"))
    for i, (short, color) in enumerate(
        [("q_proj", "cQ"), ("o_proj", "cO"), ("down_proj", "cV"), (None, "muted")]
    ):
        values = curves["o_proj"][1] if short is None else curves[short][0]
        pts = [(wx * (k + 1) / 64, hy * float(v)) for k, v in enumerate(values)]
        body.append(polyline([(0, 0), *pts], color, 1.3))
        text = "random matrix" if short is None else rf"\code{{{short}}}"
        body.append(label(wx + 0.5, hy - 0.45 * i - 0.2, text, color, "west"))
    save("ft_spectrum", body)


def truncation(base, full, results: dict, new) -> None:
    """The fully fine-tuned model, with each weight update cut down to rank k."""
    before = block_linears(base)

    def cut(k: int) -> float:
        model = copy.deepcopy(full)
        with torch.no_grad():
            for name, lin in block_linears(model).items():
                w0 = before[name].weight
                U, s, Vh = torch.linalg.svd(lin.weight - w0, full_matrices=False)
                lin.weight.copy_(w0 + (U[:, :k] * s[:k]) @ Vh[:k])
        return loss_of(model, new)

    ks = [0, 1, 2, 4, 8, 16, 32, 64, 128]
    losses = [cut(k) for k in ks]
    best = results["Full"][2]
    assert all(a > b - 1e-3 for a, b in itertools.pairwise(losses))
    assert abs(losses[-1] - best) < 1e-3  # rank 128 is the whole update
    assert losses[ks.index(32)] - best < 0.06
    assert losses[ks.index(1)] - best > 0.5
    # at small ranks, training with rank k beats cutting a full update to rank k
    for key in ("One", "Two", "Four", "Eight"):
        assert results[key][2] < losses[ks.index(RANKS[key])] - 0.1
    NUMBERS["CutEight"] = f"{losses[ks.index(8)]:.2f}"
    NUMBERS["CutZero"] = f"{losses[0]:.2f}"
    NUMBERS["CutOne"] = f"{losses[1]:.2f}"
    NUMBERS["CutSixteen"] = f"{losses[ks.index(16)]:.2f}"
    NUMBERS["CutThirtyTwo"] = f"{losses[ks.index(32)]:.2f}"

    hy, step = 3.6, 1.35
    py = lambda v: hy * (v - 1.5) / (losses[0] - 1.5)
    body = [
        label(
            0,
            hy + 1.3,
            "loss on the capitals when each update is cut to rank $k$",
            "cQ",
            "west",
        ),
        label(
            0,
            hy + 0.9,
            "dots: LoRA trained from the start with that rank",
            "cV",
            "west",
        ),
    ]
    for i, (k, v) in enumerate(zip(ks, losses)):
        x = i * step
        body.append(rf"\fill[cQ!32!panelbg] ({x:.3f},0) rectangle ++(0.9,{py(v):.3f});")
        body.append(label(x + 0.45, py(v) + 0.3, f"{v:.2f}", "white"))
        body.append(label(x + 0.45, -0.3, f"$k={k}$", "muted"))
    for key, r in RANKS.items():
        x = ks.index(r) * step + 0.45
        body.append(
            rf"\filldraw[fill=cV,draw=white] ({x:.3f},{py(results[key][2]):.3f}) circle (3.2pt);"
        )
    width = len(ks) * step - 0.45
    body.append(rf"\draw[cO,dashed] (0,{py(best):.3f}) -- ({width},{py(best):.3f});")
    body.append(label(width + 0.15, py(best), f"full: {best:.2f}", "cO", "west"))
    save("ft_truncate", body)


# ---------------------------------------------------------------- run
def run() -> None:
    memory()
    choices()
    squeeze()
    outer()
    sizes()
    worked()
    gradients()
    experiment()
    (OUT / "finetune_numbers.tex").write_text(
        "% Generated by finetune_figures.py. Do not edit.\n"
        + "\n".join(
            rf"\newcommand{{\ft{k}}}{{{v}}}" for k, v in sorted(NUMBERS.items())
        )
        + "\n",
        encoding="utf-8",
    )
