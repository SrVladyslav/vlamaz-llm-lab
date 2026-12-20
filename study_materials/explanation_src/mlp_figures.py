"""Numbers and figures of the MLP chapter. Run through compute_numbers.py."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from draw import OUT, matrix, note, op, rnd, save

from src.config import ModelConfig
from src.model.mlp import (
    ACT2FN,
    LabGatedMLP,
    LabMLP,
    LabSparseMoE,
    default_intermediate,
    make_mlp,
)

C, DFF = 8, 6


def cfg(**kw) -> ModelConfig:
    base = {
        "vocab_size": 8,
        "hidden_size": C,
        "num_attention_heads": 2,
        "intermediate_size": DFF,
    }
    return ModelConfig(**(base | kw))


def round_weights(module: torch.nn.Module, scale: float = 0.6) -> None:
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(rnd(torch.randn_like(p) * scale))


def arrow(x0, y0, x1, y1, color="muted") -> str:
    return rf"\draw[-{{Stealth[length=2mm]}},{color},line width=0.9pt] ({x0:.3f},{y0:.3f}) -- ({x1:.3f},{y1:.3f});"


def dense(X, words) -> None:
    token = X[2:3]  # "bites"
    mlp = LabMLP(cfg(hidden_act="relu"))
    round_weights(mlp)
    up, down = mlp.up_proj.weight.detach(), mlp.down_proj.weight.detach()
    h = token @ up.T
    a = F.relu(h)
    y = a @ down.T
    with torch.no_grad():
        torch.testing.assert_close(y, mlp(token))
        whole = mlp(X[None])[0]
        torch.testing.assert_close(whole[2], y[0])  # position-wise
        torch.testing.assert_close(mlp(X.flip(0)[None])[0], whole.flip(0))

    cw, ch = 0.62, 0.42
    on = next(i for i in range(DFF) if h[0, i] > 0)
    body = [
        matrix(
            token, 0, 0, "cX", cw=cw, ch=ch, title=r"$x$ (``bites'') $1\times8$", hrow=0
        ),
        op(5.25, -0.21, r"$\cdot$"),
        matrix(
            up.T,
            5.55,
            0,
            "cQ",
            cw=cw,
            ch=ch,
            title=r"$W_{up}^{\top}$ $8\times6$",
            hcol=on,
        ),
        op(9.65, -0.21, "$=$"),
        matrix(h, 10.0, 0, "cS", cw=cw, ch=ch, title=r"$h$ $1\times6$", hcell=(0, on)),
    ]
    terms = " + ".join(
        f"({float(p):.1f})({float(q):.1f})" for p, q in zip(token[0], up[on])
    )
    body.append(note(7.0, -3.75, rf"$h_{{{on + 1}}} = {terms}$"))
    body.append(
        note(
            7.0,
            -4.2,
            rf"$\approx {float(h[0, on]):.2f}$: one neuron's answer to ``how much does this token match my pattern?''",
            color="muted",
        )
    )
    body += [
        note(
            7.0,
            -4.85,
            r"then ReLU keeps the positive entries of $h$ and sets all the others to 0:",
            color="cO",
        ),
        matrix(
            a, 0, -5.9, "cP", cw=cw, ch=ch, title=r"$a=\mathrm{ReLU}(h)$ $1\times6$"
        ),
        op(4.1, -6.11, r"$\cdot$"),
        matrix(
            down.T,
            4.45,
            -5.9,
            "cV",
            cw=cw,
            ch=ch,
            title=r"$W_{down}^{\top}$ $6\times8$",
        ),
        op(9.75, -6.11, "$=$"),
        matrix(y, 10.1, -5.9, "cO", cw=cw, ch=ch, title=r"$y$ $1\times8$"),
    ]
    save("mlp_token", body)

    # the same product, read as a weighted sum of the columns of W_down
    body, x = [], 0.0
    for i in range(DFF):
        coef = float(a[0, i])
        colour = "cV" if coef > 0 else "muted"
        body.append(note(x + 0.35, 0.45, rf"$a_{i + 1}={coef:.1f}$", color=colour))
        body.append(matrix(down[:, i : i + 1], x, 0, colour, cw=0.7, ch=ch))
        x += 1.45
        body.append(op(x - 0.38, -1.7, "$+$" if i < DFF - 1 else "$=$"))
    body.append(note(x + 0.35, 0.45, r"$y$", color="cO"))
    body.append(matrix(y.T, x, 0, "cO", cw=0.7, ch=ch, digits=1))
    body.append(
        note(
            4.4,
            -3.75,
            r"$y=\sum_i a_i\,\times$ (column $i$ of $W_{down}$). Greyed columns had $a_i=0$: that memory was not recalled.",
            color="muted",
        )
    )
    save("mlp_memory", body)
    torch.testing.assert_close(sum(a[0, i] * down[:, i] for i in range(DFF)), y[0])


def activations() -> None:
    xs = torch.linspace(-4, 3, 141)
    curves = []
    for key, colour in (("relu", "cO"), ("gelu", "cQ"), ("silu", "cV")):
        x = xs.clone().requires_grad_(True)
        y = ACT2FN[key](x)
        (grad,) = torch.autograd.grad(y.sum(), x)
        curves.append((key, colour, y.detach(), grad))

    body = []
    for panel, (title, ox, unit) in enumerate(
        (("$\\phi(x)$", 0.0, 0.75), ("$\\phi'(x)$", 8.0, 1.9))
    ):
        body.append(
            rf"\draw[muted!60] ({ox - 0.2},0)--({ox + 6.4},0) ({ox + 3.44},-0.5)--({ox + 3.44},2.6);"
        )
        for t in (-3, -2, -1, 1, 2):
            px = ox + (t + 4) * 0.86
            body.append(rf"\draw[muted!60] ({px:.3f},0.05)--({px:.3f},-0.05);")
            body.append(rf"\node[font=\tiny,text=muted] at ({px:.3f},-0.5) {{{t}}};")
        for t in (1, 2, 3) if panel == 0 else (0.5, 1):
            body.append(
                rf"\node[font=\tiny,text=muted,anchor=east] at ({ox + 3.38:.3f},{t * unit:.3f}) {{{t}}};"
            )
        body.append(note(ox + 1.2, 2.5, title))
        for key, colour, y, grad in curves:
            values = y if panel == 0 else grad
            points = [
                f"({ox + (float(a) + 4) * 0.86:.3f},{float(b) * unit:.3f})"
                for a, b in zip(xs, values)
            ]
            if key == "relu" and panel == 1:  # a jump, not a line
                zero = next(i for i, a in enumerate(xs) if a > 0)
                body.append(
                    rf"\draw[{colour},line width=1.4pt] "
                    + " -- ".join(points[:zero])
                    + ";"
                )
                body.append(
                    rf"\draw[{colour},line width=1.4pt] "
                    + " -- ".join(points[zero:])
                    + ";"
                )
            else:
                body.append(
                    rf"\draw[{colour},line width=1.4pt] " + " -- ".join(points) + ";"
                )
    for i, (label, colour) in enumerate(
        (("ReLU", "cO"), ("GELU", "cQ"), ("SiLU", "cV"))
    ):
        body.append(note(5.6 + 1.7 * i, -1.05, label, color=colour))
    save("activation_curves", body)

    points = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
    rows = [
        r"\begin{tabular}{lrrrrr}\toprule $x$ & "
        + " & ".join(f"${float(v):g}$" for v in points)
        + r"\\\midrule"
    ]
    for key, label in (
        ("relu", "ReLU"),
        ("gelu", "GELU"),
        ("gelu_pytorch_tanh", "GELU (tanh)"),
        ("silu", "SiLU"),
    ):
        x = points.clone().requires_grad_(True)
        y = ACT2FN[key](x)
        (grad,) = torch.autograd.grad(y.sum(), x)
        rows.append(
            rf"{label}: $\phi(x)$ & "
            + " & ".join(f"${float(v):.3f}$" for v in y.detach())
            + r"\\"
        )
        slope = [
            f"${float(v):.3f}$" if not (key == "relu" and float(p) == 0) else "--"
            for v, p in zip(grad, points)
        ]
        rows.append(r"\quad slope $\phi'(x)$ & " + " & ".join(slope) + r"\\")
    rows.append(r"\bottomrule\end{tabular}")
    (OUT / "activation_table.tex").write_text("\n".join(rows), encoding="utf-8")

    # the derivative formulas quoted in the text
    x = torch.linspace(-3, 3, 13, dtype=torch.float64).requires_grad_(True)
    (grad,) = torch.autograd.grad(F.silu(x).sum(), x)
    torch.testing.assert_close(grad, x.sigmoid() * (1 + x * (1 - x.sigmoid())))
    (grad,) = torch.autograd.grad(F.gelu(x).sum(), x)
    normal = torch.distributions.Normal(0.0, 1.0)
    torch.testing.assert_close(grad, normal.cdf(x) + x * normal.log_prob(x).exp())


def gated(X, words) -> None:
    token = X[2:3]
    mlp = LabGatedMLP(cfg(hidden_act="silu", mlp_type="gated"))
    round_weights(mlp)
    gate = token @ mlp.gate_proj.weight.T.detach()
    act = F.silu(gate)
    up = token @ mlp.up_proj.weight.T.detach()
    y = (act * up) @ mlp.down_proj.weight.T.detach()
    with torch.no_grad():
        torch.testing.assert_close(y, mlp(token))

    cw, left = 0.95, 0.0
    rows = [
        (gate, "cS", r"$g = xW_{gate}^{\top}$"),
        (act, "cQ", r"$\mathrm{SiLU}(g)$: the gate"),
        (up, "cV", r"$u = xW_{up}^{\top}$: the content"),
        (act * up, "cO", r"$\mathrm{SiLU}(g)\odot u$"),
    ]
    body = []
    for i, (values, colour, label) in enumerate(rows):
        yy = -0.75 * i - (0.45 if i == 3 else 0)
        body.append(matrix(values, left, yy, colour, cw=cw, digits=2))
        body.append(note(left - 0.15, yy - 0.23, label, "east", colour))
    body.append(op(left - 0.0, -1.52, ""))
    body.append(rf"\draw[muted] ({left},-2.33) -- ({left + 6 * cw},-2.33);")
    body.append(
        note(left + 6 * cw + 0.2, -2.33, r"$\odot$: cell by cell", "west", "muted")
    )
    body.append(arrow(left + 3 * cw, -3.22, left + 3 * cw, -4.0))
    body.append(
        note(
            left + 3 * cw + 0.15,
            -3.6,
            r"$\times\,W_{down}^{\top}$ $(6\times8)$",
            "west",
            "cV",
        )
    )
    body.append(matrix(y, left - cw, -4.1, "cO", cw=cw, digits=2))
    body.append(note(left - cw - 0.15, -4.33, r"$y$", "east", "cO"))
    save("gated_numbers", body)


def moe(X, words) -> None:
    conf = cfg(
        hidden_act="silu",
        mlp_type="moe",
        num_local_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=6,
    )
    layer = LabSparseMoE(conf)
    round_weights(layer)
    with torch.no_grad():
        out = layer(X[None])[0]
        logits = X @ layer.gate.weight.T
        probs = F.softmax(logits, -1)
        top_p, top_i = probs.topk(2, -1)
        weights = top_p / top_p.sum(-1, keepdim=True)
        experts = [layer.experts[e](X) for e in range(4)]
        manual = torch.stack(
            [
                sum(weights[t, s] * experts[int(top_i[t, s])][t] for s in range(2))
                for t in range(5)
            ]
        )
    torch.testing.assert_close(out, manual)
    load = torch.bincount(top_i.flatten(), minlength=4).float() / top_i.numel()
    mean_p = probs.mean(0)
    aux = 4 * (load * mean_p).sum()
    torch.testing.assert_close(aux, layer.aux_loss)
    torch.testing.assert_close(load, layer.last_load)

    dense_w = torch.zeros(5, 4).scatter(1, top_i, weights)
    blank = (dense_w == 0).tolist()
    names = [f"$E_{i}$" for i in range(1, 5)]
    body = [
        matrix(
            logits,
            0,
            0,
            "cS",
            rows=words,
            cols=names,
            title=r"router scores $xW_r^{\top}$",
            cw=0.75,
        ),
        arrow(3.1, -1.15, 4.35, -1.15),
        note(3.72, -0.85, "softmax", color="muted"),
        matrix(
            probs,
            4.45,
            0,
            "cO",
            cols=names,
            title=r"$p$ (rows sum to 1)",
            cw=0.75,
            digits=2,
            vmax=1.0,
        ),
        arrow(7.55, -1.15, 8.6, -1.15),
        note(8.08, -0.85, "top 2,", color="muted"),
        note(8.08, -1.45, "rescale", color="muted"),
        matrix(
            dense_w,
            8.7,
            0,
            "cP",
            cols=names,
            title=r"weights $w$",
            cw=0.75,
            digits=2,
            vmax=1.0,
        ),
    ]
    for t in range(5):
        for e in range(4):
            if blank[t][e]:
                body.append(
                    rf"\fill[maskfill] ({8.7 + e * 0.75:.3f},{-t * 0.46:.3f}) rectangle ++(0.75,-0.46);"
                )
                body.append(
                    rf"\node[font=\scriptsize,text=muted] at ({8.7 + (e + 0.5) * 0.75:.3f},{-(t + 0.5) * 0.46:.3f}) {{--}};"
                )
    body += [
        matrix(load[None], 8.7, -2.75, "cK", cw=0.75, digits=2, vmax=1.0),
        note(
            8.55, -2.98, r"load $f_e$ (share of the $5\times2$ choices)", "east", "cK"
        ),
        matrix(mean_p[None], 8.7, -3.35, "cO", cw=0.75, digits=2, vmax=1.0),
        note(8.55, -3.58, r"mean probability $P_e$", "east", "cO"),
        note(
            5.9,
            -4.3,
            rf"$\mathrm{{aux}} = E\sum_e f_e P_e = 4\times {float((load * mean_p).sum()):.4f} = {float(aux):.3f}$",
        ),
    ]
    save("moe_router", body)

    t = 2
    a, b = int(top_i[t, 0]), int(top_i[t, 1])
    wa, wb = float(weights[t, 0]), float(weights[t, 1])
    body = [
        matrix(experts[a][t][None], 0, 0, "cQ", cw=0.82, digits=2),
        note(-0.15, -0.23, rf"$E_{a + 1}(x)$ \; $\times\,{wa:.2f}$", "east", "cQ"),
        matrix(experts[b][t][None], 0, -0.65, "cP", cw=0.82, digits=2),
        note(-0.15, -0.88, rf"$E_{b + 1}(x)$ \; $\times\,{wb:.2f}$", "east", "cP"),
        rf"\draw[muted] (0,-1.3) -- ({8 * 0.82},-1.3);",
        matrix(out[t][None], 0, -1.45, "cO", cw=0.82, digits=2),
        note(-0.15, -1.68, "output for ``bites''", "east", "cO"),
    ]
    save("moe_combine", body)

    # k = 1: the renormalized weight is always 1, so the task loss cannot reach the router
    one = LabSparseMoE(cfg(mlp_type="moe", num_local_experts=4, num_experts_per_tok=1))
    one(X[None]).pow(2).sum().backward()
    assert float(one.gate.weight.grad.abs().max()) < 1e-6
    two = LabSparseMoE(cfg(mlp_type="moe", num_local_experts=4, num_experts_per_tok=2))
    two(X[None]).pow(2).sum().backward()
    assert float(two.gate.weight.grad.abs().max()) > 1e-3
    one.zero_grad()
    one(X[None])
    one.aux_loss.backward()
    assert float(one.gate.weight.grad.abs().max()) > 1e-4
    # k = E: every expert is always used, so aux is exactly 1
    every = LabSparseMoE(
        cfg(mlp_type="moe", num_local_experts=4, num_experts_per_tok=4)
    )
    every(X[None])
    torch.testing.assert_close(every.aux_loss, torch.tensor(1.0))


def sizes() -> None:
    base = {"vocab_size": 8, "hidden_size": 128, "num_attention_heads": 4}
    dense_cfg = ModelConfig(**base)
    gated_cfg = ModelConfig(**base, mlp_type="gated")
    moe_cfg = ModelConfig(**base, mlp_type="moe")
    assert (default_intermediate(dense_cfg), default_intermediate(gated_cfg)) == (
        512,
        344,
    )

    def count(m):
        return sum(p.numel() for p in m.parameters())

    n_dense, n_gated, n_moe = (
        count(make_mlp(c)) for c in (dense_cfg, gated_cfg, moe_cfg)
    )
    assert (n_dense, n_gated) == (131072, 132096)
    moe_layer = make_mlp(moe_cfg)
    expert = count(moe_layer.experts[0])
    assert (expert, n_moe, count(moe_layer.gate)) == (66048, 4 * 66048 + 512, 512)
    rows = [
        r"\begin{tabular}{llrr}\toprule \code{mlp_type} & inner size & parameters & used per token\\\midrule",
        rf"\code{{mlp}} & $4C=512$ & {n_dense:,} & {n_dense:,}\\",
        rf"\code{{gated}} & $8C/3\to344$ & {n_gated:,} & {n_gated:,}\\",
        rf"\code{{moe}} ($E=4$, $k=2$) & $4\times172$ & {n_moe:,} & {2 * expert + 512:,}\\",
        r"\bottomrule\end{tabular}",
    ]
    (OUT / "mlp_sizes.tex").write_text(
        "\n".join(rows).replace(",", r"\,"), encoding="utf-8"
    )


def run(X: torch.Tensor, words: list[str]) -> None:
    torch.manual_seed(11)
    dense(X, words)
    activations()
    gated(X, words)
    moe(X, words)
    sizes()
