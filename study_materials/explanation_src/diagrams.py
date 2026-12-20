"""The full-page architecture diagram of each model, with the real sizes from its paper."""

from __future__ import annotations

from draw import save

SPECS = {
    "t2017": {
        "vocab": "37\\,000",
        "C": 512,
        "H": 8,
        "Hkv": 8,
        "d": 64,
        "ff": 2048,
        "act": "ReLU",
        "L": 6,
        "rope": False,
        "post": True,
        "sinus": True,
        "tied": True,
        "mlp": "dense",
        "norm": "LayerNorm",
    },
    "gemma": {
        "vocab": "256\\,128",
        "C": 2048,
        "H": 8,
        "Hkv": 1,
        "d": 256,
        "ff": 16384,
        "act": "GELU",
        "L": 18,
        "rope": True,
        "post": False,
        "sinus": False,
        "tied": True,
        "mlp": "gated",
        "norm": "RMSNorm",
    },
    "llama": {
        "vocab": "128\\,000",
        "C": 4096,
        "H": 32,
        "Hkv": 8,
        "d": 128,
        "ff": 14336,
        "act": "SiLU",
        "L": 32,
        "rope": True,
        "post": False,
        "sinus": False,
        "tied": False,
        "mlp": "gated",
        "norm": "RMSNorm",
    },
    "deepseek": {
        "vocab": "V",
        "C": 5120,
        "H": 128,
        "Hkv": None,
        "d": 128,
        "ff": 1536,
        "act": "SiLU",
        "L": 60,
        "rope": True,
        "post": False,
        "sinus": False,
        "tied": False,
        "mlp": "moe",
        "norm": "RMSNorm",
    },
}


class Flow:
    """Boxes stacked from top to bottom, with the tensor shape written on each arrow."""

    def __init__(self):
        self.body: list[str] = []
        self.y = 0.0

    def box(self, x, y, w, text, color, h=0.66, dashed=False):
        dash = ",dashed" if dashed else ""
        self.body.append(
            rf"\node[draw={color},fill={color}!18!panelbg,rounded corners=2pt,minimum width={w}cm,"
            rf"minimum height={h}cm,align=center,font=\scriptsize,text=white,inner sep=1pt{dash}] at ({x:.3f},{y:.3f}) {{{text}}};"
        )

    def line(self, points, color="muted", head=True):
        tip = r"-{Stealth[length=1.8mm]}," if head else ""
        path = " -- ".join(f"({x:.3f},{y:.3f})" for x, y in points)
        self.body.append(rf"\draw[{tip}{color},line width=0.8pt] {path};")

    def text(self, x, y, text, color="muted", anchor="west", font=r"\tiny"):
        self.body.append(
            rf"\node[anchor={anchor},font={font},text={color},align=left] at ({x:.3f},{y:.3f}) {{{text}}};"
        )

    def step(self, text, color, shape="", w=8.6, gap=0.46, h=0.66, x=0.0):
        """One full-width box below the current one, joined by an arrow."""
        top = self.y - gap
        self.line([(x, self.y), (x, top)])
        if shape:
            self.text(x + 0.12, self.y - gap / 2, shape)
        self.box(x, top - h / 2, w, text, color, h)
        self.y = top - h

    def plus(self, gap=0.34):
        top = self.y - gap
        self.line([(0, self.y), (0, top)])
        self.body.append(
            rf"\node[circle,draw=white,inner sep=0pt,minimum size=4.6mm,font=\footnotesize,text=white] at (0,{top - 0.23:.3f}) {{$+$}};"
        )
        self.y = top - 0.46
        return top - 0.23

    def residual(self, from_y, to_y):
        self.line([(0, from_y), (-5.6, from_y), (-5.6, to_y), (-0.24, to_y)], "cP")
        self.text(-5.66, (from_y + to_y) / 2, "residual", "cP", "east")


def classic_attention(f: Flow, s: dict) -> None:
    H, Hkv, d, C = s["H"], s["Hkv"], s["d"], s["C"]
    split = f.y - 0.3
    f.line([(0, f.y), (0, split)], head=False)
    top = split - 0.3
    columns = [(-3.3, "cQ", "Q", H), (0.0, "cK", "K", Hkv), (3.3, "cV", "V", Hkv)]
    for x, color, name, n in columns:
        f.line([(0, split), (x, split), (x, top)])
        f.box(
            x,
            top - 0.45,
            3.0,
            rf"$W_{name.lower()}$: ${C}\to{n}\times{d}$\\{name}: $(B,{n},T,{d})$",
            color,
            0.9,
        )
    y = top - 0.9
    if s["rope"]:
        f.line([(-3.3, y), (-3.3, y - 0.3)])
        f.line([(0, y), (0, y - 0.3)])
        f.box(
            -1.65,
            y - 0.6,
            6.3,
            r"RoPE: rotate $\qv$ and $\kv$ by their position",
            "cP",
            0.6,
        )
        y -= 0.9
    else:
        y -= 0.1
    f.line([(0, y), (0, y - 0.32)])
    f.line([(3.3, top - 0.9), (3.3, y - 0.32)])
    f.box(
        1.65,
        y - 0.66,
        6.3,
        rf"KV cache: append $\rightarrow$ $(B,{Hkv},T_k,{d})$ for $\kv$ and $\vv$",
        "cK",
        0.66,
        dashed=True,
    )
    y -= 0.99
    if H != Hkv:
        f.line([(1.65, y), (1.65, y - 0.3)])
        f.box(
            1.65,
            y - 0.62,
            6.3,
            rf"repeat each K/V head {H // Hkv} times $\rightarrow$ $(B,{H},T_k,{d})$",
            "cK",
            0.62,
        )
        y -= 0.93
    join = y - 0.36
    f.line(
        [(-3.3, top - 0.9 if not s["rope"] else top - 1.8), (-3.3, join), (-2.3, join)],
        head=False,
    )
    f.line([(1.65, y), (1.65, join), (0, join)], head=False)
    f.line([(-2.3, join), (0, join)], head=False)
    f.y = join
    f.step(
        rf"$\mathrm{{softmax}}(\Qm\Km^{{\top}}/\sqrt{{{d}}}+\mathrm{{mask}})\,\Vm$",
        "cO",
        gap=0.3,
    )
    f.step(
        rf"concatenate {H} heads, then $W_o$: ${H * d}\to{C}$",
        "cO",
        rf"$(B,{H},T,{d})$",
    )


def latent_attention(f: Flow, s: dict) -> None:
    C = s["C"]
    split = f.y - 0.3
    f.line([(0, f.y), (0, split)], head=False)
    top = split - 0.3
    for x in (-2.8, 2.8):
        f.line([(0, split), (x, split), (x, top)])
    f.box(-2.8, top - 0.36, 4.8, rf"query down: ${C}\to 1536$", "cQ", 0.72)
    f.box(
        2.8,
        top - 0.36,
        4.8,
        rf"K/V down: ${C}\to 512$ ($c$) $+\,64$ ($\kv^R$)",
        "cK",
        0.72,
    )
    y = top - 0.72
    f.line([(-2.8, y), (-2.8, y - 0.3)])
    f.line([(2.8, y), (2.8, y - 0.3)])
    f.box(
        -2.8,
        y - 0.75,
        4.8,
        r"query up: $1536\to 128\times(128+64)$\\$\qv^C$ and $\qv^R$",
        "cQ",
        0.9,
    )
    f.box(
        2.8,
        y - 0.75,
        4.8,
        r"RMSNorm on $c$\\KV cache: $c$ (512) and $\kv^R$ (64) per token",
        "cK",
        0.9,
        dashed=True,
    )
    y -= 1.2
    f.line([(2.8, y), (2.8, y - 0.3)])
    f.box(2.8, y - 0.66, 4.8, r"K/V up: $512\to 128\times(128+128)$", "cV", 0.72)
    y -= 1.02
    f.line([(2.8, y), (2.8, y - 0.3)])
    f.line([(-2.8, y + 1.02), (-2.8, y - 0.3)])
    f.box(
        0.0,
        y - 0.62,
        10.4,
        r"RoPE on $\qv^R$ and $\kv^R$ only; then $\qv=[\qv^C\,|\,\qv^R]$, $\kv=[\kv^C\,|\,\kv^R]$",
        "cP",
        0.62,
    )
    f.y = y - 0.93
    f.step(
        r"$\mathrm{softmax}(\Qm\Km^{\top}/\sqrt{128+64}+\mathrm{mask})\,\Vm$",
        "cO",
        gap=0.3,
    )
    f.step(
        rf"concatenate 128 heads, then $W_o$: $16384\to{C}$", "cO", r"$(B,128,T,128)$"
    )


def feed_forward(f: Flow, s: dict) -> None:
    C, ff, act = s["C"], s["ff"], s["act"]
    if s["mlp"] == "dense":
        f.step(rf"$W_1x+b_1$: ${C}\to{ff}$", "cK", rf"$(B,T,{C})$")
        f.step(act, "cO", rf"$(B,T,{ff})$", w=3.0, gap=0.36, h=0.52)
        f.step(rf"$W_2x+b_2$: ${ff}\to{C}$", "cV", rf"$(B,T,{ff})$", gap=0.36)
        return
    split = f.y - 0.3
    f.line([(0, f.y), (0, split)], head=False)
    top = split - 0.3
    for x in (-2.6, 2.6):
        f.line([(0, split), (x, split), (x, top)])
    if s["mlp"] == "gated":
        f.box(
            -2.6,
            top - 0.36,
            4.4,
            rf"$W_{{gate}}$: ${C}\to{ff}$, then {act}",
            "cQ",
            0.72,
        )
        f.box(2.6, top - 0.36, 4.4, rf"$W_{{up}}$: ${C}\to{ff}$", "cV", 0.72)
        merge = rf"$\odot$ \; element by element $(B,T,{ff})$"
    else:
        f.box(
            -2.6,
            top - 0.45,
            4.4,
            r"2 shared experts\\SwiGLU, inner size 1536",
            "cV",
            0.9,
        )
        f.box(
            2.6,
            top - 0.45,
            4.4,
            r"router: top 6 of 160 routed experts\\SwiGLU, inner size 1536",
            "cS",
            0.9,
        )
        merge = r"add the shared outputs and the 6 weighted expert outputs"
    y = top - (0.72 if s["mlp"] == "gated" else 0.9)
    join = y - 0.3
    for x in (-2.6, 2.6):
        f.line([(x, y), (x, join), (0, join)], head=False)
    f.y = join
    f.step(merge, "cO", gap=0.3, w=8.6)
    if s["mlp"] == "gated":
        f.step(rf"$W_{{down}}$: ${ff}\to{C}$", "cV", gap=0.36)


def diagram(key: str) -> None:
    s = SPECS[key]
    C = s["C"]
    f = Flow()
    f.box(0, -0.3, 8.6, r"token ids of ``the dog bites a man''", "cX", 0.6)
    f.y = -0.6
    f.step(rf"embedding table, ${s['vocab']}\times{C}$", "cX", r"$(B,T)$")
    if s["sinus"]:
        f.step(
            rf"$\times\sqrt{{{C}}}$, then add the sinusoidal position vectors",
            "cP",
            rf"$(B,T,{C})$",
        )
    layer_top = f.y - 0.16
    before_attention = f.y - 0.66
    f.line([(0, f.y), (0, before_attention)], head=False)
    f.text(0.12, f.y - 0.42, rf"$x:(B,T,{C})$")
    f.y = before_attention
    if not s["post"]:
        f.step(s["norm"], "cS", w=3.4, gap=0.3, h=0.52)
    (latent_attention if s["mlp"] == "moe" else classic_attention)(f, s)
    y_plus = f.plus()
    f.residual(before_attention, y_plus)
    if s["post"]:
        f.step("LayerNorm", "cS", w=3.4, gap=0.3, h=0.52)
    before_mlp = f.y - 0.26
    f.line([(0, f.y), (0, before_mlp)], head=False)
    f.y = before_mlp
    if not s["post"]:
        f.step(s["norm"], "cS", w=3.4, gap=0.3, h=0.52)
    feed_forward(f, s)
    y_plus = f.plus()
    f.residual(before_mlp, y_plus)
    if s["post"]:
        f.step("LayerNorm", "cS", w=3.4, gap=0.3, h=0.52)
    layer_bottom = f.y - 0.22
    f.body.insert(
        0,
        rf"\draw[muted,dashed,rounded corners=4pt] (-6.75,{layer_top:.3f}) rectangle (6.3,{layer_bottom:.3f});",
    )
    f.text(
        6.45,
        (layer_top + layer_bottom) / 2,
        rf"one layer\\$\times\,{s['L']}$",
        "white",
        font=r"\footnotesize",
    )
    f.y -= 0.22
    f.line([(0, f.y + 0.22), (0, f.y)], head=False)
    if not s["post"]:
        f.step("final " + s["norm"], "cS", w=3.4, gap=0.3, h=0.52)
    head = "shares the embedding table" if s["tied"] else "its own matrix"
    if key == "deepseek":
        head = "output head"
    f.step(rf"$W_{{head}}$: ${C}\to {s['vocab']}$ \;({head})", "cV", rf"$(B,T,{C})$")
    f.step(
        r"softmax $\rightarrow$ probability of each possible next token",
        "cO",
        rf"$(B,T,{s['vocab']})$",
    )
    save(f"{key}_diagram", f.body)


def run() -> None:
    for key in SPECS:
        diagram(key)
