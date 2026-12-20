# %% [markdown]
# # 01 · Attention and KV cache, visualized
# A `.py` file with `# %%` cells: VS Code and Jupytext open it as a notebook, and in git
# it gives a clean diff (an .ipynb stores outputs and metadata that clutter every commit).
# Nothing is trained: freshly initialized models.

# %%
import time

import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

from src.config import ModelConfig
from src.model import LabForCausalLM
from src.model.attention import attend
from src.model.positional import alibi_bias

torch.manual_seed(0)

# %% [markdown]
# ## 1. Attention weights are causal weighted averages
# With V = identity, the output of `attend` IS the weights (B, H, T, T).

# %%
T = 12
q, k = torch.randn(1, 1, T, 16), torch.randn(1, 1, T, 16)
w = attend(q, k, torch.eye(T).view(1, 1, T, T), "eager")[0, 0]

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Attention weights (lower triangular)", "ALiBi bias, head 0"),
    horizontal_spacing=0.15,
)
fig.add_trace(
    go.Heatmap(
        z=w.float().numpy(),
        colorscale="Viridis",
        colorbar={"x": 0.43, "title": "weight"},
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Heatmap(
        z=alibi_bias(8, T)[0].float().numpy(),
        colorscale="Magma",
        colorbar={"x": 1.0, "title": "bias"},
    ),
    row=1,
    col=2,
)
# Row 0 at the top, like matplotlib's imshow
fig.update_yaxes(autorange="reversed", title_text="query position")
fig.update_xaxes(title_text="key position")
fig.update_layout(width=950, height=420)
fig.show()

# %% [markdown]
# ## 2. KV cache per token: MHA vs GQA, MQA and MLA
# This is the chart that justifies three papers.

# %%
variants = {
    "MHA": {},
    "GQA (2 kv)": {"num_key_value_heads": 2},
    "MQA (1 kv)": {"num_key_value_heads": 1},
    "MLA": {"attn_type": "mla", "position_embedding_type": "rope"},
}
sizes = {}
for name, kw in variants.items():
    m = LabForCausalLM(ModelConfig(vocab_size=65, **kw))
    sizes[name] = m.kv_cache_bytes_per_token()

fig = go.Figure(go.Bar(x=list(sizes.keys()), y=list(sizes.values())))
fig.update_layout(
    title="KV cache per token, same model size",
    yaxis_title="bytes per token (bf16)",
)
fig.show()
print(sizes)

# %% [markdown]
# ## 3. Generating with and without cache gives the same result (greedy), but not the same cost

# %%
m = LabForCausalLM(
    ModelConfig(
        vocab_size=65, position_embedding_type="rope", max_position_embeddings=256
    )
).eval()
prompt = torch.zeros((1, 1), dtype=torch.long)
for use_cache in (True, False):
    t0 = time.time()
    out = m.generate(
        input_ids=prompt, max_new_tokens=200, do_sample=False, use_cache=use_cache
    )
    print(
        f"use_cache={use_cache}: {200 / (time.time() - t0):.0f} tok/s, first ids {out[0, 1:8].tolist()}"
    )

# %%
