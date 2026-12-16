from .cache import KVCache
from .modeling import CausalLMOutput, LabForCausalLM, LabModel

""" 
Karpathy sanity check: initial loss ~ ln(vocab_size)

python -c "
import torch
from src.config import ModelConfig
from src.model import LabForCausalLM
m = LabForCausalLM(ModelConfig(vocab_size=65))
ids = torch.randint(0, 65, (2, 16))
out = m(ids, labels=ids)
print(out.logits.shape, round(out.loss.item(), 2), 'estimated ~', round(__import__('math').log(65), 2))
print([k for k in m.state_dict()][:6])
"
"""


__all__ = ["KVCache", "CausalLMOutput", "LabForCausalLM", "LabModel"]
