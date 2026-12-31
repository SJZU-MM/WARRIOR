from math import sqrt
import torch
import torch.nn as nn
from collections import OrderedDict

class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)
class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)

class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=True, attn_mask=self.attn_mask)

    def forward(self, x: torch.Tensor):
        attn_output, attn_output_weights = self.attention(self.ln_1(x))
        x = x + attn_output
        x = x + self.mlp(self.ln_2(x))
        return x, attn_output_weights
class Transformer(nn.Module):
    def __init__(self, config, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = config.hidden_dim
        self.layers = config.n_layer
        self.heads=config.nheads
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(self.width, self.heads, attn_mask) for _ in range(self.layers)])

    def forward(self, x: torch.Tensor):
        if x.shape[2] == 512:
            attn_weights = []
            for blk in self.resblocks:
                x, weights = blk(x)
                attn_weights.append(weights)
            attn_weights = torch.stack(attn_weights)
            return x, attn_weights
        else:
            for blk in self.resblocks:
                x, attn = blk(x)
            return x,attn