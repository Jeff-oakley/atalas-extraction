"""
Memory-bounded causal attention for training on XPU.

PyTorch's XPU SDPA has no memory-efficient training kernel in this stack.
A bf16 causal forward+backward at 16k tokens falls back to the math path and
allocates the full 32-head fp32 score matrix (32 GiB). Here attention is computed one
query block at a time against the keys up to that block, and each block is
recomputed in backward (activation checkpointing). Peak memory is
O(heads x block x L) instead of O(heads x L^2).

Only valid for unpadded single sequences (batch 1, no attention mask), which
is how train_lora.py and train_fsdp.py feed the model. Registered as
attn_implementation="chunked".
"""
import os

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

BLOCK = int(os.environ.get("NER_ATTN_BLOCK", 2048))


def _block(qb, k, v, start, scale):
    n, e = qb.shape[2], k.shape[2]
    mask = torch.arange(e, device=qb.device)[None, :] <= (start + torch.arange(n, device=qb.device))[:, None]
    return F.scaled_dot_product_attention(qb, k, v, attn_mask=mask, scale=scale)


def chunked_attention(module, query, key, value, attention_mask=None, scaling=None, dropout=0.0, **kwargs):
    B, H, L, D = query.shape
    groups = H // key.shape[1]
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    outs = []
    for s in range(0, L, BLOCK):
        e = min(L, s + BLOCK)
        qb, kb, vb = query[:, :, s:e], key[:, :, :e], value[:, :, :e]
        if torch.is_grad_enabled():
            outs.append(checkpoint(_block, qb, kb, vb, s, scaling, use_reentrant=False))
        else:
            outs.append(_block(qb, kb, vb, s, scaling))
    out = torch.cat(outs, dim=2).transpose(1, 2).contiguous()  # (B, L, H, D)
    return out, None


def register():
    from transformers import AttentionInterface
    AttentionInterface.register("chunked", chunked_attention)
