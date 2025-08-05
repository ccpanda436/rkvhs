import torch
from typing import Optional
from .config import MoBAConfig
from moba.moba_efficient import moba_attn_varlen
from flash_attn import flash_attn_func, flash_attn_with_kvcache


def hf_to_fa(x: torch.Tensor):
    """
    Args:
        x (torch.Tensor): [batch, heads, seqlen, head_dim]

    Returns:
        torch.Tensor: [batch * seqlen, heads, head_dim]
    """
    return x.permute(0, 2, 1, 3).reshape(-1, x.shape[1], x.shape[3])


def fa_to_hf(x: torch.Tensor, batch: int):
    """
    Args:
        x (torch.Tensor): [batch * seqlen, heads, head_dim]

    Returns:
        torch.Tensor: [batch, heads, seqlen, head_dim]
    """
    return x.view(batch, -1, x.shape[1], x.shape[2]).permute(0, 2, 1, 3)


def moba_layer(
    q: torch.Tensor,                # [bsz, n_heads, q_len, head_dim]
    k_cache: torch.Tensor,          # [bsz, n_heads, max_seq_len, head_dim]
    v_cache: torch.Tensor,          # [bsz, n_heads, max_seq_len, head_dim]
    k: Optional[torch.Tensor] = None,   # [bsz, n_heads, 1, head_dim] or None
    v: Optional[torch.Tensor] = None,   # [bsz, n_heads, 1, head_dim] or None
    cache_seqlens: Optional[torch.Tensor] = None, # [bsz]
    causal: bool = True,
    moba_config: Optional[MoBAConfig] = None,
    **kwargs
) -> torch.Tensor:
    """
    MoBA注意力层，接口与flash_attn_with_kvcache一致，支持KV cache。
    prefill和decode阶段都用MoBA稀疏机制。
    Args:
        q: [bsz, q_len, n_heads,head_dim]
        k_cache, v_cache: [bsz, n_heads, max_seq_len, head_dim]
        k, v: [bsz, n_heads, 1, head_dim] or None
        cache_seqlens: [bsz]
        causal: 是否因果
        moba_config: MoBAConfig
    Returns:
        attn_output: [bsz, n_heads, q_len, head_dim]
    """
    bsz, q_len, n_heads, head_dim = q.shape
    device = q.device
    if moba_config is None:
        raise ValueError("moba_config 不能为空，必须包含 moba_chunk_size 和 moba_topk")
    # prefill和decode都用MoBA
    q_fa = q.reshape(-1, n_heads, head_dim)
    k_fa = k_cache.reshape(-1, n_heads, head_dim)
    v_fa = v_cache.reshape(-1, n_heads, head_dim)
    cu_seqlens = torch.arange(0, (bsz+1)*q_len, q_len, device=device, dtype=torch.int32)
    max_seqlen = q_len
    out = moba_attn_varlen(
        q=q_fa,
        k=k_fa,
        v=v_fa,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        moba_chunk_size=moba_config.moba_chunk_size,
        moba_topk=moba_config.moba_topk,
    )
    out = out.view(bsz, q_len, n_heads, head_dim).permute(0, 2, 1, 3)
    return out