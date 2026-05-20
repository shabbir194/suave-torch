import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SparseSelectiveAttention(nn.Module):
    """
    SUAVE Core Component 1: Sparse Selective Attention

    Replaces standard softmax attention with entropy-based uncertainty gating.
    Instead of always blending all tokens (softmax forced blending),
    this module measures the entropy of the attention distribution.

    High entropy = flat distribution = uncertain = abstain signal raised
    Low entropy  = peaked distribution = confident = normal attention

    This is the architectural fix for the softmax bottleneck problem.
    """

    def __init__(self, embed_dim, num_heads, sparsity_threshold=0.1):
        super().__init__()

        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.sparsity_threshold = sparsity_threshold

        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)
        self.W_o = nn.Linear(embed_dim, embed_dim)

    def entropy_based_uncertainty(self, attn_weights):
        """
        Compute normalized entropy of attention distribution.
        Returns sparse attention weights and per-token uncertainty scores.
        """
        T = attn_weights.shape[-1]

        # Entropy: H = -sum(p * log(p))
        entropy = -(attn_weights * torch.log(attn_weights + 1e-9)).sum(dim=-1, keepdim=True)

        # Normalize to [0, 1] range
        max_entropy = math.log(T + 1e-9)
        normalized_entropy = entropy / max_entropy

        # Sparse gate: zero out attention when uncertainty too high
        uncertainty_mask = (normalized_entropy > 0.7).float()
        sparse_attn = attn_weights * (1 - uncertainty_mask)

        # Renormalize surviving weights
        weight_sum = sparse_attn.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        sparse_attn = sparse_attn / weight_sum

        return sparse_attn, normalized_entropy

    def forward(self, x):
        """
        Args:
            x: (B, T, embed_dim)
        Returns:
            out: (B, T, embed_dim)
            uncertainty: (B, T, 1) — per token uncertainty score
        """
        B, T, C = x.shape

        Q = self.W_q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)

        sparse_attn, uncertainty = self.entropy_based_uncertainty(attn_weights)

        out = torch.matmul(sparse_attn, V)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.W_o(out)

        # Average uncertainty across all heads
        uncertainty = uncertainty.mean(dim=1)  # (B, T, 1)

        return out, uncertainty
