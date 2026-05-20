import torch
import torch.nn as nn
from suave.core.attention import SparseSelectiveAttention
from suave.core.uncertainty import UncertaintyChannel


class SUAVEBlock(nn.Module):
    """
    One complete SUAVE Transformer Block.

    Combines:
    - SparseSelectiveAttention (entropy-based uncertainty gating)
    - UncertaintyChannel (dedicated uncertainty survival pathway)
    - Standard feedforward network
    - Residual connections + LayerNorm

    The uncertainty signal flows through every block and accumulates
    across all layers, giving the final output a rich picture of
    where the model is and is not confident.
    """

    def __init__(self, config):
        super().__init__()

        self.attention = SparseSelectiveAttention(
            embed_dim=config.embed_dim,
            num_heads=config.num_heads,
            sparsity_threshold=config.sparsity_threshold
        )

        self.uncertainty_channel = UncertaintyChannel(
            embed_dim=config.embed_dim
        )

        self.ff = nn.Sequential(
            nn.Linear(config.embed_dim, config.ff_dim),
            nn.GELU(),
            nn.Linear(config.ff_dim, config.embed_dim)
        )

        self.norm1 = nn.LayerNorm(config.embed_dim)
        self.norm2 = nn.LayerNorm(config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        """
        Args:
            x: (B, T, embed_dim)
        Returns:
            x: (B, T, embed_dim)
            uncertainty: (B, T, 1)
        """
        # Step 1 - Sparse attention with uncertainty signal
        attn_out, uncertainty_signal = self.attention(self.norm1(x))

        # Step 2 - Route uncertainty through dedicated channel
        attn_out, refined_uncertainty = self.uncertainty_channel(
            uncertainty_signal, attn_out
        )

        # Step 3 - Residual connection
        x = x + self.dropout(attn_out)

        # Step 4 - Feedforward + residual
        x = x + self.dropout(self.ff(self.norm2(x)))

        return x, refined_uncertainty
