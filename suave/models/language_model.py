import torch
import torch.nn as nn
from suave.models.block import SUAVEBlock
from suave.models.config import SUAVEConfig


class SUAVELanguageModel(nn.Module):
    """
    SUAVE Language Model — Full implementation.

    A complete language model built entirely around the SUAVE algorithm.
    Every layer uses SparseSelectiveAttention + UncertaintyChannel.

    Key difference from standard transformers:
    - Returns both logits AND uncertainty scores per token
    - Uncertainty accumulates across all layers
    - Final logits are modulated by total uncertainty
    - High uncertainty tokens are automatically hedged

    Usage:
        config = SUAVEConfig(vocab_size=10000, embed_dim=256)
        model = SUAVELanguageModel(config)
        logits, uncertainty = model(input_ids)
    """

    def __init__(self, config: SUAVEConfig):
        super().__init__()
        self.config = config

        # Token and position embeddings
        self.token_embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.embed_dim)
        self.embedding_dropout = nn.Dropout(config.dropout)

        # Stack of SUAVE blocks
        self.blocks = nn.ModuleList([
            SUAVEBlock(config) for _ in range(config.num_layers)
        ])

        self.norm = nn.LayerNorm(config.embed_dim)

        # Output head
        self.output_head = nn.Linear(config.embed_dim, config.vocab_size)

        # Uncertainty gate — modulates final logits
        self.uncertainty_gate = nn.Linear(1, config.vocab_size)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, token_ids):
        """
        Args:
            token_ids: (B, T) integer token indices
        Returns:
            logits: (B, T, vocab_size)
            uncertainty: (B, T, 1) per token uncertainty in [0, 1]
        """
        B, T = token_ids.shape
        assert T <= self.config.max_seq_len, (
            f"Sequence length {T} exceeds max_seq_len {self.config.max_seq_len}"
        )

        # Embeddings
        positions = torch.arange(T, device=token_ids.device).unsqueeze(0)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)
        x = self.embedding_dropout(x)

        # Accumulate uncertainty across all layers
        total_uncertainty = torch.zeros(B, T, 1, device=token_ids.device)

        for block in self.blocks:
            x, layer_uncertainty = block(x)
            total_uncertainty = total_uncertainty + layer_uncertainty

        # Average uncertainty across layers
        total_uncertainty = total_uncertainty / len(self.blocks)

        x = self.norm(x)
        logits = self.output_head(x)

        # Modulate logits by accumulated uncertainty
        # High uncertainty flattens the distribution — model is less decisive
        uncertainty_adjustment = self.uncertainty_gate(total_uncertainty)
        logits = logits - uncertainty_adjustment * total_uncertainty

        return logits, total_uncertainty

    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Total parameters    : {total:,}")
        print(f"Trainable parameters: {trainable:,}")
        return total
