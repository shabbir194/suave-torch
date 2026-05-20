import torch
import torch.nn as nn


class UncertaintyChannel(nn.Module):
    """
    SUAVE Core Component 2: Uncertainty Channel

    A dedicated parallel pathway that carries uncertainty signals
    from the attention layer all the way through to the output.

    In standard transformers, uncertainty generated at the attention
    layer is silently discarded — averaged out in the residual stream.
    This module gives uncertainty a dedicated survival path.

    The key insight: LLMs internally know when they are uncertain
    (proven by CLAP research) but that signal never reaches the output.
    This channel fixes that.
    """

    def __init__(self, embed_dim):
        super().__init__()

        # Small network that refines the raw uncertainty signal
        self.uncertainty_accumulator = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

        # Projects uncertainty into embedding space for residual injection
        self.uncertainty_projector = nn.Linear(1, embed_dim)

        # Learned hedge threshold
        self.hedge_threshold = nn.Parameter(torch.tensor(0.5))

    def forward(self, uncertainty_signal, hidden_states):
        """
        Args:
            uncertainty_signal: (B, T, 1) from SparseSelectiveAttention
            hidden_states: (B, T, embed_dim) from attention output
        Returns:
            modulated_hidden: (B, T, embed_dim)
            refined_uncertainty: (B, T, 1)
        """
        # Refine raw uncertainty signal
        refined_uncertainty = self.uncertainty_accumulator(uncertainty_signal)

        # Project into embedding space
        uncertainty_embedding = self.uncertainty_projector(refined_uncertainty)

        # Inject uncertainty into residual stream
        # This is the survival pathway — uncertainty now flows with main signal
        modulated_hidden = hidden_states + uncertainty_embedding

        return modulated_hidden, refined_uncertainty
