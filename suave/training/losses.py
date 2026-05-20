import torch
import torch.nn as nn
import torch.nn.functional as F


class SUAVELoss(nn.Module):
    """
    SUAVE Dual Loss Function.

    Combines two objectives:

    1. Language Modeling Loss (CrossEntropy)
       Standard next-token prediction loss.
       Trains the model to be fluent and coherent.

    2. Uncertainty Separation Loss (MSE)
       Novel SUAVE addition.
       Trains the uncertainty channel to correctly assign
       low uncertainty to predictable inputs and
       high uncertainty to unpredictable inputs.

    The combination ensures the model is simultaneously
    learning to generate text AND learning to know
    when it does not know something.
    """

    def __init__(self, uncertainty_loss_weight=1.5, vocab_size=1000):
        super().__init__()
        self.uncertainty_loss_weight = uncertainty_loss_weight
        self.vocab_size = vocab_size
        self.ce_loss = nn.CrossEntropyLoss()

    def language_model_loss(self, logits, targets):
        """
        Standard cross entropy loss for next token prediction.
        logits:  (B, T, vocab_size)
        targets: (B, T)
        """
        return self.ce_loss(
            logits.reshape(-1, self.vocab_size),
            targets.reshape(-1)
        )

    def uncertainty_separation_loss(self, uncertainty, labels):
        """
        Trains uncertainty channel to separate confident vs uncertain inputs.
        uncertainty: (B, T, 1)
        labels:      (B,) — 0 for confident, 1 for uncertain
        """
        avg_uncertainty = uncertainty.mean(dim=1).squeeze(-1)
        labels_float = labels.float().to(uncertainty.device)
        return F.mse_loss(avg_uncertainty, labels_float)

    def forward(self, logits, targets, uncertainty, labels):
        """
        Compute combined SUAVE loss.

        Returns:
            total_loss: weighted combination
            lm_loss: language modeling component
            unc_loss: uncertainty separation component
        """
        lm_loss = self.language_model_loss(logits, targets)
        unc_loss = self.uncertainty_separation_loss(uncertainty, labels)
        total_loss = lm_loss + self.uncertainty_loss_weight * unc_loss

        return total_loss, lm_loss, unc_loss
