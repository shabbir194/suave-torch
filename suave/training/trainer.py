import torch
import torch.nn as nn
from suave.training.losses import SUAVELoss


class SUAVETrainer:
    """
    SUAVE Trainer — handles the full training loop.

    Users do not need to write their own training loops.
    Just pass your model, config, and data and call fit().

    Usage:
        trainer = SUAVETrainer(model, config)
        history = trainer.fit(train_data, train_labels)
        trainer.evaluate(test_data, test_labels)
    """

    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=config.learning_rate
        )

        self.loss_fn = SUAVELoss(
            uncertainty_loss_weight=config.uncertainty_loss_weight,
            vocab_size=config.vocab_size
        )

        self.history = {
            "lm_loss": [],
            "uncertainty_loss": [],
            "total_loss": []
        }

    def fit(self, train_data, train_labels, verbose=True):
        """
        Train the SUAVE model.

        Args:
            train_data:   (N, seq_len) integer token tensor
            train_labels: (N,) binary labels — 0 confident, 1 uncertain
            verbose:      print progress every 5 epochs
        Returns:
            history dict with loss curves
        """
        train_data = train_data.to(self.device)
        train_labels = train_labels.to(self.device)

        if verbose:
            print("=" * 50)
            print("         SUAVE Training Started")
            print("=" * 50)

        for epoch in range(self.config.epochs):
            self.model.train()
            epoch_total = 0
            epoch_lm = 0
            epoch_unc = 0
            num_batches = 0

            for i in range(0, len(train_data), self.config.batch_size):
                batch_x = train_data[i:i + self.config.batch_size]
                batch_labels = train_labels[i:i + self.config.batch_size]

                inputs = batch_x[:, :-1]
                targets = batch_x[:, 1:]

                self.optimizer.zero_grad()

                logits, uncertainty = self.model(inputs)

                total_loss, lm_loss, unc_loss = self.loss_fn(
                    logits, targets, uncertainty, batch_labels
                )

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

                epoch_total += total_loss.item()
                epoch_lm += lm_loss.item()
                epoch_unc += unc_loss.item()
                num_batches += 1

            avg_total = epoch_total / num_batches
            avg_lm = epoch_lm / num_batches
            avg_unc = epoch_unc / num_batches

            self.history["total_loss"].append(avg_total)
            self.history["lm_loss"].append(avg_lm)
            self.history["uncertainty_loss"].append(avg_unc)

            if verbose and (epoch + 1) % 5 == 0:
                print(
                    f"Epoch {epoch+1:02d}/{self.config.epochs} | "
                    f"Total: {avg_total:.4f} | "
                    f"LM: {avg_lm:.4f} | "
                    f"Uncertainty: {avg_unc:.4f}"
                )

        if verbose:
            print("=" * 50)
            print("         Training Complete")
            print("=" * 50)

        return self.history

    def evaluate(self, test_data, test_labels, verbose=True):
        """
        Evaluate uncertainty separation on test data.
        Returns separation gap — the key SUAVE metric.
        """
        self.model.eval()
        test_data = test_data.to(self.device)
        test_labels = test_labels.to(self.device)

        confident_scores = []
        uncertain_scores = []

        with torch.no_grad():
            for i in range(len(test_data)):
                x = test_data[i:i+1, :-1]
                label = test_labels[i].item()
                _, uncertainty = self.model(x)
                avg_unc = uncertainty.mean().item()

                if label == 0:
                    confident_scores.append(avg_unc)
                else:
                    uncertain_scores.append(avg_unc)

        import numpy as np
        mean_confident = np.mean(confident_scores)
        mean_uncertain = np.mean(uncertain_scores)
        separation_gap = mean_uncertain - mean_confident

        if verbose:
            print("=" * 50)
            print("       SUAVE Evaluation Results")
            print("=" * 50)
            print(f"Confident avg uncertainty : {mean_confident:.4f}")
            print(f"Uncertain avg uncertainty : {mean_uncertain:.4f}")
            print(f"Separation gap            : {separation_gap:.4f}")
            print()
            if separation_gap > 0.01:
                print("STATUS: PASSED — Algorithm working correctly")
            else:
                print("STATUS: NEEDS MORE TRAINING")
            print("=" * 50)

        return {
            "mean_confident": mean_confident,
            "mean_uncertain": mean_uncertain,
            "separation_gap": separation_gap
        }
