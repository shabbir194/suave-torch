import numpy as np
import matplotlib.pyplot as plt


class UncertaintyVisualizer:
    """
    SUAVE Visualization Tools.

    Plot uncertainty distributions, heatmaps, and training curves.
    """

    @staticmethod
    def plot_distribution(confident_scores, uncertain_scores, title="SUAVE Uncertainty Distribution"):
        """
        Plot histogram of uncertainty scores for confident vs uncertain sequences.
        This is the key proof-of-concept plot.
        """
        plt.figure(figsize=(9, 4))

        plt.hist(confident_scores, bins=20, alpha=0.6,
                 label=f"Confident (mean={np.mean(confident_scores):.3f})",
                 color="green")
        plt.hist(uncertain_scores, bins=20, alpha=0.6,
                 label=f"Uncertain (mean={np.mean(uncertain_scores):.3f})",
                 color="red")

        plt.axvline(np.mean(confident_scores), color="green",
                    linestyle="--", linewidth=2)
        plt.axvline(np.mean(uncertain_scores), color="red",
                    linestyle="--", linewidth=2)

        gap = np.mean(uncertain_scores) - np.mean(confident_scores)
        plt.xlabel("Uncertainty Score")
        plt.ylabel("Count")
        plt.title(f"{title} | Separation Gap: {gap:.4f}")
        plt.legend()
        plt.tight_layout()
        plt.show()
        print(f"Separation gap: {gap:.4f}")

    @staticmethod
    def plot_training_curves(history):
        """
        Plot training loss curves.
        history: dict with lm_loss, uncertainty_loss, total_loss lists
        """
        epochs = range(1, len(history["lm_loss"]) + 1)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

        axes[0].plot(epochs, history["lm_loss"], color="blue", linewidth=2)
        axes[0].set_title("Language Model Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].grid(alpha=0.3)

        axes[1].plot(epochs, history["uncertainty_loss"], color="orange", linewidth=2)
        axes[1].set_title("Uncertainty Separation Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].grid(alpha=0.3)

        axes[2].plot(epochs, history["total_loss"], color="red", linewidth=2)
        axes[2].set_title("Total Combined Loss")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Loss")
        axes[2].grid(alpha=0.3)

        plt.suptitle("SUAVE Training Curves", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_uncertainty_heatmap(uncertainty_per_token, title="Per-Token Uncertainty Heatmap"):
        """
        Visualize uncertainty score for each token in a sequence.
        uncertainty_per_token: (T,) numpy array or list
        """
        uncertainty = np.array(uncertainty_per_token).reshape(1, -1)

        plt.figure(figsize=(12, 2))
        plt.imshow(uncertainty, aspect="auto", cmap="RdYlGn_r",
                   vmin=0, vmax=1)
        plt.colorbar(label="Uncertainty")
        plt.xlabel("Token Position")
        plt.yticks([])
        plt.title(title)
        plt.tight_layout()
        plt.show()
