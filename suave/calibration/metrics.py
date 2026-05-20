import numpy as np


class SUAVEMetrics:
    """
    SUAVE Calibration Metrics.

    Measures how well the uncertainty channel is working.
    These metrics are what you report in your paper.
    """

    @staticmethod
    def separation_gap(confident_scores, uncertain_scores):
        """
        Primary SUAVE metric.
        Measures how well the model separates confident vs uncertain inputs.
        Higher is better. Our proof of concept achieved 0.7113.
        """
        return np.mean(uncertain_scores) - np.mean(confident_scores)

    @staticmethod
    def uncertainty_accuracy_correlation(uncertainty_scores, is_correct):
        """
        Measures if high uncertainty correlates with wrong predictions.
        Good model: high uncertainty when wrong, low when right.
        Returns correlation coefficient — closer to -1.0 is better.
        uncertainty_scores: list of float
        is_correct:         list of bool
        """
        uncertainty = np.array(uncertainty_scores)
        correct = np.array(is_correct, dtype=float)
        correlation = np.corrcoef(uncertainty, correct)[0, 1]
        return correlation

    @staticmethod
    def expected_calibration_error(uncertainty_scores, is_correct, n_bins=10):
        """
        ECE — standard calibration metric.
        Measures how well uncertainty scores match actual error rates.
        Lower ECE is better. 0.0 is perfect calibration.
        """
        uncertainty = np.array(uncertainty_scores)
        correct = np.array(is_correct, dtype=float)

        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        total = len(uncertainty)

        for i in range(n_bins):
            low = bin_boundaries[i]
            high = bin_boundaries[i + 1]
            mask = (uncertainty >= low) & (uncertainty < high)

            if mask.sum() == 0:
                continue

            bin_uncertainty = uncertainty[mask].mean()
            bin_error_rate = 1 - correct[mask].mean()
            bin_weight = mask.sum() / total

            ece += bin_weight * abs(bin_uncertainty - bin_error_rate)

        return ece

    @staticmethod
    def full_report(confident_scores, uncertain_scores):
        """
        Print full metrics report.
        """
        gap = SUAVEMetrics.separation_gap(confident_scores, uncertain_scores)
        mean_c = np.mean(confident_scores)
        mean_u = np.mean(uncertain_scores)
        std_c = np.std(confident_scores)
        std_u = np.std(uncertain_scores)

        print("=" * 50)
        print("        SUAVE Metrics Report")
        print("=" * 50)
        print(f"Confident — mean: {mean_c:.4f}  std: {std_c:.4f}")
        print(f"Uncertain — mean: {mean_u:.4f}  std: {std_u:.4f}")
        print(f"Separation Gap  : {gap:.4f}")
        print()
        if gap > 0.5:
            print("Rating: EXCELLENT — strong separation")
        elif gap > 0.3:
            print("Rating: GOOD — clear separation")
        elif gap > 0.1:
            print("Rating: FAIR — weak separation")
        else:
            print("Rating: POOR — needs more training")
        print("=" * 50)
        return gap
