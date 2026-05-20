from dataclasses import dataclass


@dataclass
class SUAVEConfig:
    """
    Configuration class for SUAVE Language Model.

    All model hyperparameters are defined here.
    Pass this config object to SUAVELanguageModel.

    Example:
        config = SUAVEConfig(vocab_size=10000, embed_dim=256)
        model = SUAVELanguageModel(config)
    """

    # Token settings
    vocab_size: int = 1000
    max_seq_len: int = 64

    # Architecture settings
    embed_dim: int = 128
    num_heads: int = 4
    num_layers: int = 3
    ff_dim: int = 256

    # SUAVE specific settings
    sparsity_threshold: float = 0.1
    uncertainty_loss_weight: float = 1.5
    hedge_threshold: float = 0.5

    # Training settings
    dropout: float = 0.1
    learning_rate: float = 1e-3
    batch_size: int = 32
    epochs: int = 30

    def __post_init__(self):
        assert self.embed_dim % self.num_heads == 0, (
            f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})"
        )
        assert self.vocab_size > 0, "vocab_size must be positive"
        assert self.num_layers > 0, "num_layers must be positive"

    def display(self):
        print("=" * 40)
        print("       SUAVE Configuration")
        print("=" * 40)
        for key, value in self.__dict__.items():
            print(f"  {key:<28}: {value}")
        print("=" * 40)
