from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 128
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    n_layers: int = 2
    max_seq_len: int = 8192

    def __post_init__(self):
        if any(value <= 0 for value in vars(self).values()):
            raise ValueError("All model dimensions must be positive.")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads.")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("RoPE requires an even head dimension.")
        if any(value % 2 for value in (self.n_heads, self.d_ff, self.vocab_size)):
            raise ValueError("n_heads, d_ff, and vocab_size must be divisible by two.")


CONFIGS = {
    "correctness": ModelConfig(),
    "benchmark": ModelConfig(
        vocab_size=16384,
        d_model=768,
        n_heads=12,
        d_ff=2048,
        n_layers=6,
    ),
}
