"""Dataset adapters converting open-source video benchmarks into OV25 unified schema."""

from .et_bench import adapt_et_bench
from .longvideobench import adapt_longvideobench
from .ovo_bench import adapt_ovo_bench

__all__ = [
    "adapt_longvideobench",
    "adapt_et_bench",
    "adapt_ovo_bench",
]
