"""Small, dependency-light checks for auditing an LLM-as-judge pipeline."""
from .controls import score_controls
from .flip import flip_adjust, flip_range, surviving_groups
from .nulls import (block_permutation_null, block_shuffle, planted_structure_check, row_shuffle,
                    row_shuffle_null, strong_count, to_blocks)
from .stats import cohen_kappa, wilson_ci

__all__ = ["wilson_ci", "cohen_kappa", "score_controls", "flip_adjust", "flip_range", "surviving_groups",
           "block_permutation_null", "block_shuffle", "row_shuffle", "row_shuffle_null", "strong_count",
           "to_blocks", "planted_structure_check"]
__version__ = "0.1.0"
