"""Phase 5: synthetic triples and a Ragas benchmark."""

from src.Evaluation.report import BenchmarkReport
from src.Evaluation.synthetic import SYNTHETIC_SIZE, EvalTriplet, generate_triplets

__all__ = [
    "BenchmarkReport",
    "EvalTriplet",
    "SYNTHETIC_SIZE",
    "generate_triplets",
]
