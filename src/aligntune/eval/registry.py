"""
Merged Registry.
Maps string keys to the NEW Metric classes while maintaining backward compatibility.
Extends support for benchmark bundles and alignment-specific metrics.
"""

from typing import Dict, Callable, List, Optional
import logging

# Import New Metrics
from .metrics.base import Metric
from .metrics.generic import PerplexityMetric, AccuracyMetric
from .metrics.text import RougeMetric, BleuMetric
from .metrics.math import MathAccuracyMetric
from .metrics.code import PassAtKMetric
from .metrics.embedding import EMBEDDING_TASKS, evaluate_embedding

# Import benchmarks
from .benchmarks.presets import BENCHMARK_BUNDLES, get_bundle as _get_bundle_tasks

logger = logging.getLogger(__name__)

_METRIC_CLASSES: Dict[str, Callable[[], Metric]] = {
    "accuracy": AccuracyMetric,
    "perplexity": PerplexityMetric,
    "rouge": RougeMetric,
    "bleu": BleuMetric,
    "math_accuracy": MathAccuracyMetric,
    "pass_at_k": PassAtKMetric,
}

# Registry name -> embedding task, e.g. "embedding_retrieval" -> "retrieval".
EMBEDDING_METRICS: Dict[str, str] = {f"embedding_{task}": task for task in EMBEDDING_TASKS}


def embedding_evaluator(task: str) -> Callable:
    """Return ``func(model, dataset, **kwargs)`` evaluating one embedding task."""
    normalized = task.lower().replace("-", "_")
    if normalized not in EMBEDDING_TASKS:
        raise ValueError(f"Unknown embedding task: {task}")

    def evaluator(model, dataset, **kwargs):
        return evaluate_embedding(model, dataset, normalized, **kwargs)

    evaluator.__name__ = f"embedding_{normalized}"
    return evaluator


class EvalRegistry:
    """
    Central registry.
    Adapts legacy function calls to new Class-based Metrics.
    Manages benchmark bundles and alignment-specific metrics.
    """

    # Cache for instantiated metric objects
    _metric_instances = {}
    # Callables added through register_metric (e.g. embedding evaluators)
    _metrics: Dict[str, Callable] = {}

    @classmethod
    def register_metric(cls, name: str, metric_func: Callable) -> None:
        """Register a metric callable returned as-is by ``get_metric``."""
        cls._metrics[name] = metric_func
        logger.debug(f"Registered metric: {name}")

    @classmethod
    def get_metric(cls, name: str) -> Callable:
        """
        Returns a callable for a metric listed by ``list_metrics``.

        Standard metrics mimic the old API, ``func(predictions, targets)``,
        but execute the new Class logic. Registered metrics are returned as
        registered; the embedding ones evaluate a model on a canonical
        dataset, ``func(model, dataset, **kwargs)``, and return the full
        ``evaluate_embedding`` report.
        """
        if name in cls._metrics:
            return cls._metrics[name]
        if name not in cls._metric_instances:
            if name not in _METRIC_CLASSES:
                raise ValueError(f"Unknown metric: {name}")
            cls._metric_instances[name] = _METRIC_CLASSES[name]()

        metric_obj = cls._metric_instances[name]

        # Return a wrapper function to match old signature
        def wrapper(predictions, targets, **kwargs):
            result = metric_obj.safe_compute(predictions, targets, **kwargs)
            # Old API expected a single float, new API returns dict
            # We return the first value found
            return list(result.values())[0] if result else 0.0

        return wrapper

    @classmethod
    def list_metrics(cls) -> List[str]:
        return list(_METRIC_CLASSES) + list(cls._metrics)

    @classmethod
    def get_embedding_evaluator(cls, task: str) -> Callable:
        """Return the registered dataset evaluator for an embedding task."""
        return embedding_evaluator(task)

    @classmethod
    def get_bundle(cls, name: str) -> List[str]:
        """
        Get tasks from a benchmark bundle.

        Args:
            name: Bundle name ('alignment_core', 'safety', 'reasoning')

        Returns:
            List of task names in the bundle
        """
        return _get_bundle_tasks(name)

    @classmethod
    def list_bundles(cls) -> List[str]:
        """List all available benchmark bundles."""
        return list(BENCHMARK_BUNDLES.keys())


# Embedding metrics take (model, dataset, **kwargs) and return a full report.
for _name, _task in EMBEDDING_METRICS.items():
    EvalRegistry.register_metric(_name, embedding_evaluator(_task))
