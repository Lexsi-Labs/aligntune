"""Merging hybrid models (layer types differ by index), e.g. Qwen3.5. Pratinav Seth, Lexsi Labs."""

import pytest

auto = pytest.importorskip("mergekit.architecture.auto")
from mergekit.common import ModelReference  # noqa: E402
from mergekit.options import MergeOptions  # noqa: E402

LINEAR = "model.layers.{}.linear_attn.conv1d.weight"
SELF = "model.layers.{}.self_attn.q_proj.weight"


def test_each_layer_asks_only_for_its_own_tensors(monkeypatch):
    names = [LINEAR.format(0), LINEAR.format(1), SELF.format(2), "model.norm.weight"]
    monkeypatch.setattr(auto, "get_model_tensor_names", lambda model, options: names)
    monkeypatch.setattr(auto, "get_transformers_info", lambda model, options: (None, [], set()))
    auto.infer_architecture_info.cache_clear()

    models = (ModelReference.parse("org/a"), ModelReference.parse("org/b"))
    info = auto.infer_architecture_info(models, None, MergeOptions())
    weights = info.modules["default"].architecture.all_weights(None)

    assert sorted(w.name for w in weights) == sorted(names)
    assert not any(w.optional for w in weights)
