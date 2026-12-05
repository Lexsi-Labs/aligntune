"""CPU-only checks for the trl 1.15 compatibility work.

Runs against the installed trl (1.7.1 or 1.15): the legacy defaults helper
must return only fields that exist and were not given, and the DAPO-rescale
detector must accept a 1.15-style rescaling parent and reject a 1.7.1-style one.
"""

import importlib
import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

trl = pytest.importorskip("trl")


def _load_trl_compat():
    """Load trl_compat.py by path so the test does not pull the whole backend."""
    path = REPO_ROOT / "src" / "aligntune" / "backends" / "trl" / "trl_compat.py"
    spec = importlib.util.spec_from_file_location("trl_compat_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


trl_compat = _load_trl_compat()


def test_legacy_defaults_returns_only_existing_ungiven_fields():
    from trl import GRPOConfig, SFTConfig

    # Both pinned fields exist on GRPOConfig and neither was given.
    # router_aux_loss_coef must NOT be pinned: trl >= 1.14 validates a
    # non-None value against the model and raises for dense models.
    assert "router_aux_loss_coef" not in trl_compat.LEGACY_DEFAULTS
    assert "router_aux_loss_coef" not in trl_compat.legacy_defaults(GRPOConfig, {})
    assert trl_compat.legacy_defaults(GRPOConfig, {}) == {
        "max_completion_length": 256,
        "use_bias_correction_kl": False,
    }

    # A field that was given is not returned again.
    out = trl_compat.legacy_defaults(GRPOConfig, {"max_completion_length": 999})
    assert "max_completion_length" not in out
    assert out["use_bias_correction_kl"] is False
    assert "router_aux_loss_coef" not in out

    # Fields that do not exist on the config class are filtered out:
    # SFTConfig has neither max_completion_length nor use_bias_correction_kl,
    # and router_aux_loss_coef is not pinned, so nothing is returned.
    out = trl_compat.legacy_defaults(SFTConfig, {})
    assert out == {}


def test_parent_dapo_rescales_flag_is_bool():
    from aligntune.backends.trl.trl_compat import parent_dapo_rescales

    # The class-level flag is a plain bool computed from the parent's source.
    for module_name in (
        "aligntune.backends.trl.rl.counterfact_grpo.custom_trainer",
        "aligntune.backends.unsloth.rl.counterfact_grpo.custom_trainer",
    ):
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:  # pragma: no cover - environment-dependent
            if "unsloth" in module_name:
                pytest.skip(f"unsloth backend not importable here: {exc}")
            raise
        assert isinstance(module.CounterfactualGRPOTrainer._parent_dapo_rescales, bool)

    # The detector recognises the 1.15-style rescale from the source, not a
    # version string.
    class _FakeRescalingParent:
        def _compute_loss(self, model, inputs):
            normalizer = (
                inputs["num_items_in_batch"].clamp(min=1.0)
                / self.accelerator.num_processes
            )
            normalizer = normalizer * (
                self.current_gradient_accumulation_steps
                / self.args.steps_per_generation
            )
            return normalizer

    assert parent_dapo_rescales(_FakeRescalingParent) is True

    # A 1.7.1-style parent mentions steps_per_generation only in a comment
    # and normalizes without the accelerator term: not a rescale.
    class _FakeLegacyParent:
        def _compute_loss(self, model, inputs):
            # steps_per_generation controls how often completions are
            # regenerated; the DAPO normalizer is plain here.
            normalizer = inputs["num_items_in_batch"] / 1.0
            return normalizer

    assert parent_dapo_rescales(_FakeLegacyParent) is False
