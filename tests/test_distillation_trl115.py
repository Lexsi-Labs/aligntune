"""trl 1.15 compatibility for the standard distillation trainers.

CPU-only, no downloads, no training: builds the TRL-backend (and Unsloth-backend)
distillation config through AlignTune's own config-building code and asserts it
constructs on the installed trl, plus the trainer-class choice for lmbda 0.0,
0.5 and 1.0.

Must pass on trl 1.7.1 (the current pin, DistillationConfig still has `lmbda`)
as well as on trl >= 1.9, where the stable DistillationTrainer is purely
on-policy: lmbda=1.0 keeps it, any other lmbda falls back to
trl.experimental.gkd's GKDTrainer.
"""

import dataclasses
import sys
import tempfile

import pytest

from aligntune.backends.trl.distill.distillation.distillation import (
    TRLDistillationTrainer,
    _distillation_trainer_classes,
)

DistillationConfig, DistillationTrainer = _distillation_trainer_classes()

_HAS_LMBDA = "lmbda" in {f.name for f in dataclasses.fields(DistillationConfig)}

try:
    from trl.experimental.gkd import GKDConfig, GKDTrainer  # noqa: F401

    _HAS_GKD = True
except ImportError:
    _HAS_GKD = False

# Optimizer/scheduler settings as _setup_optimizer_scheduler would produce
# them (fixed max_steps, so no dataset is needed).
_OPTIM_SCHEDULER = {
    "max_steps": 10,
    "warmup_steps": 0,
    "optimizer_name": "adamw_torch",
    "scheduler_name": "cosine",
}


def _minimal_config(lmbda=None, beta=None):
    from aligntune.core.distill.config import (
        UnifiedDistillConfig,
        DistillModelConfig,
        DistillDatasetConfig,
        DistillTrainingConfig,
        DistillLoggingConfig,
    )

    return UnifiedDistillConfig(
        model=DistillModelConfig(
            student_model="Qwen/Qwen2.5-0.5B-Instruct",
            teacher_model="Qwen/Qwen2.5-1.5B-Instruct",
            max_seq_length=512,
            use_peft=False,
        ),
        dataset=DistillDatasetConfig(
            name="tatsu-lab/alpaca",
            split="train",
            max_samples=8,
        ),
        train=DistillTrainingConfig(
            per_device_batch_size=2,
            epochs=1,
            lmbda=lmbda,
            beta=beta,
            learning_rate=5e-5,
        ),
        logging=DistillLoggingConfig(
            output_dir=tempfile.gettempdir(),
            loggers=["none"],
        ),
    )


def _build_trl(config, lmbda=None, beta=None):
    trainer = TRLDistillationTrainer(_minimal_config(lmbda=lmbda, beta=beta) if config is None else config)
    return trainer._build_trl_config(_OPTIM_SCHEDULER, DistillationConfig, DistillationTrainer)


def test_default_offline_config_constructs():
    """lmbda 0.0 (AlignTune's default): stable trainer on 1.7.1, GKD fallback on 1.15."""
    trl_config, trainer_class = _build_trl(None)
    if _HAS_LMBDA:
        assert trainer_class is DistillationTrainer
        assert trl_config.lmbda == 0.0
    else:
        assert trainer_class.__name__ == "GKDTrainer"
        assert trl_config.lmbda == 0.0
        assert trl_config.beta == 1.0
        assert trl_config.temperature == 1.0
        assert trl_config.max_new_tokens == 512


def test_lmbda_1_0_uses_distillation_trainer(monkeypatch):
    """lmbda 1.0 is pure on-policy: the stable DistillationTrainer when its kernel runs."""
    monkeypatch.setattr(
        "aligntune.backends.trl.trl_compat.stable_distillation_kernel_available", lambda: True
    )
    trl_config, trainer_class = _build_trl(None, lmbda=1.0)
    assert trainer_class is DistillationTrainer
    if _HAS_LMBDA:
        assert trl_config.lmbda == 1.0


def test_lmbda_1_0_falls_back_to_gkd_without_kernel(monkeypatch):
    """No Triton/CUDA (macOS, CPU): lmbda=1.0 resolves to GKDTrainer with lmbda 1.0.

    GKD with lmbda=1.0 is fully on-policy and computes the same generalized
    JSD with beta on full logits, so this keeps online distillation working
    where the stable DistillationTrainer would crash importing triton.
    """
    if _HAS_LMBDA:
        pytest.skip("installed trl's DistillationConfig still has `lmbda` (pre-1.9)")
    if not _HAS_GKD:
        pytest.skip("installed trl has no trl.experimental.gkd")
    monkeypatch.setattr(
        "aligntune.backends.trl.trl_compat.stable_distillation_kernel_available", lambda: False
    )
    trl_config, trainer_class = _build_trl(None, lmbda=1.0)
    assert trainer_class is GKDTrainer
    assert isinstance(trl_config, GKDConfig)
    assert trl_config.lmbda == 1.0
    assert trl_config.beta == 1.0
    assert trl_config.temperature == 1.0


def test_lmbda_1_0_raises_when_kernel_and_gkd_are_both_missing(monkeypatch):
    """No Triton/CUDA and no trl.experimental.gkd: a ValueError naming both causes."""
    if _HAS_LMBDA:
        pytest.skip("installed trl's DistillationConfig still has `lmbda` (pre-1.9)")
    monkeypatch.setattr(
        "aligntune.backends.trl.trl_compat.stable_distillation_kernel_available", lambda: False
    )
    monkeypatch.setitem(sys.modules, "trl.experimental.gkd", None)
    with pytest.raises(ValueError, match="chunked_divergence.*trl.experimental.gkd"):
        _build_trl(None, lmbda=1.0)


def test_changed_defaults_pinned_to_trl_171_values(monkeypatch):
    """Defaults that changed after 1.7.1 are passed explicitly on the stable path.

    Built with lmbda=1.0 so the DistillationConfig path is used on every
    version - GKDConfig has no top_p/vllm_server_port fields. The kernel
    helper is pinned True so a CPU/macOS test machine still takes that path.
    """
    monkeypatch.setattr(
        "aligntune.backends.trl.trl_compat.stable_distillation_kernel_available", lambda: True
    )
    trl_config, trainer_class = _build_trl(None, lmbda=1.0)
    assert trainer_class is DistillationTrainer
    assert trl_config.disable_dropout is True
    assert trl_config.remove_unused_columns is True
    assert trl_config.top_p == 0.95
    assert trl_config.vllm_server_port == 8001


def test_mixed_lmbda_builds_gkd_config_with_configured_values():
    """On trl >= 1.9 a mixed lmbda falls back to GKDConfig with the user's lmbda/beta.

    A ValueError naming the value is raised only when trl.experimental.gkd is
    missing as well; that branch cannot be exercised here without monkeypatching
    trl, which this test file avoids.
    """
    if not _HAS_GKD:
        pytest.skip("installed trl has no trl.experimental.gkd")
    if _HAS_LMBDA:
        pytest.skip("installed trl's DistillationConfig still has `lmbda` (pre-1.9)")
    trl_config, trainer_class = _build_trl(None, lmbda=0.5, beta=0.7)
    assert trainer_class is GKDTrainer
    assert isinstance(trl_config, GKDConfig)
    assert trl_config.lmbda == 0.5
    assert trl_config.beta == 0.7


def test_trainer_class_choice_per_lmbda(monkeypatch):
    """trl >= 1.9: lmbda=1.0 -> stable DistillationTrainer, lmbda=0.5 -> GKDTrainer."""
    if _HAS_LMBDA or not _HAS_GKD:
        pytest.skip("needs trl >= 1.9 with trl.experimental.gkd")
    monkeypatch.setattr(
        "aligntune.backends.trl.trl_compat.stable_distillation_kernel_available", lambda: True
    )
    _, trainer_class = _build_trl(None, lmbda=1.0)
    assert trainer_class is DistillationTrainer
    trl_config, trainer_class = _build_trl(None, lmbda=0.5)
    assert trainer_class is GKDTrainer
    assert trl_config.lmbda == 0.5


def _unsloth_trainer(config):
    """Real Unsloth trainer instance with __init__ bypassed (no unsloth import).

    The config builders only read self.config and call self._resolve_lmbda,
    so a bare instance with .config set is enough.
    """
    from aligntune.backends.unsloth.distill.distillation.distillation import (
        UnslothDistillationTrainer,
    )

    trainer = UnslothDistillationTrainer.__new__(UnslothDistillationTrainer)
    trainer.config = config
    return trainer


def _unsloth_precision_flags():
    from aligntune.core.precision_handler import PrecisionHandler

    precision = PrecisionHandler.get_precision_from_config(_minimal_config(), default="auto")
    return PrecisionHandler.get_training_args_precision(precision)


def test_unsloth_backend_config_constructs():
    """Same class choice and pinned defaults on the Unsloth backend."""
    trainer = _unsloth_trainer(_minimal_config())
    trl_config, trainer_class = trainer._build_trl_config(
        _OPTIM_SCHEDULER, _unsloth_precision_flags(), DistillationConfig, DistillationTrainer
    )
    if _HAS_LMBDA:
        assert trainer_class is DistillationTrainer
        assert trl_config.lmbda == 0.0
        assert trl_config.max_length == 512
    else:
        assert trainer_class.__name__ == "GKDTrainer"
        assert trl_config.lmbda == 0.0
        assert trl_config.beta == 1.0
        assert trl_config.temperature == 1.0
        # min(train.max_completion_length or 256, max_seq_length // 2)
        assert trl_config.max_new_tokens == 256
        assert trl_config.max_length == 512
    assert trl_config.disable_dropout is True


def test_unsloth_lmbda_1_0_falls_back_to_gkd_without_kernel(monkeypatch):
    """Same kernel fallback on the Unsloth route: no Triton/CUDA -> GKDTrainer."""
    if _HAS_LMBDA:
        pytest.skip("installed trl's DistillationConfig still has `lmbda` (pre-1.9)")
    if not _HAS_GKD:
        pytest.skip("installed trl has no trl.experimental.gkd")
    monkeypatch.setattr(
        "aligntune.backends.trl.trl_compat.stable_distillation_kernel_available", lambda: False
    )
    trainer = _unsloth_trainer(_minimal_config(lmbda=1.0))
    trl_config, trainer_class = trainer._build_trl_config(
        _OPTIM_SCHEDULER, _unsloth_precision_flags(), DistillationConfig, DistillationTrainer
    )
    assert trainer_class is GKDTrainer
    assert isinstance(trl_config, GKDConfig)
    assert trl_config.lmbda == 1.0
    assert trl_config.beta == 1.0
    assert trl_config.temperature == 1.0
