"""distillation_alpha across distillation modes: (0, 1) for the logit modes, 1.0 allowed for sampled_token."""
from types import SimpleNamespace

import pytest

from aligntune.core.distill.config import DistillTrainingConfig


@pytest.mark.parametrize("mode", [None, "topk_logits", "full_logits"])
@pytest.mark.parametrize("alpha", [0.0, 1.0, 1.5, -0.1])
def test_logit_modes_need_alpha_strictly_between_0_and_1(mode, alpha):
    with pytest.raises(ValueError, match="between 0 and 1"):
        DistillTrainingConfig(distillation_mode=mode, distillation_alpha=alpha)


@pytest.mark.parametrize("alpha", [0.25, 0.5, 0.99])
@pytest.mark.parametrize("mode", ["topk_logits", "full_logits"])
def test_logit_modes_accept_open_interval(mode, alpha):
    DistillTrainingConfig(distillation_mode=mode, distillation_alpha=alpha)


@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_sampled_token_accepts_the_default_and_one(alpha):
    # 0.5 is the dataclass default (the trainer forces 1.0); 1.0 is the value TRL requires
    DistillTrainingConfig(distillation_mode="sampled_token", distillation_alpha=alpha)


@pytest.mark.parametrize("alpha", [0.0, -0.5, 1.5])
def test_sampled_token_still_refuses_out_of_range(alpha):
    with pytest.raises(ValueError, match="sampled_token"):
        DistillTrainingConfig(distillation_mode="sampled_token", distillation_alpha=alpha)


def _trainer(cls, mode, alpha):
    trainer = object.__new__(cls)
    trainer.config = SimpleNamespace(train=SimpleNamespace(distillation_mode=mode, distillation_alpha=alpha))
    return trainer


@pytest.mark.parametrize("backend", ["trl", "unsloth"])
@pytest.mark.parametrize("mode,alpha,expected", [
    ("sampled_token", 0.5, ("sampled_token", 1.0)),
    ("sampled_token", 1.0, ("sampled_token", 1.0)),
    ("topk_logits", 0.3, ("topk_logits", 0.3)),
    ("full_logits", 0.7, ("full_logits", 0.7)),
    (None, 0.5, ("topk_logits", 0.5)),
])
def test_sdft_trainers_hand_trl_alpha_one_for_sampled_token(backend, mode, alpha, expected):
    if backend == "trl":
        from aligntune.backends.trl.distill.sdft.sdft import TRLSDFTTrainer as cls
    else:
        from aligntune.backends.unsloth.distill.sdft.sdft import UnslothSDFTTrainer as cls
    resolved = _trainer(cls, mode, alpha)._resolve_distillation_mode_and_alpha()
    assert (resolved["distillation_mode"], resolved["distillation_alpha"]) == expected


def test_both_sdft_trainers_share_one_definition():
    from aligntune.backends.trl.distill.sdft.sdft import TRLSDFTTrainer
    from aligntune.backends.unsloth.distill.sdft.sdft import UnslothSDFTTrainer
    from aligntune.core.distill.trainer_base import DistillTrainerBase

    for cls in (TRLSDFTTrainer, UnslothSDFTTrainer):
        assert "_resolve_distillation_mode_and_alpha" not in vars(cls)
        assert cls._resolve_distillation_mode_and_alpha is DistillTrainerBase._resolve_distillation_mode_and_alpha


@pytest.mark.parametrize("alpha,warns", [(0.3, True), (0.5, False), (1.0, False)])
def test_an_explicit_alpha_replaced_for_sampled_token_is_warned_about(alpha, warns, caplog):
    from aligntune.backends.trl.distill.sdft.sdft import TRLSDFTTrainer

    with caplog.at_level("WARNING", logger="aligntune.core.distill.trainer_base"):
        resolved = _trainer(TRLSDFTTrainer, "sampled_token", alpha)._resolve_distillation_mode_and_alpha()
    assert resolved["distillation_alpha"] == 1.0
    assert any("distillation_alpha" in r.getMessage() for r in caplog.records) is warns


def test_logit_modes_do_not_warn(caplog):
    from aligntune.backends.trl.distill.sdft.sdft import TRLSDFTTrainer

    with caplog.at_level("WARNING", logger="aligntune.core.distill.trainer_base"):
        _trainer(TRLSDFTTrainer, "topk_logits", 0.3)._resolve_distillation_mode_and_alpha()
    assert not caplog.records
