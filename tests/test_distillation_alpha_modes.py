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
