"""trl 1.15 compatibility: MoE aux-loss pin, fused-head install and dispatch,
refusals in the reimplemented GRPO losses, and imports that must not need pypdf/python-docx.

CPU only; tiny models built from configs (no downloads).
"""

import importlib
import logging
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from aligntune.backends.trl import fused_head  # noqa: E402
from aligntune.backends.trl.trl_compat import moe_aux_loss_default, refuse_unported_grpo_features  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TINY = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=64)


def _llama():
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(transformers.LlamaConfig(**TINY))


def _mixtral(coef=0.02):
    torch.manual_seed(0)
    return transformers.MixtralForCausalLM(transformers.MixtralConfig(
        **TINY, num_local_experts=4, num_experts_per_tok=2, router_aux_loss_coef=coef))


# --- MoE aux-loss coefficient ---------------------------------------------------


def test_moe_models_get_the_trl_1_7_1_coefficient_and_dense_models_nothing():
    assert moe_aux_loss_default(_mixtral()) == {"router_aux_loss_coef": 0.001}
    assert moe_aux_loss_default(_llama()) == {}
    assert moe_aux_loss_default(_mixtral(), {"router_aux_loss_coef": 0.05}) == {}  # the caller's value wins
    assert moe_aux_loss_default(None) == {}
    assert moe_aux_loss_default(_mixtral(coef=0.0)) == {}  # a loss trl would leave off stays off


PINNED_SITES = [
    "trl/sft/sft_generation.py", "trl/rl/grpo/grpo.py", "trl/rl/dpo/dpo.py",
    "trl/rl/pace/pace.py", "trl/rl/counterfact_grpo/counterfact_grpo.py",
    "unsloth/rl/grpo/grpo.py", "unsloth/rl/counterfact_grpo/counterfact_grpo.py",
]


@pytest.mark.parametrize("site", PINNED_SITES)
def test_trainer_configs_pass_the_moe_pin(site):
    source = (REPO / "src/aligntune/backends" / site).read_text()
    assert "moe_aux_loss_default(" in source


def test_trl_grpo_trainer_uses_the_pin_on_moe_and_still_builds_dense(tmp_path):
    trl = pytest.importorskip("trl", minversion="1.14")
    datasets = pytest.importorskip("datasets")
    fused_head.install()
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {f"t{i}": i for i in range(62)} | {"[PAD]": 62, "[UNK]": 63}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]", eos_token="[PAD]")

    def build(model, name):
        return trl.GRPOTrainer(
            model=model,
            args=trl.GRPOConfig(output_dir=str(tmp_path / name), per_device_train_batch_size=2, num_generations=2,
                                max_completion_length=4, max_steps=1, bf16=False, use_cpu=True, report_to=[],
                                **moe_aux_loss_default(model)),
            train_dataset=datasets.Dataset.from_dict({"prompt": ["t1 t2"] * 4}),
            processing_class=tokenizer,
            reward_funcs=[lambda completions, **kwargs: [0.0] * len(completions)],
        )

    assert build(_mixtral(coef=0.02), "moe").router_aux_loss_coef == 0.001  # 0.02 before the pin
    build(_llama(), "dense")  # trl raises for a non-None coefficient on a dense model


# --- fused head: install warnings and per-call device -------------------------------


@pytest.fixture
def fake_trl_head(monkeypatch):
    """trl.trainer.utils with a stub fused head and its kernel marked present; restored afterwards."""
    trl_utils = pytest.importorskip("trl.trainer.utils")

    def fake_add_fused_lm_head(model, temperature=1.0, cast_lm_head_to_fp32=False, outputs=("log_probs",)):
        def fused(self, *args, fused_lm_head=False, **kwargs):
            return "FUSED"
        model.forward = types.MethodType(fused, model)

    for name in fused_head._TRL_MODULES:
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "add_fused_lm_head"):
            monkeypatch.setattr(module, "add_fused_lm_head", module.add_fused_lm_head)
    monkeypatch.setattr(trl_utils, "add_fused_lm_head", fake_add_fused_lm_head, raising=False)
    monkeypatch.setattr(trl_utils, "_ChunkedLogProbFunction", object(), raising=False)
    return trl_utils


def test_install_failure_is_a_warning(fake_trl_head, monkeypatch, caplog):
    monkeypatch.setattr(fused_head, "_rebind", lambda wrapper: 1 / 0)
    with caplog.at_level(logging.WARNING, logger=fused_head.__name__):
        assert fused_head.install() is False
    assert any(r.levelno == logging.WARNING and "not installed" in r.getMessage() for r in caplog.records)


def test_fused_or_full_logits_is_decided_per_call(fake_trl_head):
    """Patched while on CPU (as trl patches the reference model before accelerate moves it)."""
    assert fused_head.install()
    model = _llama()
    fake_trl_head.add_fused_lm_head(model, outputs=("log_probs",))
    input_ids = torch.randint(1, TINY["vocab_size"], (2, 6))

    out = model(input_ids=input_ids, labels=input_ids, fused_lm_head=True)
    assert torch.is_tensor(out.log_probs)  # CPU head: full logits, no kernel

    cuda_head = types.SimpleNamespace(weight=types.SimpleNamespace(device=torch.device("cuda")))
    model.get_output_embeddings = lambda: cuda_head  # the model as it is once moved to the GPU
    assert model(input_ids=input_ids, labels=input_ids, fused_lm_head=True) == "FUSED"


# --- GRPO overrides refuse what they do not implement --------------------------------

OVERRIDES = [
    ("aligntune.backends.trl.rl.counterfact_grpo.custom_trainer", "CounterfactualGRPOTrainer", "_compute_loss_impl"),
    ("aligntune.backends.unsloth.rl.counterfact_grpo.custom_trainer", "CounterfactualGRPOTrainer",
     "_compute_loss_impl"),
]
UNSUPPORTED = [
    ({"loss_type": "cispo"}, {}),
    ({"loss_type": "sapo"}, {}),
    ({"loss_type": "vespo"}, {}),
    ({"loss_type": "luspo"}, {}),
    ({"off_policy_mask_threshold": 0.5}, {}),
    ({}, {"tool_mask": torch.ones(1, 2)}),
    ({"model": types.SimpleNamespace(training=False), "current_gradient_accumulation_steps": 4}, {}),
]


def _fake_trainer(**overrides):
    values = dict(loss_type="dapo", off_policy_mask_threshold=None, _entropy_bonus_enabled=False,
                  model=types.SimpleNamespace(training=True), current_gradient_accumulation_steps=4)
    return types.SimpleNamespace(**{**values, **overrides})


@pytest.mark.parametrize("module_name,class_name,method", OVERRIDES)
@pytest.mark.parametrize("settings,extra_inputs", UNSUPPORTED)
def test_ported_grpo_overrides_refuse_unported_features(module_name, class_name, method, settings, extra_inputs):
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - environment-dependent
        if "unsloth" in module_name:
            pytest.skip(f"unsloth backend not importable here: {exc}")
        raise
    override = getattr(getattr(module, class_name), method)
    with pytest.raises(NotImplementedError, match="does not implement"):
        override(_fake_trainer(**settings), None, {**extra_inputs})


def test_supported_settings_are_not_refused():
    refuse_unported_grpo_features(_fake_trainer(), {})
    refuse_unported_grpo_features(
        _fake_trainer(model=types.SimpleNamespace(training=False), current_gradient_accumulation_steps=1), {})


# --- pypdf / python-docx are needed only to read those files -------------------------


def test_loop_modules_import_without_pypdf_or_python_docx():
    code = (
        "import sys\n"
        "sys.modules['pypdf'] = None\n"
        "sys.modules['docx'] = None\n"
        "import aligntune.core.peft.loop_settings, aligntune.core.peft.loop_sampling\n"
        "import aligntune.core.peft.loop_targets, aligntune.eval.loop_depths, aligntune.core.rl.logprob_gap\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.fixture
def fresh_fused_log(monkeypatch):
    """No fallback reason logged yet in this process, and rank 0."""
    monkeypatch.setattr(fused_head, "_logged", set(), raising=False)
    monkeypatch.delenv("RANK", raising=False)
    return fused_head


def test_full_logits_fallback_is_a_warning(fake_trl_head, fresh_fused_log, monkeypatch, caplog):
    """The fallback was logged at INFO, below the aligntune logger's WARNING level, so nobody saw it."""
    monkeypatch.setattr(fake_trl_head, "_ChunkedLogProbFunction", None, raising=False)
    assert fused_head.install()
    with caplog.at_level(logging.WARNING, logger=fused_head.__name__):
        fake_trl_head.add_fused_lm_head(_llama(), outputs=("log_probs",))
    assert any(r.levelno == logging.WARNING and "full-logits head" in r.getMessage() for r in caplog.records)


def test_full_logits_fallback_is_logged_once_for_policy_and_reference(fake_trl_head, fresh_fused_log, monkeypatch,
                                                                    caplog):
    """One warning per run, not one per patched model (trl patches the policy and the reference model)."""
    monkeypatch.setattr(fake_trl_head, "_ChunkedLogProbFunction", None, raising=False)
    assert fused_head.install()
    with caplog.at_level(logging.WARNING, logger=fused_head.__name__):
        fake_trl_head.add_fused_lm_head(_llama(), outputs=("log_probs",))
        fake_trl_head.add_fused_lm_head(_llama(), outputs=("log_probs",))  # the reference model
    assert [r.levelno for r in caplog.records if "full-logits head" in r.getMessage()] == [logging.WARNING]


def test_full_logits_fallback_is_silent_off_rank_zero(fake_trl_head, fresh_fused_log, monkeypatch, caplog):
    """Every process of a distributed launch logged the same fallback warning."""
    monkeypatch.setattr(fake_trl_head, "_ChunkedLogProbFunction", None, raising=False)
    monkeypatch.setenv("RANK", "1")
    assert fused_head.install()
    with caplog.at_level(logging.WARNING, logger=fused_head.__name__):
        fake_trl_head.add_fused_lm_head(_llama(), outputs=("log_probs",))
    assert not [r for r in caplog.records if "full-logits head" in r.getMessage()]


def test_is_rank_zero_reads_rank(monkeypatch):
    from aligntune.utils.rank import is_rank_zero

    monkeypatch.setenv("RANK", "3")
    assert not is_rank_zero()
    monkeypatch.setenv("RANK", "")
    assert is_rank_zero()
    monkeypatch.setenv("RANK", "oops")
    assert is_rank_zero()
    monkeypatch.delenv("RANK")
    assert is_rank_zero()
