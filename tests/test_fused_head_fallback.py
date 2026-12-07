"""The fused-head fallback: heads that override Linear.forward get full logits.

CPU only; tiny randomly initialised models built from configs (no downloads).
Parts that need trl's `add_fused_lm_head` (1.15) skip on trl 1.7.1.
"""

import pytest
import torch

from aligntune.backends.trl.fused_head import (
    _WRAPPER_FLAG,
    add_full_logits_head,
    head_needs_full_logits,
    install,
)

LLAMA_KWARGS = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=64,
)

# Tiny Dory config, same shape as the one in tests/test_loop_logprob_gap.py.
DORY_KWARGS = dict(
    vocab_size=128,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=6,
    n_input_layers=2,
    n_recurrent_layers=2,
    n_output_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    sliding_window=64,
    max_position_embeddings=128,
    pad_token_id=0,
    eos_token_id=1,
    layer_types=[
        "sliding_attention",
        "mlp",
        "full_attention",
        "mlp",
        "full_attention",
        "mlp",
    ],
    n_recurrent_loops=2,
    recurrent_kv_cache_mode="per_loop",
)

INPUT_IDS = dict(batch=2, seq=8)


def _init_weights(model):
    """Give every dim>=2 parameter small random values so outputs are not degenerate."""
    torch.manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.02)


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(**LLAMA_KWARGS))


def _tiny_dory():
    pytest.importorskip("transformers", minversion="5.24")
    from transformers import DoryConfig, DoryForCausalLM

    torch.manual_seed(0)
    return DoryForCausalLM(DoryConfig(**DORY_KWARGS))


def _labels():
    labels = torch.randint(1, LLAMA_KWARGS["vocab_size"], (INPUT_IDS["batch"], INPUT_IDS["seq"]))
    labels[0, :3] = -100
    labels[1, 5] = -100
    return labels


# --- head_needs_full_logits --------------------------------------------------


def test_plain_llama_head_needs_no_fallback():
    model = _tiny_llama()
    _init_weights(model)
    assert head_needs_full_logits(model) is False


def test_dory_head_needs_the_fallback():
    model = _tiny_dory()
    _init_weights(model)
    assert head_needs_full_logits(model) is True


# --- add_full_logits_head ----------------------------------------------------


def test_full_logits_head_matches_model_logits_on_dory():
    model = _tiny_dory()
    _init_weights(model)
    head = model.get_output_embeddings()
    assert hasattr(head, "logit_scale"), "Dory 1.0's lm_head should carry a per-vocab logit_scale"
    with torch.no_grad():
        torch.nn.init.normal_(head.logit_scale, mean=1.0, std=0.5)
    input_ids = torch.randint(1, DORY_KWARGS["vocab_size"], (INPUT_IDS["batch"], INPUT_IDS["seq"]))
    labels = input_ids.clone()
    labels[0, :3] = -100
    labels[1, 5] = -100

    add_full_logits_head(model, outputs=("log_probs", "is_top1"))
    out = model(input_ids=input_ids, labels=labels, fused_lm_head=True)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits

    mask = labels[:, 1:] != -100
    expected = (
        torch.log_softmax(logits[:, :-1].float(), dim=-1)
        .gather(-1, labels[:, 1:].clamp_min(0).unsqueeze(-1))
        .squeeze(-1)[mask]
    )
    assert torch.allclose(out.log_probs[mask], expected, atol=1e-5)

    expected_top1 = (logits[:, :-1].argmax(-1) == labels[:, 1:]) & mask
    assert torch.equal(out.is_top1, expected_top1)

    out.loss.backward()
    grad = head.logit_scale.grad
    assert grad is not None and grad.abs().sum() > 0


def test_full_logits_head_matches_trl_fused_head_on_llama():
    trl_utils = pytest.importorskip("trl.trainer.utils")
    if not hasattr(trl_utils, "add_fused_lm_head"):
        pytest.skip("trl has no add_fused_lm_head (pre-1.15)")
    if getattr(trl_utils, "_ChunkedLogProbFunction", None) is None:
        pytest.skip("trl's chunked-logprob kernel is unavailable on this install")
    if not torch.cuda.is_available():
        pytest.skip("trl's fused head runs a Triton kernel that needs CUDA")

    model_a = _tiny_llama().to("cuda")
    model_b = _tiny_llama().to("cuda")
    model_b.load_state_dict(model_a.state_dict())
    input_ids = torch.randint(1, LLAMA_KWARGS["vocab_size"], (INPUT_IDS["batch"], INPUT_IDS["seq"])).to("cuda")
    labels = _labels().to("cuda")

    outputs = ("log_probs", "entropy", "is_top1")
    add_full_logits_head(model_a, outputs=outputs)
    trl_utils.add_fused_lm_head(model_b, outputs=outputs)

    out_a = model_a(input_ids=input_ids, labels=labels, fused_lm_head=True)
    out_b = model_b(input_ids=input_ids, labels=labels, fused_lm_head=True)

    assert torch.allclose(out_a.log_probs, out_b.log_probs, atol=1e-4)
    assert torch.allclose(out_a.entropy, out_b.entropy, atol=1e-4)
    assert torch.equal(out_a.is_top1, out_b.is_top1)


def test_install_routes_cpu_llama_to_the_full_logits_head():
    """Without Triton+CUDA trl's fused head crashes; the wrapper must fall back."""
    trl_utils = pytest.importorskip("trl.trainer.utils")
    if not hasattr(trl_utils, "add_fused_lm_head"):
        pytest.skip("trl has no add_fused_lm_head (pre-1.15)")
    assert install()

    model = _tiny_llama()
    _init_weights(model)
    input_ids = torch.randint(1, LLAMA_KWARGS["vocab_size"], (INPUT_IDS["batch"], INPUT_IDS["seq"]))
    labels = _labels()

    trl_utils.add_fused_lm_head(model, outputs=("log_probs", "entropy"))
    out = model(input_ids=input_ids, labels=labels, fused_lm_head=True)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits

    mask = labels[:, 1:] != -100
    expected = (
        torch.log_softmax(logits[:, :-1].float(), dim=-1)
        .gather(-1, labels[:, 1:].clamp_min(0).unsqueeze(-1))
        .squeeze(-1)[mask]
    )
    assert torch.allclose(out.log_probs[mask], expected, atol=1e-4)


# --- install -----------------------------------------------------------------


def test_a_directly_built_trl_sft_trainer_installs_the_wrapper(tmp_path, monkeypatch):
    """No factory in the path: UnifiedTrainerBase.__init__ must install it itself.

    Earlier tests in this file call install(), so trl's name may already be
    wrapped when this test starts; reset it to the unwrapped original first so
    the assertion actually exercises the trainer's own install path.
    """
    trl_utils = pytest.importorskip("trl.trainer.utils")
    if not hasattr(trl_utils, "add_fused_lm_head"):
        pytest.skip("trl has no add_fused_lm_head (pre-1.15)")
    original = trl_utils.add_fused_lm_head
    while getattr(original, _WRAPPER_FLAG, False):
        original = original.__wrapped__  # functools.wraps leaves the unwrapped original here
    monkeypatch.setattr(trl_utils, "add_fused_lm_head", original)
    assert not getattr(trl_utils.add_fused_lm_head, _WRAPPER_FLAG, False)
    from aligntune.backends.trl.sft.sft_generation import TRLSFTTrainer
    from aligntune.core.sft.config import (
        DatasetConfig,
        LoggingConfig,
        ModelConfig,
        PeftConfigData,
        SFTConfig,
        TrainingConfig,
    )

    config = SFTConfig(
        model=ModelConfig(name_or_path="tiny-random", max_seq_length=32, precision="fp32",
                          peft=PeftConfigData(enabled=True, rank=2, alpha=4, dropout=0.0)),
        dataset=DatasetConfig(name="in-memory"),
        train=TrainingConfig(max_steps=1, epochs=1, per_device_batch_size=2),
        logging=LoggingConfig(output_dir=str(tmp_path), loggers=[]),
    )
    TRLSFTTrainer(config)
    assert getattr(trl_utils.add_fused_lm_head, "_aligntune_full_logits_head", False)


def test_install_is_idempotent_and_wraps_sft_trainer():
    assert install() == install()
    trl_utils = pytest.importorskip("trl.trainer.utils")
    if not hasattr(trl_utils, "add_fused_lm_head"):
        pytest.skip("trl has no add_fused_lm_head (pre-1.15)")
    # Imported after install(): _rebind only touches already-imported modules,
    # so a module bound later must pick the wrapper up from trl.trainer.utils
    sft_trainer = pytest.importorskip("trl.trainer.sft_trainer")
    assert getattr(sft_trainer.add_fused_lm_head, "_aligntune_full_logits_head", False)


def test_raft_trainer_installs_the_wrapper_before_trl_init(monkeypatch):
    """RaftTrainer subclasses trl's SFTTrainer directly, bypassing UnifiedTrainerBase."""
    trl_utils = pytest.importorskip("trl.trainer.utils")
    if not hasattr(trl_utils, "add_fused_lm_head"):
        pytest.skip("trl has no add_fused_lm_head (pre-1.15)")
    original = trl_utils.add_fused_lm_head
    while getattr(original, _WRAPPER_FLAG, False):
        original = original.__wrapped__
    monkeypatch.setattr(trl_utils, "add_fused_lm_head", original)
    from aligntune.backends.trl.raft.raft_trainer import RaftTrainer
    from trl import SFTTrainer

    seen = []
    monkeypatch.setattr(
        SFTTrainer, "__init__",
        lambda self, *a, **k: seen.append(getattr(trl_utils.add_fused_lm_head, _WRAPPER_FLAG, False)),
    )
    RaftTrainer()
    assert seen == [True]


# --- Round 2: install on package import, device decided per call -------------------------------------------------

def test_importing_the_trl_backend_installs_the_fallback():
    """Trainers built directly on trl (RAFT, for one) never reach UnifiedTrainerBase."""
    import os
    import subprocess
    import sys

    trl_utils = pytest.importorskip("trl.trainer.utils")
    if not hasattr(trl_utils, "add_fused_lm_head"):
        pytest.skip("trl has no add_fused_lm_head (1.7.1)")
    code = (
        "import trl.trainer.utils as u\n"
        "assert not getattr(u.add_fused_lm_head, '_aligntune_full_logits_head', False)\n"
        "import aligntune.backends.trl\n"
        "assert getattr(u.add_fused_lm_head, '_aligntune_full_logits_head', False)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
    )
    assert result.returncode == 0, result.stderr[-2000:]


def test_fused_or_full_logits_is_decided_on_every_call(monkeypatch):
    """trl patches the model before accelerate moves it: the head's device is read per call, not at patch time."""
    from types import SimpleNamespace

    from transformers import LlamaConfig, LlamaForCausalLM

    from aligntune.backends.trl.fused_head import _add_per_call_dispatch

    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(**LLAMA_KWARGS)).eval()
    state = {"device": "cpu"}
    monkeypatch.setattr(
        model, "get_output_embeddings",
        lambda: SimpleNamespace(weight=SimpleNamespace(device=SimpleNamespace(type=state["device"]))),
    )

    def fake_trl_fused_head(model, temperature=1.0, cast_lm_head_to_fp32=False, outputs=("log_probs",)):
        model.forward = lambda *args, **kwargs: "TRL FUSED KERNEL"

    _add_per_call_dispatch(model, fake_trl_fused_head, 1.0, False, ("log_probs",))
    ids = torch.randint(0, 64, (2, 8))
    cpu_out = model(input_ids=ids, labels=ids, fused_lm_head=True)
    assert cpu_out != "TRL FUSED KERNEL" and cpu_out.log_probs is not None
    state["device"] = "cuda"  # the head moved after the patch was installed
    assert model(input_ids=ids, labels=ids, fused_lm_head=True) == "TRL FUSED KERNEL"
    state["device"] = "cpu"
    assert model(input_ids=ids, labels=ids, fused_lm_head=True) != "TRL FUSED KERNEL"
