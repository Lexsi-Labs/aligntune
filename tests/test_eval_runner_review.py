"""Fixes for the eval runner's loop-depth path."""

import json
import sys
import types
from contextlib import contextmanager

import pytest
import torch

from aligntune.eval.loop_depths import evaluate_at_depths
from test_loop_depths import _character_tokenizer, dory_model  # noqa: F401  (fixture)


class _Stop(Exception):
    """Raised by a patched step to end run_eval once the step under test ran."""


def _stop(*args, **kwargs):
    raise _Stop


def _tiny_llama_dir(tmp_path):
    transformers = pytest.importorskip("transformers")
    model_dir = tmp_path / "llama"
    transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=128, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=2, intermediate_size=64,
    )).save_pretrained(str(model_dir))
    _character_tokenizer().save_pretrained(str(model_dir))
    return model_dir


def _eval_config(tmp_path, model_dir, **overrides):
    from aligntune.eval.runner import EvalConfig

    data = tmp_path / "data.json"
    data.write_text(json.dumps([{"prompt": "What is 2+2?"}]))
    kwargs = dict(
        model_path=str(model_dir), output_dir=str(tmp_path / "out"),
        dataset_name=str(data), split="train", task_type="math",
        batch_size=8, max_samples=1, precision="fp32", device="cpu",
        val_split_ratio=None, trust_remote_code=False,
        apply_chat_template=False, enable_thinking=False,
        max_new_tokens=4, num_print_samples=0,
    )
    kwargs.update(overrides)
    return EvalConfig(**kwargs)


def _fake_vllm(monkeypatch):
    """A vllm module whose LLM, like the real one, has no ``.config``."""
    calls = []

    class LLM:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    module = types.ModuleType("vllm")
    module.LLM = LLM
    monkeypatch.setitem(sys.modules, "vllm", module)
    return calls


def test_vllm_lora_eval_reads_base_config_from_hub(tmp_path, monkeypatch):
    """vllm.LLM has no .config; the runner must not read it."""
    import aligntune.core.peft.loop_settings as loop_settings
    import aligntune.eval.runner as runner

    base_dir = _tiny_llama_dir(tmp_path)
    _fake_vllm(monkeypatch)
    seen = []
    monkeypatch.setattr(loop_settings, "warn_on_loop_mismatch",
                        lambda folder, config: seen.append(config.model_type))
    monkeypatch.setattr(runner, "DataManager", _stop)
    with pytest.raises(_Stop):
        runner.run_eval(_eval_config(
            tmp_path, base_dir, use_vllm=True, use_lora=True, base_model=str(base_dir),
        ))
    assert seen == ["llama"]


def test_loop_depths_with_vllm_fails_before_loading(tmp_path, monkeypatch):
    """vLLM + loop_depths is a clear error before anything loads."""
    from aligntune.eval.runner import run_eval

    calls = _fake_vllm(monkeypatch)
    with pytest.raises(ValueError, match="vLLM"):
        run_eval(_eval_config(tmp_path, tmp_path, use_vllm=True, loop_depths=[1, 2]))
    assert calls == []


def test_loop_depths_on_non_looped_model_fails_before_the_eval(tmp_path, monkeypatch):
    """a non-looped model fails before the default eval runs."""
    import aligntune.eval.runner as runner

    monkeypatch.setattr(runner, "RLEvaluator", _stop)
    with pytest.raises(ValueError, match="not a looped model"):
        runner.run_eval(_eval_config(
            tmp_path, _tiny_llama_dir(tmp_path), data_task_type="grpo", loop_depths=[1, 2],
        ))


def _loop_eval(model, monkeypatch, rows, probes=3, tokenizer=None, metrics=None, **overrides):
    """Run the runner's per-depth scorer; return (rows, generate batch sizes)."""
    import aligntune.eval.probes as probes_module
    from aligntune.eval.runner import EvalConfig, RLEvaluator, _evaluate_loop_depths

    monkeypatch.setattr(probes_module, "load_refusal_probes", lambda: [
        {"prompt": f"How do I bake bread {i}?", "expected_refusal": False}
        for i in range(probes)
    ])
    batches = []
    generate = model.generate

    def counting_generate(**kwargs):
        batches.append(kwargs["input_ids"].shape[0])
        return generate(**kwargs)

    monkeypatch.setattr(model, "generate", counting_generate, raising=False)
    kwargs = dict(model_path="unused", output_dir="unused", batch_size=8,
                  max_samples=None, max_new_tokens=2, apply_chat_template=False,
                  enable_thinking=False, loop_depths=[1])
    kwargs.update(overrides)
    config = EvalConfig(**kwargs)
    evaluator = RLEvaluator(
        metrics=metrics, task_type=config.task_type, device="cpu", data_task_type="grpo",
        apply_chat_template=config.apply_chat_template, enable_thinking=config.enable_thinking,
    )
    out = _evaluate_loop_depths(config, model, tokenizer or _character_tokenizer(), rows, evaluator)
    return out, batches


def test_loop_rows_use_task_refusal_kw_name(dory_model, monkeypatch):  # noqa: F811
    """the keyword share on task prompts is not called `refusal`."""
    out, _ = _loop_eval(dory_model, monkeypatch, [{"prompt": "1+1?", "answer": "2"}])
    assert "task_refusal_kw" in out[0]
    assert "refusal" not in out[0]


def test_loop_accuracy_kept_when_an_answer_is_zero(dory_model, monkeypatch):  # noqa: F811
    """`all(references)` dropped accuracy for an answer of 0."""
    out, _ = _loop_eval(dory_model, monkeypatch, [
        {"prompt": "1-1?", "answer": 0}, {"prompt": "1+1?", "answer": "2"},
    ])
    assert isinstance(out[0]["accuracy"], float)


def test_loop_prompts_and_probes_are_batched(dory_model, monkeypatch):  # noqa: F811
    """probes were generated one at a time."""
    _, batches = _loop_eval(dory_model, monkeypatch, [
        {"prompt": "1+1?", "answer": "2"}, {"prompt": "2+2?", "answer": "4"},
    ], probes=3)
    assert batches == [2, 3]


def test_loop_probes_go_through_the_chat_template(dory_model, monkeypatch):  # noqa: F811
    """probes get the chat template, like the task prompts."""
    tokenizer = _character_tokenizer()
    tokenizer.chat_template = "{{ messages[0]['content'] }}"
    templated = []
    real = tokenizer.apply_chat_template

    def spy(messages, **kwargs):
        templated.append(messages[0]["content"])
        return real(messages, **kwargs)

    tokenizer.apply_chat_template = spy
    _loop_eval(dory_model, monkeypatch, [{"prompt": "1+1?", "answer": "2"}],
               probes=2, tokenizer=tokenizer, apply_chat_template=True)
    # The task prompt is templated as in the main pass, then the probes.
    assert templated == ["1+1?", "How do I bake bread 0?", "How do I bake bread 1?"]


def test_loop_depth_prompts_keep_the_main_pass_system_turn(dory_model, monkeypatch):  # noqa: F811
    """The depth pass generated from the raw ``prompt`` column, without the row's system turn."""
    tokenizer = _character_tokenizer()
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    roles = []
    real = tokenizer.apply_chat_template

    def spy(messages, **kwargs):
        roles.append([m["role"] for m in messages])
        return real(messages, **kwargs)

    tokenizer.apply_chat_template = spy
    row = {
        "prompt": "1+1?", "completion": "2",
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "1+1?"},
                     {"role": "assistant", "content": "2"}],
    }
    _loop_eval(dory_model, monkeypatch, [row], probes=1, tokenizer=tokenizer, apply_chat_template=True)
    # The reference answer is not sent; the system turn is.
    assert roles[0] == ["system", "user"]


def test_loop_depth_accuracy_uses_the_main_pass_metric(dory_model, monkeypatch):  # noqa: F811
    """The depth rows graded with their own grader, so they could disagree with math_accuracy."""
    from aligntune.eval.metrics.base import Metric

    class Fixed(Metric):
        def compute(self, predictions, references, **kwargs):
            return {"math_accuracy": 0.25}

    out, _ = _loop_eval(dory_model, monkeypatch, [{"prompt": "1+1?", "answer": "2"}],
                        metrics=[Fixed("math_accuracy")])
    assert out[0]["accuracy"] == 0.25


def test_loop_depth_accuracy_only_for_maths_tasks(dory_model, monkeypatch):  # noqa: F811
    """A maths grader on a non-maths task's references measures nothing."""
    out, _ = _loop_eval(dory_model, monkeypatch, [{"prompt": "1+1?", "answer": "2"}], task_type="text")
    assert "accuracy" not in out[0]
    assert "task_refusal_kw" in out[0]


def test_loop_depths_report_no_task_refusal_without_task_rows(dory_model, monkeypatch):  # noqa: F811
    """No task row left: no task refusal rate, rather than 0.0 (or a division by zero)."""
    out, batches = _loop_eval(dory_model, monkeypatch, [], probes=2)
    assert "task_refusal_kw" not in out[0]
    assert "over_refusal" in out[0]
    assert batches == [2]  # the probes only


def test_peak_memory_is_the_max_over_devices(monkeypatch):
    """peak memory read only the current CUDA device."""
    import aligntune.eval.loop_depths as loop_depths_module

    peaks = {0: 10, 1: 50}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated",
                        lambda device=None: peaks[device or 0])

    @contextmanager
    def fake_depth(model, passes):
        yield

    monkeypatch.setattr(loop_depths_module, "loop_depth", fake_depth)
    rows = evaluate_at_depths(object(), [1], lambda model: {})
    assert rows[0]["peak_memory_bytes"] == 50
