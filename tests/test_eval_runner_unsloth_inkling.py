"""Eval runner on the Unsloth path with a looped Inkling checkpoint (GPU run g1_unsloth, eval_runner_unsloth.json).

``unsloth`` is not installed on CPU, so a small stand-in module plays it: ``FastModel`` loads the real tiny
Inkling and, as on the GPU, hands back a multimodal processor as the tokenizer; ``FastLanguageModel`` refuses.
Everything in the runner and the evaluator runs for real.
"""
import json
import sys
import types

import pytest

transformers = pytest.importorskip("transformers")
from test_loop_depths import (  # noqa: E402
    DORY_KWARGS, INKLING_TEXT, _character_tokenizer, _initialise,
)

for _name in ("Inkling2LoopTextConfig", "Inkling2LoopForCausalLM", "DoryConfig", "DoryForCausalLM"):
    if getattr(transformers, _name, None) is None:
        pytest.skip(f"transformers has no {_name}", allow_module_level=True)


class _TextProcessor(transformers.ProcessorMixin):
    """Like Unsloth's multimodal processor: strings passed positionally are read as images."""

    attributes = ["tokenizer"]
    tokenizer_class = "PreTrainedTokenizerFast"

    def __call__(self, images=None, text=None, **kwargs):
        if images is not None:
            raise RuntimeError("decode_image: Unsupported image file")
        return self.tokenizer(text, **kwargs)

    def __getattr__(self, name):
        if name in ("padding_side", "pad_token", "pad_token_id", "eos_token_id", "eos_token", "chat_template"):
            return getattr(self.tokenizer, name)
        raise AttributeError(name)


def _fake_unsloth(monkeypatch, loaders):
    module = types.ModuleType("unsloth")

    class FastModel:
        @staticmethod
        def from_pretrained(model_name, **kwargs):
            loaders.append("FastModel")
            model = transformers.AutoModelForCausalLM.from_pretrained(model_name)
            return model, _TextProcessor(_character_tokenizer())

        @staticmethod
        def for_inference(model):
            return model

    class FastLanguageModel(FastModel):
        @staticmethod
        def from_pretrained(model_name, **kwargs):
            loaders.append("FastLanguageModel")
            raise AssertionError("FastLanguageModel cannot load the multimodal Inkling class")

    module.FastModel, module.FastLanguageModel = FastModel, FastLanguageModel
    monkeypatch.setitem(sys.modules, "unsloth", module)


def _config(tmp_path, model_dir, **overrides):
    from aligntune.eval.runner import EvalConfig

    data = tmp_path / "data.json"
    data.write_text(json.dumps([
        {"prompt": "What is 2+2?", "completion": "2+2=4 #### 4"},
        {"prompt": "What is 0+0?", "completion": "0+0=0 #### 0"},
    ]))
    kwargs = dict(
        model_path=str(model_dir), output_dir=str(tmp_path / "out"),
        dataset_name=str(data), split="train", task_type="math",
        batch_size=2, max_samples=2, precision="fp32", device="cpu",
        val_split_ratio=None, trust_remote_code=False, apply_chat_template=False,
        enable_thinking=False, max_new_tokens=4, num_print_samples=0, loop_depths=[1, 2],
    )
    kwargs.update(overrides)
    return EvalConfig(**kwargs)


def test_unsloth_inkling_eval_uses_fastmodel_and_the_text_tokenizer(tmp_path, monkeypatch):
    from aligntune.eval.runner import run_eval

    model_dir = tmp_path / "inkling"
    _initialise(transformers.Inkling2LoopForCausalLM(transformers.Inkling2LoopTextConfig(**INKLING_TEXT))
                ).save_pretrained(str(model_dir))
    _character_tokenizer().save_pretrained(str(model_dir))
    loaders = []
    _fake_unsloth(monkeypatch, loaders)

    results = run_eval(_config(tmp_path, model_dir, use_unsloth=True))

    assert loaders == ["FastModel"]
    assert [row["depth"] for row in results["loop_depth_rows"]] == [1, 2]


def test_loop_depths_scores_accuracy_from_the_completion_column(tmp_path):
    """DataManager rows carry the answer under ``completion``; accuracy used to be dropped."""
    from aligntune.eval.runner import run_eval

    model_dir = tmp_path / "dory"
    _initialise(transformers.DoryForCausalLM(transformers.DoryConfig(**DORY_KWARGS))).save_pretrained(str(model_dir))
    _character_tokenizer().save_pretrained(str(model_dir))

    rows = run_eval(_config(tmp_path, model_dir))["loop_depth_rows"]

    assert len(rows) == 2
    for row in rows:
        assert isinstance(row["accuracy"], float) and 0.0 <= row["accuracy"] <= 1.0


def test_text_tokenizer_keeps_a_chat_template_stored_on_the_processor_only():
    from aligntune.eval.rl_evaluator import text_tokenizer

    inner = _character_tokenizer()
    inner.chat_template = None
    processor = _TextProcessor(inner, chat_template="{{ messages[0]['content'] }}")
    assert text_tokenizer(processor) is inner
    assert inner.chat_template == "{{ messages[0]['content'] }}"
    assert text_tokenizer(inner) is inner
