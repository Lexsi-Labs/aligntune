"""The post-training sample check (aligntune.core.sample_check): the classifier, the runner and the trainer hook."""
import json
from types import SimpleNamespace

import pytest

from aligntune.core import sample_check
from aligntune.core.sample_check import SampleCheckFailed, broken_reason, check_settings, run_sample_check

# --- the classifier ---------------------------------------------------------------------------


@pytest.mark.parametrize("text,reason", [
    ("", "empty"),
    ("   \n ", "empty"),
    ("?!?! ... ---", "empty"),
    ("," * 40, "empty"),  # no letter at all: empty comes first
    ("EDIT" + "ugo" * 20, "token_loop"),
    ("The answer is " + "fo" * 20, "token_loop"),
    ("Step 1: " + "," * 40, "punctuation_run"),
    ("Result" + "!" * 15, "punctuation_run"),
    ("Understanding " * 60, "repeated_bigrams"),
    ("the cat sat " * 10, "repeated_bigrams"),
])
def test_broken_answers_are_flagged(text, reason):
    assert broken_reason(text) == reason


@pytest.mark.parametrize("text", [
    "I'm sorry, but I can't help with that.",
    "Paris is the capital of France. It lies on the Seine and has about two million people.",
    "| a | b |\n|--------------------|----------|\n| 1 | 2 |",
    "# Title\n\n" + "=" * 40 + "\n" + "*" * 20 + "\n" + "_" * 20 + "\nSome text.",
    "┌" + "─" * 30 + "┐\n│ Total: 42 │",  # a box drawn with box-drawing characters
    "Step 1: 12 * 3 = 36\nStep 2: 36 + 4 = 40\n#### 40",
    "Supercalifragilisticexpialidocious is a long word that is not a loop.",
    "Wait" + "!" * 14 + " is one mark short of a run.",
])
def test_normal_answers_pass(text):
    assert broken_reason(text) is None


@pytest.mark.parametrize("text", [
    "भारत की राजधानी नई दिल्ली है। यह एक बहुत बड़ा शहर है और यहाँ बहुत लोग रहते हैं।",  # Hindi
    "日本の首都は東京です。東京は大きな都市で、多くの人が住んでいます。",  # Japanese, no spaces
    "中国的首都是北京，北京是一个历史悠久的城市。",  # Chinese, no spaces
    "La capitale de la France est Paris, une ville tres peuplee au bord de la Seine.",
    "Привет! Как дела? Сегодня хорошая погода, и мы идём гулять в парк.",
])
def test_normal_non_english_lines_are_not_flagged(text):
    assert broken_reason(text) is None


def test_settings_defaults_and_validation():
    settings = check_settings({"enabled": True}, seed=7)
    assert settings == {**sample_check.DEFAULTS, "enabled": True, "seed": 7}
    assert sample_check.DEFAULTS["n"] == 16 and sample_check.DEFAULTS["max_new_tokens"] == 128
    assert sample_check.DEFAULTS["max_broken_share"] == 0.25 and sample_check.DEFAULTS["on_fail"] is None
    with pytest.raises(ValueError, match="unknown key"):
        check_settings({"max_brokn_share": 0.5})
    with pytest.raises(ValueError, match="on_fail"):
        check_settings({"on_fail": "ignore"})
    assert check_settings(False)["enabled"] is False


def test_default_is_on_and_the_environment_switch_turns_it_off(monkeypatch):
    monkeypatch.delenv("ALIGNTUNE_SAMPLE_CHECK", raising=False)
    assert sample_check.DEFAULTS["enabled"] is True and check_settings(None)["enabled"] is True
    monkeypatch.setenv("ALIGNTUNE_SAMPLE_CHECK", "0")  # what the test suite sets (conftest)
    assert check_settings(None)["enabled"] is False and check_settings({"enabled": True})["enabled"] is True


# --- the runner -------------------------------------------------------------------------------

REASONS = ("empty", "token_loop", "punctuation_run", "repeated_bigrams")
PROMPTS = [{"prompt": f"Question {i}?", "source": "eval"} for i in range(8)]


def test_runner_writes_jsonl_and_summary(tmp_path, capsys):
    answers = ["A fine answer."] * 6 + ["So" + "," * 30, "lalalalalalalalalalalalalalalala"]
    summary = run_sample_check(
        SimpleNamespace(training=False), None, PROMPTS, tmp_path,
        generate=lambda model, tok, texts, k: answers[: len(texts)],
    )
    assert summary["broken"] == 2 and summary["broken_share"] == 0.25 and summary["passed"] is True
    rows = [json.loads(line) for line in (tmp_path / sample_check.SAMPLES_FILE).read_text().splitlines()]
    assert len(rows) == 8 and rows[6]["reason"] == "punctuation_run" and rows[7]["reason"] == "token_loop"
    assert rows[0] == {"index": 0, "source": "eval", "templated": None, "prompt": "Question 0?",
                       "answer": "A fine answer.", "broken": False, "reason": None}
    assert "Sample check: 2/8 broken" in capsys.readouterr().out


def test_runner_generates_at_the_given_loop_depth(tmp_path):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "DoryConfig"):
        pytest.skip("this transformers has no Dory")
    from aligntune.eval.loop_depths import get_loop_passes

    model = transformers.DoryForCausalLM(transformers.DoryConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=6,
        n_input_layers=2, n_recurrent_layers=2, n_output_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, sliding_window=16, max_position_embeddings=64,
        layer_types=["sliding_attention", "mlp", "full_attention", "mlp", "full_attention", "mlp"],
    ))
    before = get_loop_passes(model)
    seen = []
    run_sample_check(model, None, PROMPTS[:2], tmp_path, loop_depth=1,
                     generate=lambda m, t, x, k: seen.append(get_loop_passes(m)) or ["ok answer"] * len(x))
    assert seen == [1] and get_loop_passes(model) == before


# --- which trainers run it ----------------------------------------------------------------------

def test_the_causal_lm_trainers_opt_in():
    pytest.importorskip("trl")
    import importlib

    for module, name in [
        ("trl.sft.sft_generation", "TRLSFTTrainer"), ("trl.rl.dpo.dpo", "TRLDPOTrainer"),
        ("trl.rl.grpo.grpo", "TRLGRPOTrainer"), ("trl.rl.gspo.gspo", "TRLGSPOTrainer"),
        ("unsloth.sft.sft", "UnslothSFTTrainer"), ("unsloth.rl.dpo.dpo", "UnslothDPOTrainer"),
        ("unsloth.rl.grpo.grpo", "UnslothGRPOTrainer"),
    ]:
        try:
            trainer_module = importlib.import_module(f"aligntune.backends.{module}")
        except Exception:  # an Unsloth module that cannot be imported without Unsloth
            if module.startswith("unsloth."):
                continue
            raise
        assert getattr(trainer_module, name).SAMPLE_CHECK is True, name
    from aligntune.backends.trl.sft.sft_classification import TextClassificationTrainer

    assert TextClassificationTrainer.SAMPLE_CHECK is False


def test_a_typo_in_the_settings_fails_before_training(tmp_path):
    pytest.importorskip("trl")
    from aligntune.core.backend_factory import create_sft_trainer

    with pytest.raises(ValueError, match="unknown key"):
        create_sft_trainer(model_name="tiny", dataset_name="rows", backend="trl", output_dir=str(tmp_path),
                           sample_check={"max_brokn_share": 0.5})


# --- the trainer hook (end to end on a tiny TRL SFT run) --------------------------------------

COMMON = dict(
    backend="trl", num_epochs=1, batch_size=2, max_seq_length=32, use_peft=False, max_steps=1,
    device_map="cpu", report_to="none", save_strategy="no", eval_strategy="no", loggers=[],
)
ROWS = [{"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}
        for i in range(12)]


@pytest.fixture
def tiny_gpt2(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate(["<pad>", "<bos>", "<eos>", "<unk>"] + [chr(c) for c in range(32, 127)])}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<bos>", eos_token="<eos>",
                                        pad_token="<pad>", unk_token="<unk>")
    tokenizer.chat_template = (
        "{% for m in messages %}{% if m['role'] == 'user' %}<u>{{ m['content'] }}"
        "{% else %}<a>{{ m['content'] }}<eos>{% endif %}{% endfor %}{% if add_generation_prompt %}<a>{% endif %}"
    )
    path = tmp_path / "tiny-gpt2"
    GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_positions=128, n_embd=32, n_layer=2, n_head=2,
                               pad_token_id=0, bos_token_id=1, eos_token_id=2)).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


def _sft(tmp_path, tiny_gpt2, **options):
    pytest.importorskip("trl")
    from aligntune.core.backend_factory import create_sft_trainer

    data = tmp_path / "chat.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in ROWS), encoding="utf-8")
    return create_sft_trainer(model_name=tiny_gpt2, dataset_name=str(data),
                              **{**COMMON, "output_dir": str(tmp_path / "out"), **options})


def test_gibberish_after_training_fails_the_run_after_saving(tmp_path, tiny_gpt2, monkeypatch):
    monkeypatch.setattr(sample_check, "generate_greedy", lambda m, t, x, k, batch_size=4, window=None: ["Answer:" + ",,,," * 10] * len(x))
    trainer = _sft(tmp_path, tiny_gpt2, sample_check={"enabled": True, "n": 8, "on_fail": "error"})
    with pytest.raises(SampleCheckFailed, match="8 of 8 post-training answers are broken"):
        trainer.train()
    out = tmp_path / "out"
    assert (out / "model.safetensors").is_file() or any(out.glob("*.safetensors"))  # saved before the failure
    assert trainer.sample_check["passed"] is False and trainer.sample_check["reasons"] == {"punctuation_run": 8}
    params = json.loads((out / "lexsi_provenance.json").read_text())["params"]
    assert params["backend_requested"] == "trl" and params["backend_used"] == "trl"
    rows = (out / sample_check.SAMPLES_FILE).read_text().splitlines()
    assert len(rows) == 8 and all(json.loads(r)["source"] == "train" for r in rows)  # no eval split here


def test_a_model_that_is_not_looped_only_warns_by_default(tmp_path, tiny_gpt2, monkeypatch, caplog):
    monkeypatch.setattr(sample_check, "generate_greedy", lambda m, t, x, k, batch_size=4, window=None: ["Answer:" + ",,,," * 10] * len(x))
    trainer = _sft(tmp_path, tiny_gpt2, sample_check={"enabled": True, "n": 8})
    trainer.train()  # no SampleCheckFailed: GPT-2 is not a looped model
    assert trainer.sample_check["passed"] is False
    assert "Sample check failed" in caplog.text
    assert (tmp_path / "out" / sample_check.SAMPLES_FILE).is_file()


def test_looped_means_model_loop_or_a_looped_architecture():
    transformers = pytest.importorskip("transformers")
    config = SimpleNamespace(model=SimpleNamespace(loop={"num_passes": 2}))
    plain = SimpleNamespace(config=transformers.GPT2Config())
    assert sample_check._looped(plain, config) is True
    assert sample_check._looped(plain, SimpleNamespace(model=SimpleNamespace(loop={}))) is False
    if hasattr(transformers, "DoryConfig"):
        assert sample_check._looped(SimpleNamespace(config=transformers.DoryConfig()), SimpleNamespace()) is True


def test_good_text_passes_and_warn_mode_does_not_raise(tmp_path, tiny_gpt2, monkeypatch):
    monkeypatch.setattr(sample_check, "generate_greedy",
                        lambda m, t, x, k, batch_size=4, window=None: ["A short, clear answer to the question."] * len(x))
    trainer = _sft(tmp_path, tiny_gpt2, sample_check={"enabled": True, "n": 4})
    trainer.train()
    assert trainer.sample_check["passed"] is True and trainer.sample_check["samples"] == 4

    monkeypatch.setattr(sample_check, "generate_greedy", lambda m, t, x, k, batch_size=4, window=None: [""] * len(x))
    trainer = _sft(tmp_path, tiny_gpt2, output_dir=str(tmp_path / "warn"),
                   sample_check={"enabled": True, "n": 4, "on_fail": "warn"})
    trainer.train()
    assert trainer.sample_check["passed"] is False


def test_real_greedy_generation_on_a_tiny_model(tmp_path, tiny_gpt2):
    """No stub: the tiny random model's own greedy answers are generated and classified (warn only)."""
    trainer = _sft(tmp_path, tiny_gpt2, sample_check={"enabled": True, "n": 3, "max_new_tokens": 8, "on_fail": "warn"})
    trainer.train()
    assert trainer.sample_check["samples"] == 3
    rows = [json.loads(r) for r in (tmp_path / "out" / sample_check.SAMPLES_FILE).read_text().splitlines()]
    # The prompts are the trainer's messages through the chat template, as TRL formats them for training.
    assert all(r["templated"] and r["prompt"].startswith("<u>q") and r["prompt"].endswith("<a>") for r in rows)
    assert all(isinstance(r["answer"], str) and r["reason"] in (None, *REASONS) for r in rows)


def test_check_is_skipped_with_a_warning_when_it_cannot_run(tmp_path, caplog):
    config = SimpleNamespace(train=SimpleNamespace(sample_check={"enabled": True}, seed=1),
                             logging=SimpleNamespace(output_dir=str(tmp_path)))
    trainer = SimpleNamespace(config=config, model=None, tokenizer=None)
    assert "skipped" in sample_check.check_after_training(trainer)
    assert "Sample check skipped" in caplog.text


def test_prompts_follow_the_trainer_order_and_template():
    class Tok:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
            return "|".join(m["content"] for m in messages) + f"|gen thinking={kwargs.get('enable_thinking')}"

    row = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
           "prompt": "hi", "completion": "yo", "chat_template_kwargs": {"enable_thinking": True}}
    assert sample_check._prompt_text(row, Tok()) == ("hi|gen thinking=True", True)
    assert sample_check._prompt_text({"prompt": "plain"}, Tok()) == ("plain", False)
    assert sample_check._prompt_text({"prompt": [{"role": "user", "content": "x"}]}, Tok())[1] is True
    assert sample_check._prompt_text({"text": "abcdef"}, Tok()) == ("abc", False)
    assert sample_check._prompt_text({"prompt": "hi"}, Tok(), chat_prompts=True) == ("hi|gen thinking=False", True)


def _rows_of(prefix, count):
    return [{"prompt": f"{prefix} {i}?"} for i in range(count)]


def test_few_eval_rows_are_topped_up_from_training_rows():
    picked = sample_check.pick_prompts(_rows_of("eval", 3), _rows_of("train", 20), None, n=16, seed=1)
    assert [p["source"] for p in picked].count("eval") == 3 and len(picked) == 16
    picked = sample_check.pick_prompts(_rows_of("eval", 10), _rows_of("train", 20), None, n=16, seed=1)
    assert {p["source"] for p in picked} == {"eval"} and len(picked) == 10  # 8 or more: no top-up


def _fake_trainer(tmp_path, eval_rows, train_rows, **settings):
    config = SimpleNamespace(train=SimpleNamespace(sample_check={"enabled": True, **settings}, seed=1),
                             model=SimpleNamespace(loop={"num_passes": 3}),  # looped: on_fail defaults to error
                             logging=SimpleNamespace(output_dir=str(tmp_path)))
    model = SimpleNamespace(generate=None, config=SimpleNamespace(model_type="gpt2"), training=False)
    return SimpleNamespace(config=config, trainer=None, model=model, tokenizer=object(),
                           eval_dataset=eval_rows, train_dataset=train_rows)


def test_fewer_than_eight_prompts_only_warns(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(sample_check, "generate_greedy", lambda m, t, x, k, batch_size=4, window=None: [""] * len(x))
    monkeypatch.setattr(sample_check, "_trained_depth", lambda *a: None)
    summary = sample_check.check_after_training(_fake_trainer(tmp_path, _rows_of("eval", 3), _rows_of("train", 2)))
    assert summary["samples"] == 5 and summary["passed"] is False  # no SampleCheckFailed
    assert "only 5 prompts" in caplog.text
    with pytest.raises(SampleCheckFailed):  # 8 prompts on a looped model: the default is an error
        sample_check.check_after_training(_fake_trainer(tmp_path, _rows_of("eval", 3), _rows_of("train", 9)))


def test_skipped_under_zero3_with_more_than_one_process(tmp_path, monkeypatch, caplog):
    import logging

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("ACCELERATE_DEEPSPEED_ZERO_STAGE", "3")
    caplog.set_level(logging.INFO, logger=sample_check.logger.name)
    assert sample_check.check_after_training(_fake_trainer(tmp_path, _rows_of("eval", 9), [])) is None
    assert "DeepSpeed ZeRO-3" in caplog.text
    assert not (tmp_path / sample_check.SAMPLES_FILE).exists()


def test_prompts_without_room_for_an_answer_are_passed_over(tmp_path, monkeypatch):
    """Under Unsloth the room ends at the training max_seq_length; elsewhere at the model's positions."""
    model = SimpleNamespace(generate=None, config=SimpleNamespace(model_type="gpt2", n_positions=1000),
                            training=False, max_seq_length=40)
    assert sample_check._window(model) == 1000 and sample_check._window(model, unsloth=True) == 40

    class UnslothTrainer(SimpleNamespace):
        __module__ = "aligntune.backends.unsloth.rl.dpo.dpo"

    seen = {}
    monkeypatch.setattr(sample_check, "generate_greedy",
                        lambda m, t, x, k, batch_size=4, window=None: seen.update(window=window, prompts=x) or ["ok"] * len(x))
    rows = [{"prompt": "x" * 10}] * 9 + [{"prompt": "y" * 30}] * 9  # one token per character; room is 20
    config = SimpleNamespace(train=SimpleNamespace(sample_check={"enabled": True}, seed=1),
                             logging=SimpleNamespace(output_dir=str(tmp_path)))
    trainer = UnslothTrainer(config=config, trainer=None, model=model, eval_dataset=rows, train_dataset=None,
                             tokenizer=lambda text: {"input_ids": list(text)})
    assert sample_check.check_after_training(trainer)["samples"] == 9
    assert seen["window"] == 40 and set(seen["prompts"]) == {"x" * 10}
