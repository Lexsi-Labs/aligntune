"""GRPO rewards: one batched call per batch for classifier rewards; reward errors fail the step.

No model is downloaded: the classifier pipeline is a fake that records its calls.
"""

import pytest

from aligntune.core.rl.reward_handler import RewardBridge
from aligntune.rewards.core import RewardConfig, RewardFunction, RewardType, SentimentReward


class FakePipeline:
    """Stands in for a transformers text-classification pipeline."""

    tokenizer = None

    def __init__(self):
        self.calls = []

    def __call__(self, inputs, batch_size=None):
        self.calls.append((inputs, batch_size))
        texts = inputs if isinstance(inputs, list) else [inputs]
        return [{"label": "positive" if "good" in t else "negative", "score": 0.9} for t in texts]


def sentiment(params=None):
    reward = SentimentReward(RewardConfig(reward_type=RewardType.SENTIMENT, params=params or {}, device="cpu"))
    reward._sentiment_pipeline = FakePipeline()
    return reward


def wrap(reward, name):
    return RewardBridge.wrap_registry_reward(reward, name)


COMPLETIONS = ["good day", "bad day", "good food", "rain"]


def test_classifier_reward_runs_one_pipeline_call_per_batch():
    reward = sentiment()
    scores = wrap(reward, "sentiment")(prompts=["p"] * 4, completions=COMPLETIONS)

    assert len(reward._sentiment_pipeline.calls) == 1
    inputs, batch_size = reward._sentiment_pipeline.calls[0]
    assert inputs == COMPLETIONS and batch_size == 4
    assert scores == pytest.approx([0.9, 0.1, 0.9, 0.1])


def test_batched_scores_match_one_at_a_time_scores():
    batched = wrap(sentiment(), "sentiment")(completions=COMPLETIONS)
    single = sentiment()
    single.batch_scoring = False
    one_by_one = wrap(single, "sentiment")(completions=COMPLETIONS)

    assert len(single._sentiment_pipeline.calls) == len(COMPLETIONS)
    assert batched == pytest.approx(one_by_one)


def test_pipeline_batch_size_is_overridable():
    reward = sentiment({"batch_size": 2})
    wrap(reward, "sentiment")(completions=COMPLETIONS)
    assert reward._sentiment_pipeline.calls[0][1] == 2


def test_conversational_completions_and_reference_aliases_reach_the_batch():
    seen = {}

    class Recorder(RewardFunction):
        def compute(self, text, reference=None, **kwargs):
            raise AssertionError("the batch path must be used")

        def _batch_compute_pipeline(self, texts, references, **kwargs):
            seen.update(texts=texts, references=references)
            return [1.0] * len(texts)

    reward = Recorder(RewardConfig(reward_type=RewardType.LENGTH, device="cpu"))
    completions = [[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "b"}]]
    wrap(reward, "recorder")(completions=completions, answer=["x", "y"])

    assert seen == {"texts": ["a", "b"], "references": ["x", "y"]}


def test_error_inside_a_batched_reward_fails_the_step():
    class Broken(RewardFunction):
        def compute(self, text, reference=None, **kwargs):
            return 0.0

        def _batch_compute_pipeline(self, texts, references, **kwargs):
            raise TypeError("bug inside the reward")

    fn = wrap(Broken(RewardConfig(reward_type=RewardType.LENGTH, device="cpu")), "broken")
    with pytest.raises(RuntimeError, match="broken") as info:
        fn(completions=["a", "b"])
    assert isinstance(info.value.__cause__, TypeError)


def test_wrong_number_of_batched_scores_fails_the_step():
    class Short(RewardFunction):
        def compute(self, text, reference=None, **kwargs):
            return 0.0

        def _batch_compute_pipeline(self, texts, references, **kwargs):
            return [1.0]

    fn = wrap(Short(RewardConfig(reward_type=RewardType.LENGTH, device="cpu")), "short")
    with pytest.raises(RuntimeError, match="1 scores for 2"):
        fn(completions=["a", "b"])


def test_type_error_raised_inside_a_custom_reward_is_not_retried():
    calls = []

    def reward(text, reference=None, **kwargs):
        calls.append(text)
        raise TypeError("bug inside the reward")

    prepared = RewardBridge([{"type": reward}]).build_trl_rewards()
    with pytest.raises(RuntimeError) as info:
        prepared.functions[0](prompts=["p"], completions=["a"])
    assert isinstance(info.value.__cause__, TypeError)
    assert calls == ["a"]  # called once, not again with another signature


def test_a_real_pipeline_runs_one_forward_pass_for_the_batch():
    """A tiny random classifier behind a real transformers pipeline, on the CPU."""
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {w: i for i, w in enumerate(["good", "bad", "day", "food", "rain", "[PAD]", "[UNK]"])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]", model_max_length=16)
    model = transformers.LlamaForSequenceClassification(transformers.LlamaConfig(
        vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=2, max_position_embeddings=32, num_labels=2, pad_token_id=vocab["[PAD]"],
        id2label={0: "positive", 1: "negative"}, label2id={"positive": 0, "negative": 1}))
    forwards = []
    model.register_forward_hook(lambda module, args, output: forwards.append(1))

    reward = sentiment()
    reward._sentiment_pipeline = transformers.pipeline(
        "text-classification", model=model, tokenizer=tokenizer, device="cpu")
    scores = wrap(reward, "sentiment")(completions=COMPLETIONS)

    assert len(forwards) == 1
    assert len(scores) == len(COMPLETIONS) and all(0.0 <= s <= 1.0 for s in scores)
