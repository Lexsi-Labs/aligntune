"""RL TrainingConfig.use_cache must default to bool False, not the 1-tuple (False,).

A trailing comma on `TrainingConfig.use_cache` turned its default into `(False,)`,
which `extract_extra_and_missing_params` wrote onto TRL configs so `Trainer.__init__`
failed with `StrictDataclassFieldValidationError` when setting `model.config.use_cache`.
"""

import pytest

transformers = pytest.importorskip("transformers")
trl = pytest.importorskip("trl")
datasets = pytest.importorskip("datasets")

from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402

from aligntune.backends.trl.rl.dpo.dpo import TRLDPOTrainer  # noqa: E402
from aligntune.backends.trl.rl.grpo.grpo import TRLGRPOTrainer  # noqa: E402
from aligntune.backends.trl.rl.orpo.orpo import TRLORPOTrainer  # noqa: E402
from aligntune.backends.trl.rl.pace.pace import TRLPaceTrainer  # noqa: E402
from aligntune.core.rl.config import (  # noqa: E402
    AlgorithmType,
    DatasetConfig,
    LoggingConfig,
    ModelConfig,
    RewardConfig,
    TrainingConfig,
    UnifiedConfig,
)
from aligntune.core.rl.config_loader import ConfigLoader  # noqa: E402

TINY = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=64,
)


def _tiny_llama():
    return transformers.LlamaForCausalLM(transformers.LlamaConfig(**TINY))


def _tiny_tokenizer():
    vocab = {f"t{i}": i for i in range(62)} | {"[PAD]": 62, "[UNK]": 63}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[PAD]",
    )


def test_rl_training_config_use_cache_defaults_to_bool():
    cfg = TrainingConfig(max_steps=1)
    assert type(cfg.use_cache) is bool
    assert cfg.use_cache is False

    loaded = ConfigLoader.load_from_dict(
        {
            "algo": "grpo",
            "model": {"name_or_path": "dummy", "precision": "fp32"},
            "datasets": [{"name": "dummy", "split": "train"}],
            "train": {"max_steps": 1, "per_device_batch_size": 2},
        }
    )
    assert type(loaded.train.use_cache) is bool
    assert loaded.train.use_cache is False

    cli_cfg = ConfigLoader.create_config_from_cli_args(
        algo="grpo",
        model="dummy",
        dataset=["dummy:train"],
        max_steps=1,
    )
    assert type(cli_cfg.train.use_cache) is bool
    assert cli_cfg.train.use_cache is False


@pytest.mark.parametrize(
    "algo,trainer_cls,rows",
    [
        (AlgorithmType.GRPO, TRLGRPOTrainer, {"prompt": ["t1"] * 4}),
        (AlgorithmType.PACE, TRLPaceTrainer, {"prompt": ["t1"] * 4}),
        (AlgorithmType.DPO, TRLDPOTrainer, {"prompt": ["t1"] * 4, "chosen": ["t2"] * 4, "rejected": ["t3"] * 4}),
        (AlgorithmType.ORPO, TRLORPOTrainer, {"prompt": ["t1"] * 4, "chosen": ["t2"] * 4, "rejected": ["t3"] * 4}),
    ],
)
def test_trl_rl_trainers_setup_without_use_cache_validation_error(algo, trainer_cls, rows, tmp_path):
    cfg = UnifiedConfig(
        algo=algo,
        model=ModelConfig(name_or_path=str(tmp_path), precision="fp32"),
        datasets=[DatasetConfig(name=str(tmp_path), split="train")],
        rewards=[RewardConfig(type="length", weight=1.0)] if algo in (AlgorithmType.GRPO, AlgorithmType.PACE) else [],
        train=TrainingConfig(
            max_steps=1,
            per_device_batch_size=2,
            num_generations=2,
            beta=0.0 if algo in (AlgorithmType.GRPO, AlgorithmType.PACE) else 0.1,
        ),
        logging=LoggingConfig(output_dir=str(tmp_path), loggers=[]),
    )
    trainer = trainer_cls(cfg)
    trainer.model = _tiny_llama()
    trainer.ref_model = _tiny_llama()
    trainer.reference_model = trainer.ref_model
    trainer.tokenizer = _tiny_tokenizer()
    trainer.train_dataset = datasets.Dataset.from_dict(rows)
    trainer.eval_dataset = None

    trainer.setup_trainer()

    assert type(trainer.trainer.args.use_cache) is bool
    assert trainer.trainer.args.use_cache is False
    assert type(trainer.trainer.model.config.use_cache) is bool
    assert trainer.trainer.model.config.use_cache is False
