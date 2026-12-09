"""SFTConfigLoader loads a YAML file with LoRA settings."""

from aligntune.core.sft.config_loader import SFTConfigLoader

YAML = """\
model:
  name_or_path: m
  precision: bf16
  peft_enabled: true
  lora_rank: 8
  lora_alpha: 16
  lora_dropout: 0.05
  target_modules: [q_proj, v_proj]
dataset:
  name: d
train:
  learning_rate: 2e-4
  epochs: 1
"""


def test_lora_settings_load_into_the_peft_section(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(YAML)
    config = SFTConfigLoader.load_from_yaml(path)
    peft = config.model.peft
    assert (peft.enabled, peft.rank, peft.alpha, peft.dropout, peft.target_modules) == (True, 8, 16, 0.05, ["q_proj", "v_proj"])
    assert config.model.peft_enabled is True and config.model.lora_rank == 8
    assert config.train.learning_rate == 2e-4  # "2e-4" in YAML is a string


def test_lora_off_by_default_and_the_other_spellings(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("model:\n  name_or_path: m\n  use_peft: true\n  lora_r: 4\n  lora_target_modules: [o_proj]\ndataset:\n  name: d\ntrain:\n  epochs: 1\n")
    peft = SFTConfigLoader.load_from_yaml(path).model.peft
    assert (peft.enabled, peft.rank, peft.target_modules) == (True, 4, ["o_proj"])
    path.write_text("model:\n  name_or_path: m\ndataset:\n  name: d\ntrain:\n  epochs: 1\n")
    assert SFTConfigLoader.load_from_yaml(path).model.peft.enabled is False
