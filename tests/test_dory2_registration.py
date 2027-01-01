"""CPU test: ``model_type: dory2`` loads through the Auto classes once aligntune is imported.

transformers (up to 5.27.1) has no ``dory2`` class and the checkpoint ships no modelling file, so without the
registration in ``aligntune.core.hf_compat`` both ``AutoConfig`` and ``AutoModelForCausalLM`` fail. Tiny random weights.
"""
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from dory2_tiny import tiny_dory2
from transformers import AutoConfig, AutoModelForCausalLM

from aligntune.core import hf_compat
from aligntune.third_party.dory2 import Dory2Config, Dory2ForCausalLM


def test_register_dory2_is_idempotent_and_returns_true():
    assert hf_compat.register_dory2() is True
    assert hf_compat.register_dory2() is True


def test_auto_classes_round_trip_a_saved_model(tmp_path):
    model = tiny_dory2()
    model.save_pretrained(tmp_path)
    config = AutoConfig.from_pretrained(tmp_path)
    assert isinstance(config, Dory2Config) and config.model_type == "dory2"
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32).eval()
    assert isinstance(reloaded, Dory2ForCausalLM)
    ids = torch.randint(3, 64, (2, 6))
    with torch.no_grad():
        assert torch.allclose(model(ids).logits, reloaded(ids).logits, atol=1e-6)


def test_saved_config_is_the_released_layout(tmp_path):
    """gdp_kernel stays out of config.json while it is 'auto' (the released checkpoint has no such key)."""
    from dory2_tiny import tiny_dory2_config

    tiny_dory2_config(gdp_kernel="auto").save_pretrained(tmp_path)
    assert "gdp_kernel" not in (tmp_path / "config.json").read_text()
    tiny_dory2_config(gdp_kernel="torch").save_pretrained(tmp_path)
    assert '"gdp_kernel": "torch"' in (tmp_path / "config.json").read_text()


def test_register_dory2_defers_to_a_transformers_that_knows_dory2(monkeypatch):
    """A transformers with its own dory2 wins: nothing is registered over it."""
    from transformers.models.auto import configuration_auto

    class _Upstream(dict):
        pass

    fake = _Upstream({"dory2": object()})
    monkeypatch.setattr(configuration_auto, "CONFIG_MAPPING", fake)

    def _refuse(*args, **kwargs):
        raise AssertionError("register must not run when transformers has dory2")

    monkeypatch.setattr(AutoConfig, "register", _refuse)
    monkeypatch.setattr(AutoModelForCausalLM, "register", _refuse)
    assert hf_compat.register_dory2() is False


def test_import_aligntune_alone_registers_dory2(tmp_path):
    """A fresh interpreter that only imports aligntune resolves the dory2 config of a saved folder."""
    tiny_dory2().save_pretrained(tmp_path)
    code = (
        "import aligntune\n"
        "from transformers import AutoConfig, AutoModelForCausalLM\n"
        f"c = AutoConfig.from_pretrained({str(tmp_path)!r})\n"
        "m = AutoModelForCausalLM.from_pretrained(" + repr(str(tmp_path)) + ")\n"
        "print('OK', type(c).__name__, type(m).__name__)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=240)
    assert "OK Dory2Config Dory2ForCausalLM" in out.stdout, out.stderr[-1500:]
