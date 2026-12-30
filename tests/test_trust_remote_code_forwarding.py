"""Repository-code and pinned-revision settings reach the Hub calls that read a model's files.

Everything is mocked: no model is downloaded and no repository code runs.
"""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _build(tokensurgeon, **extra):
    """Run build_embedding_matrix on a vocabulary where every donor token matches, so only the tokenizer loads matter."""
    from mergekit.architecture import WeightInfo
    from mergekit.common import ModelReference

    options = tokensurgeon.TokenSurgeonOptions(
        model=ModelReference.model_validate("org/model"),
        donor=ModelReference.model_validate("org/donor"),
        out_path="unused",
    )
    vocab = {"a": 0, "b": 1}
    embed = torch.zeros(2, 4)
    return tokensurgeon.build_embedding_matrix(
        WeightInfo(name="embed"), embed, embed, vocab, vocab, [], False, False, False, options, **extra
    )


@pytest.fixture
def tokenizer_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda path, **kw: calls.append((path, kw)) or object()
    )
    return calls


@pytest.mark.parametrize("extra, expected", [({}, False), ({"trust_remote_code": False}, False), ({"trust_remote_code": True}, True)])
def test_tokensurgeon_tokenizers_follow_the_callers_trust_remote_code(tokenizer_calls, extra, expected):
    tokensurgeon = pytest.importorskip("mergekit.scripts.tokensurgeon")
    _build(tokensurgeon, **extra)
    assert [path for path, _ in tokenizer_calls] == ["org/donor", "org/model"]
    assert [kw["trust_remote_code"] for _, kw in tokenizer_calls] == [expected, expected]


@pytest.fixture
def config_calls(monkeypatch):
    """AutoConfig.from_pretrained records its keywords; the config is one transformers supports without checkpointing."""
    calls = []

    def fake(path, **kw):
        calls.append((path, kw))
        return transformers.OpenAIGPTConfig(n_layer=1, n_head=1, n_embd=8)

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", fake)
    return calls


def test_checkpoint_precheck_forwards_revision_and_auth_to_the_config_read(config_calls):
    pytest.importorskip("trl")
    from aligntune.core import backend_factory as f

    assert f._cannot_checkpoint("org/model", True, revision="a" * 40, token="hf_x")
    assert config_calls == [("org/model", {"trust_remote_code": True, "revision": "a" * 40, "token": "hf_x"})]


def test_checkpoint_precheck_runs_no_repository_code_unless_asked(config_calls):
    pytest.importorskip("trl")
    from aligntune.core import backend_factory as f

    f._cannot_checkpoint("org/model")
    assert config_calls == [("org/model", {"trust_remote_code": False})]


def test_checkpoint_precheck_still_cannot_tell_when_the_read_fails(monkeypatch):
    pytest.importorskip("trl")
    from aligntune.core import backend_factory as f

    def refuse(path, **kw):
        raise OSError("gated")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", refuse)
    assert not f._cannot_checkpoint("org/model", revision="main", token="hf_x")


def test_incompatibility_check_passes_the_models_revision_and_auth_on(config_calls, monkeypatch):
    pytest.importorskip("trl")
    from aligntune.core import backend_factory as f

    monkeypatch.setattr(f, "_unsloth_could_run", lambda: True)
    monkeypatch.setattr(f, "_unsloth_refuses_tokenizer", lambda *a, **k: False)
    monkeypatch.setattr(f, "is_dory_checkpoint", lambda *a, **k: False)
    model = SimpleNamespace(name_or_path="org/model", model_init_kwargs={"revision": "b" * 40, "token": "hf_x", "dtype": "bf16"})
    config = SimpleNamespace(model=model, train=SimpleNamespace())
    reason = f._unsloth_incompatibility(f.TrainingType.RL, config, "org/model", False)
    assert reason and "gradient checkpointing" in reason
    assert config_calls == [("org/model", {"trust_remote_code": False, "revision": "b" * 40, "token": "hf_x"})]
