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
    monkeypatch.setattr(f, "dory_checkpoint_type", lambda *a, **k: None)
    model = SimpleNamespace(name_or_path="org/model", model_init_kwargs={"revision": "b" * 40, "token": "hf_x", "dtype": "bf16"})
    config = SimpleNamespace(model=model, train=SimpleNamespace())
    reason = f._unsloth_incompatibility(f.TrainingType.RL, config, "org/model", False)
    assert reason and "gradient checkpointing" in reason
    assert config_calls == [("org/model", {"trust_remote_code": False, "revision": "b" * 40, "token": "hf_x"})]


@pytest.fixture
def tokenizer_precheck(monkeypatch, tmp_path):
    """Make `_unsloth_refuses_tokenizer` reach its tokenizer load: a stand-in unsloth_zoo, and a recording AutoTokenizer."""
    import importlib.util

    pytest.importorskip("trl")
    from aligntune.core import backend_factory as f

    (tmp_path / "pad_token.py").write_text('def fix_pad_token(tokenizer, allow_add):\n    return {"reason": "no pad", "changed": False}\n')
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: SimpleNamespace(submodule_search_locations=[str(tmp_path)]) if name == "unsloth_zoo" else real_find_spec(name, *a),
    )
    monkeypatch.setattr(f, "_unsloth_could_run", lambda: True)
    calls = []
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda path, **kw: calls.append((path, kw)) or object())
    return f, calls


def test_tokenizer_precheck_forwards_revision_and_auth_to_the_tokenizer_read(tokenizer_precheck):
    f, calls = tokenizer_precheck
    assert f._unsloth_refuses_tokenizer("org/model", True, revision="a" * 40, token="hf_x")
    assert calls == [("org/model", {"trust_remote_code": True, "revision": "a" * 40, "token": "hf_x"})]


def _incompatibility(f, monkeypatch, model_name, tokenizer_name, trust_remote_code):
    monkeypatch.setattr(f, "dory_checkpoint_type", lambda *a, **k: None)
    monkeypatch.setattr(f, "_cannot_checkpoint", lambda *a, **k: False)
    model = SimpleNamespace(name_or_path=model_name, model_init_kwargs={"revision": "b" * 40, "token": "hf_x"})
    config = SimpleNamespace(model=model, train=SimpleNamespace())
    return f._unsloth_incompatibility(f.TrainingType.RL, config, tokenizer_name, trust_remote_code)


def test_tokenizer_of_the_model_repository_is_read_at_the_models_revision(tokenizer_precheck, monkeypatch):
    f, calls = tokenizer_precheck
    assert _incompatibility(f, monkeypatch, "org/model", "org/model", True)
    assert calls == [("org/model", {"trust_remote_code": True, "revision": "b" * 40, "token": "hf_x"})]


def test_separate_tokenizer_repository_gets_neither_the_models_revision_nor_repository_code(tokenizer_precheck, monkeypatch):
    f, calls = tokenizer_precheck
    assert _incompatibility(f, monkeypatch, "org/model", "org/tokenizer", True)
    assert calls == [("org/tokenizer", {"trust_remote_code": False})]


def test_separate_tokenizer_repository_that_needs_repository_code_is_cannot_tell(tokenizer_precheck, monkeypatch):
    f, calls = tokenizer_precheck

    def needs_repository_code(path, **kw):
        if not kw["trust_remote_code"]:
            raise ValueError("needs trust_remote_code")
        return object()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", needs_repository_code)
    assert _incompatibility(f, monkeypatch, "org/model", "org/tokenizer", True) is None
