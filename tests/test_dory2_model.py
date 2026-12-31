"""CPU test: the vendored Dory2 model (tiny random weights, the PyTorch GDP kernel, no downloads).

Covers the loop depth dial, the per-loop cache, left-padded batches, gradient checkpointing, the GDP kernel choice and
that the parameter names and shapes of a model built from the released config equal the checkpoint's safetensors headers.
"""
import json
import logging
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from dory2_tiny import tiny_dory2, tiny_dory2_config

from aligntune.third_party.dory2 import Dory2Cache, Dory2Config, Dory2ForCausalLM, gdp

FIXTURE = Path(__file__).parent / "fixtures" / "dory2_4b_tensor_shapes.json"


def _ids(rows=2, length=7, seed=1):
    torch.manual_seed(seed)
    return torch.randint(3, 64, (rows, length))


def test_forward_runs_at_every_depth_and_depth_changes_the_output():
    model = tiny_dory2()
    ids = _ids()
    logits = {}
    with torch.no_grad():
        for depth in (1, 2, 3, 4):
            out = model(ids, num_loops=depth)
            assert out.logits.shape == (2, 7, 64)
            logits[depth] = out.logits
    for deeper in (2, 3, 4):
        assert not torch.allclose(logits[1], logits[deeper], atol=1e-4), deeper


def test_num_loops_none_reads_the_config_at_every_forward():
    model = tiny_dory2()
    ids = _ids()
    with torch.no_grad():
        reference = {d: model(ids, num_loops=d).logits for d in (1, 3)}
        for depth in (1, 3):
            model.config.n_recurrent_loops = depth
            assert torch.allclose(model(ids).logits, reference[depth])


def test_num_loops_below_one_is_refused():
    with pytest.raises(ValueError, match="num_loops must be >= 1"):
        tiny_dory2()(_ids(), num_loops=0)


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_cached_generation_equals_uncached_generation_at_each_depth(depth):
    """The per-loop cache (attention keys, conv and recurrent states of every loop) reproduces the full forward."""
    model = tiny_dory2()
    model.config.n_recurrent_loops = depth
    ids = _ids(rows=3)
    mask = torch.ones_like(ids)
    cached = model.generate(ids, attention_mask=mask, max_new_tokens=6, do_sample=False, use_cache=True)
    uncached = model.generate(ids, attention_mask=mask, max_new_tokens=6, do_sample=False, use_cache=False)
    assert torch.equal(cached, uncached)


def test_cache_keeps_one_slot_per_loop():
    model = tiny_dory2()
    cache = Dory2Cache()
    mask = torch.ones(2, 5, dtype=torch.long)
    model(_ids(length=5), num_loops=3, use_cache=True, cache=cache, attention_mask=mask)
    layers = model.config.num_hidden_layers
    # Layer 0 (GDP) is in the input block: one slot. Layer 1 (GDP) and layer 2 (attention) are recurrent: one slot per
    # loop, at layer_idx + loop * num_hidden_layers.
    assert set(cache.recurrent_states) == {0, 1, 1 + layers, 1 + 2 * layers}
    assert set(cache.conv_states) == set(cache.recurrent_states)
    attention_slots = {2, 2 + layers, 2 + 2 * layers}
    assert {i for i, layer in enumerate(cache.layers) if layer.get_seq_length() > 0} == attention_slots
    assert cache.get_seq_length() == 5


def test_left_padded_batch_matches_the_unpadded_row():
    model = tiny_dory2()
    model.config.n_recurrent_loops = 2
    ids = _ids(rows=2)
    padded, mask = ids.clone(), torch.ones_like(ids)
    padded[0, :3], mask[0, :3] = 0, 0
    batch = model.generate(padded, attention_mask=mask, max_new_tokens=4, do_sample=False)
    single = model.generate(ids[:1, 3:], attention_mask=torch.ones_like(ids[:1, 3:]), max_new_tokens=4, do_sample=False)
    assert torch.equal(batch[0, 7:], single[0, 4:])


def test_right_padded_training_batch_ignores_the_padding():
    model = tiny_dory2()
    ids = _ids(rows=1, length=6)
    with torch.no_grad():
        alone = model(ids, num_loops=2).logits
        padded = torch.cat([ids, torch.zeros(1, 3, dtype=torch.long)], dim=1)
        mask = torch.cat([torch.ones(1, 6, dtype=torch.long), torch.zeros(1, 3, dtype=torch.long)], dim=1)
        with_padding = model(padded, attention_mask=mask, num_loops=2).logits[:, :6]
    assert torch.allclose(alone, with_padding, atol=1e-6)


def test_gradient_checkpointing_gives_the_same_loss_and_gradients():
    model = tiny_dory2().train()
    ids = _ids()

    def run():
        model.zero_grad()
        out = model(ids, labels=ids, attention_mask=torch.ones_like(ids), num_loops=3)
        out.loss.backward()
        return out.loss.item(), {n: p.grad.clone() for n, p in model.named_parameters()}

    plain_loss, plain_grads = run()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    checkpointed_loss, checkpointed_grads = run()
    assert plain_loss == pytest.approx(checkpointed_loss, rel=1e-6)
    for name, grad in plain_grads.items():
        assert torch.allclose(grad, checkpointed_grads[name], atol=1e-6), name


def test_every_loop_module_gets_a_gradient_at_one_loop():
    """num_loops=1 never runs the loop seam; the model still hands it a (zero) gradient so no parameter is unused."""
    model = tiny_dory2().train()
    ids = _ids()
    model(ids, labels=ids, num_loops=1).loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_backbone_has_the_hugging_face_calling_convention():
    """trl's fused LM head calls ``model.base_model(**inputs).last_hidden_state`` and projects it itself."""
    model = tiny_dory2()
    ids = _ids()
    mask = torch.ones_like(ids)
    assert model.base_model is model.model
    with torch.no_grad():
        hidden = model.base_model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        assert hidden.shape == (2, 7, model.config.hidden_size)
        assert torch.allclose(model.lm_head(hidden), model(ids, attention_mask=mask).logits, atol=1e-6)
        again = model.base_model(inputs_embeds=model.get_input_embeddings()(ids), num_loops=2).last_hidden_state
        assert torch.allclose(again, model.base_model(input_ids=ids, num_loops=2).last_hidden_state, atol=1e-6)


def test_labels_with_logits_to_keep_are_refused():
    with pytest.raises(ValueError, match="logits_to_keep=0"):
        tiny_dory2()(_ids(), labels=_ids(), logits_to_keep=2)


def test_last_loop_is_not_a_valid_cache_mode_of_the_model_config():
    config = tiny_dory2_config()
    assert config.recurrent_kv_cache_mode == "per_loop"
    with pytest.raises(Exception):
        config.recurrent_kv_cache_mode = "last_loop"


# --- GDP kernel choice -----------------------------------------------------------------------------------------


def test_auto_kernel_is_torch_off_cuda():
    assert gdp.resolve_kernel("auto", torch.device("cpu")) == "torch"
    assert gdp.resolve_kernel("torch", torch.device("cuda")) == "torch"
    assert gdp.resolve_kernel("fla", torch.device("cpu")) == "fla"
    with pytest.raises(ValueError, match="gdp_kernel"):
        gdp.resolve_kernel("triton", torch.device("cpu"))


def test_auto_kernel_picks_fla_on_cuda_when_installed(monkeypatch):
    monkeypatch.setattr(gdp, "fla_available", lambda: True)
    assert gdp.resolve_kernel("auto", torch.device("cuda")) == "fla"


def test_auto_kernel_warns_once_on_cuda_without_fla(monkeypatch, caplog):
    monkeypatch.setattr(gdp, "fla_available", lambda: False)
    gdp._warn_no_fla.cache_clear()
    with caplog.at_level(logging.WARNING, logger=gdp.logger.name):
        assert gdp.resolve_kernel("auto", torch.device("cuda")) == "torch"
        assert gdp.resolve_kernel("auto", torch.device("cuda")) == "torch"
    messages = [r.getMessage() for r in caplog.records if "flash-linear-attention" in r.getMessage()]
    assert len(messages) == 1 and "aligntune[dory2]" in messages[0]


def test_config_gdp_kernel_is_read_at_every_forward(monkeypatch):
    """Changing config.gdp_kernel after the model is built changes the kernel the GDP layers ask for."""
    asked = []
    real = gdp.resolve_kernel
    monkeypatch.setattr(gdp, "resolve_kernel", lambda setting, device: asked.append(setting) or real("torch", device))
    model = tiny_dory2(gdp_kernel="torch")
    ids = _ids()
    with torch.no_grad():
        model(ids, num_loops=1)
        model.config.gdp_kernel = "auto"
        model(ids, num_loops=1)
    assert set(asked) == {"torch", "auto"}


def test_fla_kernel_without_fla_names_the_extra(monkeypatch):
    monkeypatch.setattr(gdp, "_fla_version", lambda: None)
    with pytest.raises(ImportError, match=r"aligntune\[dory2\]"):
        gdp._fla_gated_delta_rule.__wrapped__()


# --- the real checkpoint's tensors -------------------------------------------------------------------------------


def test_released_config_builds_the_checkpoints_tensor_names_and_shapes():
    """774 tensors: names and shapes of a model built from the released config equal the safetensors headers."""
    fixture = json.loads(FIXTURE.read_text())
    config = Dory2Config(**{k: v for k, v in fixture["config"].items() if k not in ("architectures", "model_type", "dtype")})
    with torch.device("meta"):
        model = Dory2ForCausalLM(config)
    built = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    expected = {name: shape for name, (_, shape) in fixture["tensors"].items()}
    assert {name: list(t.shape) for name, t in built.items()} == expected
    assert sum(t.numel() for t in model.parameters()) == 4_116_202_816


def test_released_layer_pattern_has_23_gdp_6_attention_and_23_mlp_layers():
    config = Dory2Config()
    kinds = config.layer_types
    assert (kinds.count("linear_attention"), kinds.count("full_attention"), kinds.count("mlp")) == (23, 6, 23)
    assert (config.n_input_layers, config.n_recurrent_layers, config.n_output_layers) == (14, 24, 14)


def test_scaled_down_model_has_the_same_name_families_as_the_checkpoint():
    """The tiny test model is a faithful stand-in: every checkpoint tensor name pattern exists in it."""
    import re

    fixture = json.loads(FIXTURE.read_text())
    pattern = lambda name: re.sub(r"\.\d+\.", ".N.", name)  # noqa: E731
    checkpoint = {pattern(n) for n in fixture["tensors"]}
    tiny = {pattern(n) for n in tiny_dory2().state_dict()}
    assert tiny <= checkpoint
    # layers of the input block carry no loop conditioning, in the checkpoint and here
    assert not any("layers.0.loop_conditioning" in n for n in tiny_dory2().state_dict())


def _packed_pair():
    """Two documents joined in one row, with positions that restart at 0 (what TRL packing produces)."""
    doc_a, doc_b = _ids(1, 5, seed=3), _ids(1, 4, seed=4)
    ids = torch.cat([doc_a, doc_b], dim=1)
    positions = torch.cat([torch.arange(5), torch.arange(4)]).unsqueeze(0)
    return doc_a, doc_b, ids, positions


def test_packed_row_with_restarting_positions_keeps_documents_apart():
    model = tiny_dory2().eval()
    _, doc_b, ids, positions = _packed_pair()
    with torch.no_grad():
        packed = model(input_ids=ids, position_ids=positions, use_cache=False).logits
        alone = model(input_ids=doc_b, use_cache=False).logits
        merged = model(input_ids=ids, use_cache=False).logits
    assert torch.allclose(packed[:, 5:], alone, atol=1e-5)
    assert not torch.allclose(merged[:, 5:], alone, atol=1e-5)  # without the positions the documents leak


def test_packed_positions_equal_explicit_document_ids_in_the_backbone():
    model = tiny_dory2().eval()
    _, _, ids, positions = _packed_pair()
    doc_ids = torch.tensor([[1] * 5 + [2] * 4])
    with torch.no_grad():
        by_positions = model.model(input_ids=ids, position_ids=positions).last_hidden_state
        by_ids = model.model(input_ids=ids, _packed_seq_ids=doc_ids).last_hidden_state
    assert torch.allclose(by_positions, by_ids, atol=1e-6)


def test_left_padded_positions_are_not_read_as_packing():
    model = tiny_dory2().eval()
    ids = _ids(1, 6)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1]])
    positions = (mask.cumsum(-1) - 1).clamp(min=0).masked_fill(mask == 0, 1)
    with torch.no_grad():
        with_positions = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
        without = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    assert torch.allclose(with_positions, without, atol=1e-6)


def test_trainer_is_told_the_loss_is_not_scaled_and_assisted_generation_is_refused():
    model = tiny_dory2()
    assert model.accepts_loss_kwargs is False
    assert model._is_stateful is True
    with pytest.raises(ValueError, match="stateful"):
        model.generate(_ids(1, 4), assistant_model=tiny_dory2(), max_new_tokens=3)


def test_packed_loss_equals_the_loss_of_the_documents_scored_separately():
    model = tiny_dory2().eval()
    doc_a, doc_b, ids, positions = _packed_pair()
    with torch.no_grad():
        packed = model(input_ids=ids, labels=ids, position_ids=positions, use_cache=False).loss
        loss_a = model(input_ids=doc_a, labels=doc_a, use_cache=False).loss
        loss_b = model(input_ids=doc_b, labels=doc_b, use_cache=False).loss
    separate = (4 * loss_a + 3 * loss_b) / 7  # 4 and 3 targets
    assert torch.allclose(packed, separate, atol=1e-5)


def test_a_cache_passed_in_is_used_when_use_cache_is_not_given():
    model = tiny_dory2().eval()
    ids = _ids(1, 6)
    with torch.no_grad():
        full = model(input_ids=ids, use_cache=False).logits[:, -1]
        prefix = model(input_ids=ids[:, :-1], use_cache=True)
        step = model(input_ids=ids[:, -1:], cache=prefix.cache).logits[:, -1]
        alias = model(input_ids=ids[:, -1:], past_key_values=model(input_ids=ids[:, :-1], use_cache=True).cache).logits[:, -1]
    assert torch.allclose(step, full, atol=1e-4)
    assert torch.allclose(alias, full, atol=1e-4)


def test_per_document_attention_matches_a_loop_over_documents_and_keeps_the_input_shape():
    from aligntune.third_party.dory2 import layers

    torch.manual_seed(0)
    q = torch.randn(9, 4, 8)
    k, v = torch.randn(9, 2, 8), torch.randn(9, 2, 8)
    out = layers._varlen_sdpa(q, k, v, [0, 5, 9], 8 ** -0.5)
    assert out.shape == q.shape
    for start, end in ((0, 5), (5, 9)):
        ref = torch.nn.functional.scaled_dot_product_attention(
            q[start:end].transpose(0, 1)[None], k[start:end].transpose(0, 1)[None], v[start:end].transpose(0, 1)[None],
            is_causal=True, scale=8 ** -0.5, enable_gqa=True,
        )[0].transpose(0, 1)
        assert torch.allclose(out[start:end], ref, atol=1e-6)


def test_packed_loss_reads_document_ids_given_in_the_attention_mask():
    model = tiny_dory2().eval()
    doc_a, doc_b, ids, _ = _packed_pair()
    mask = torch.tensor([[1] * 5 + [2] * 4])
    with torch.no_grad():
        packed = model(input_ids=ids, labels=ids, attention_mask=mask, use_cache=False).loss
        loss_a = model(input_ids=doc_a, labels=doc_a, use_cache=False).loss
        loss_b = model(input_ids=doc_b, labels=doc_b, use_cache=False).loss
    assert torch.allclose(packed, (4 * loss_a + 3 * loss_b) / 7, atol=1e-5)


def test_a_model_split_over_several_devices_is_refused(monkeypatch):
    model = tiny_dory2().eval()
    real = list(model.model.parameters())
    fake_devices = [torch.device("cpu"), torch.device("cuda", 0)]

    class _P:
        def __init__(self, device):
            self.device = device

    monkeypatch.setattr(type(model.model), "parameters", lambda self, *a, **k: iter([_P(d) for d in fake_devices]))
    with pytest.raises(ValueError, match="one device"):
        model(input_ids=_ids(1, 4), use_cache=False)
    assert real  # the real parameters were untouched


def test_a_cache_cannot_be_continued_with_another_loop_count():
    model = tiny_dory2().eval()
    ids = _ids(1, 6)
    with torch.no_grad():
        prefix = model(input_ids=ids[:, :-1], use_cache=True, num_loops=2)
        with pytest.raises(ValueError, match="num_loops"):
            model(input_ids=ids[:, -1:], cache=prefix.cache, num_loops=4)
        same = model(input_ids=ids[:, -1:], cache=prefix.cache, num_loops=2).logits[:, -1]
        full = model(input_ids=ids, use_cache=False, num_loops=2).logits[:, -1]
    assert torch.allclose(same, full, atol=1e-4)


def test_document_ids_in_a_left_padded_mask_are_not_overridden_by_positions():
    from aligntune.third_party.dory2.streams import _packed_ids_from_positions

    mask = torch.tensor([[0, 1, 1, 2, 2]])
    positions = torch.tensor([[1, 0, 1, 2, 3]])
    assert _packed_ids_from_positions(positions, mask, 5) is None
    plain = torch.tensor([[0, 1, 1, 1, 1]])  # left padding with ordinary positions is not packing either
    assert _packed_ids_from_positions(positions, plain, 5) is None


def test_gradient_checkpointing_training_does_not_keep_a_cache(caplog):
    model = tiny_dory2()
    model.gradient_checkpointing_enable()
    model.train()
    with caplog.at_level("WARNING"):
        out = model(input_ids=_ids(1, 5), labels=_ids(1, 5), use_cache=True)
    assert out.cache is None and out.loss is not None
    assert "gradient checkpointing" in caplog.text
