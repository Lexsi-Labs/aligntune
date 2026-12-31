# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified from NVIDIA-NeMo/Automodel (nemo_automodel/components/models/dory2/model.py); see PATCH_NOTES.md.

# Provenance: the forward follows the Dory2.0 model of vLLM (Apache License 2.0, Copyright contributors to the vLLM
# project and NVIDIA), vllm-project/vllm#69214 at shan18/vllm@46aa641c55ba7f2462039409f367bfa9d524805c,
# ``vllm/model_executor/models/dory2.py`` and ``vllm/model_executor/layers/mamba/gdn/gated_delta_product.py``.

"""Dory2.0: a looped hybrid of gated delta product (GDP), attention and MLP layers.

Dory2.0 (``nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16``) stacks one pre-norm residual sublayer per entry of
``config.layer_types``: a GDP mixer (``"linear_attention"``), grouped-query attention without positional embedding
(``"full_attention"``) or a squared-ReLU MLP (``"mlp"``). The layers form an input, a recurrent and an output block.
The recurrent block runs ``num_loops`` times on a latent state:

* the state starts as the input block's output ``h``; loop ``t`` runs the recurrent block on ``state + h``, from the
  second loop on through a loop-conditioned RMSNorm entry plus a conditioned mix of ``h``;
* the state then moves toward the block's output by ``sigmoid(W x + b) * softplus(base_alpha_raw)`` (``x`` is the
  loop input), followed by a conditioned exit gate (open on the first loop, closed at init on later loops);
* every recurrent- and output-block layer is conditioned (AdaLN scale and shift, a gated low-rank adapter and an
  output gate) on a vector of the loop's progress and the loop budget.

The loop count can change between forwards: ``forward(num_loops=...)``, or ``config.n_recurrent_loops`` when it is None.

All layers work on a flat token stream ``[tokens, hidden]`` with the sequence boundaries ``cu_seqlens``: padded batches
are flattened to their valid tokens and document-id batches are split at their document boundaries.

Parameter names match the Hugging Face checkpoint, so it loads without a state-dict adapter.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel

from .config import Dory2Config
from .layers import (
    Dory2DecoderLayer,
    Dory2GatedDeltaProduct,
    Dory2LoopConditioner,
    Dory2LoopSeam,
    Dory2RMSNorm,
    Dory2StateUpdate,
    ZeroInitLinear,
)
from .streams import (
    Dory2Cache,
    _document_ids,
    _Generation,
    _packed_ids_from_positions,
    _rows_stream,
    _scatter_rows,
    _Stream,
)

logger = logging.getLogger(__name__)

__all__ = ["Dory2Cache", "Dory2ForCausalLM", "Dory2Model", "Dory2PreTrainedModel"]


class Dory2Model(nn.Module):
    """Embedding, the input / recurrent / output blocks, the final norm and the loop modules."""

    def __init__(self, config: Dory2Config) -> None:
        """Create the modules.

        Args:
            config: Model configuration.
        """
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Dory2DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm_f = Dory2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.loop_conditioner = Dory2LoopConditioner(config.loop_conditioning_hidden_size)
        self.loop_seam = Dory2LoopSeam(config)
        self.state_update = Dory2StateUpdate(config)

    def loop_conditions(self, num_loops: int) -> torch.Tensor:
        """Conditioning vectors of a ``num_loops``-loop forward.

        Row ``t < num_loops`` conditions loop ``t`` (progress ``(t + 1) / num_loops``), row ``num_loops`` the output
        block (progress 1); the budget of every row is ``min(num_loops, max_loops) / max_loops``. Recomputed from the
        weights on every forward, so they are differentiable.

        Args:
            num_loops: Recurrent loops of the forward.

        Returns:
            Tensor of shape [num_loops + 1, cond_dim] in the parameter dtype.
        """
        max_loops = self.config.loop_conditioning_max_loops
        device = self.loop_conditioner.mlp[0].weight.device
        progress = torch.tensor(
            [(t + 1) / num_loops for t in range(num_loops)] + [1.0], device=device, dtype=torch.float32
        )
        budget = torch.full_like(progress, min(num_loops, max_loops) / max_loops)
        return self.loop_conditioner(progress, budget)

    def run(
        self,
        inputs_embeds: torch.Tensor,
        stream: _Stream,
        num_loops: int | None = None,
        output_hidden_states: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
        """Input block, ``num_loops`` recurrent loops, output block and final norm on a flat token stream.

        Args:
            inputs_embeds: Tensor of shape [tokens, hidden].
            stream: Layout of the token stream.
            num_loops: Recurrent loops; ``None`` uses ``config.n_recurrent_loops``.
            output_hidden_states: Whether to return layer outputs.

        Returns:
            The final hidden states of shape [tokens, hidden] and, if requested, the tuple of layer outputs, else
            None.

        Raises:
            ValueError: If ``num_loops < 1``.
        """
        c = self.config
        num_loops = c.n_recurrent_loops if num_loops is None else int(num_loops)
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        n_in, n_rec = c.n_input_layers, c.n_recurrent_layers
        all_hidden = [] if output_hidden_states else None
        layers = list(self.layers)
        input_h = self._run_segment(layers[:n_in], inputs_embeds, stream, None, 0, all_hidden)
        conds = self.loop_conditions(num_loops)
        state = input_h
        for loop in range(num_loops):
            entry = state + input_h
            x = entry if loop == 0 else self.loop_seam.entry(entry, input_h, conds[loop])
            x = self._run_segment(
                layers[n_in : n_in + n_rec], x, stream, conds[loop], loop * c.num_hidden_layers, all_hidden
            )
            state = self.loop_seam.exit(state, self.state_update(state, x, entry), conds[loop], loop)
        if num_loops == 1 and torch.is_grad_enabled():
            # Keep the entry-head gradients present even when only one loop runs.
            touch = self.loop_seam.entry(state[:1], input_h[:1], conds[0]).sum()
            state = state + 0.0 * touch
        h = self._run_segment(layers[n_in + n_rec :], state, stream, conds[num_loops], 0, all_hidden)
        return self.norm_f(h), tuple(all_hidden) if all_hidden is not None else None

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        cache: Dory2Cache | None = None,
        use_cache: bool | None = None,
        num_loops: int | None = None,
        output_hidden_states: bool | None = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        """The backbone with the calling convention of a Hugging Face base model (trl's fused LM head calls it).

        Args:
            input_ids: Token ids of shape [batch, sequence].
            attention_mask: Tensor of shape [batch, total_sequence] (1 = valid token, including cached tokens);
                document ids (``> 1``) split a row into documents.
            inputs_embeds: Tensor of shape [batch, sequence, hidden]; replaces ``input_ids``.
            cache: A :class:`Dory2Cache` when generating.
            use_cache: Return a cache for generation.
            num_loops: Recurrent loops for this call; ``None`` runs ``config.n_recurrent_loops``.
            output_hidden_states: Also return the layer outputs, followed by the final hidden states.
            **kwargs: The document ids ``_packed_seq_ids`` of shape [batch, sequence] (0 = padding) are read; without
                them, ``position_ids`` that restart at 0 inside a row (TRL packing, ``padding_free``) mark the
                documents. The rest is ignored.

        Returns:
            :class:`BaseModelOutputWithPast` with ``last_hidden_state`` of shape [batch, sequence, hidden].

        Raises:
            ValueError: For an incremental forward with padded new tokens.
        """
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        rows, new_tokens = inputs_embeds.shape[:2]
        devices = {p.device for p in self.parameters() if p.device.type != "meta"}
        if len(devices) > 1:
            raise ValueError(
                f"Dory2 runs the looped block on one device, but its weights are on {sorted(map(str, devices))} "
                "(a device_map that splits the model). Load it on one device."
            )
        if use_cache is None:
            use_cache = cache is not None  # a cache that is passed in is used, as in Hugging Face models
        if use_cache and self.training and any(getattr(layer, "gradient_checkpointing", False) for layer in self.layers):
            # Recomputing a checkpointed layer would write its cache entries a second time.
            logger.warning("use_cache=True is incompatible with gradient checkpointing; setting use_cache=False.")
            use_cache = False
            cache = None
        if use_cache and cache is None:
            cache = Dory2Cache()
        if not use_cache:
            cache = None
        generation = None
        packed_seq_ids = kwargs.get("_packed_seq_ids")
        if packed_seq_ids is None:
            packed_seq_ids = _packed_ids_from_positions(kwargs.get("position_ids"), attention_mask, new_tokens)
        document_ids = _document_ids(attention_mask, packed_seq_ids, rows, new_tokens, inputs_embeds.device)
        valid = document_ids > 0
        if cache is not None:
            loops = self.config.n_recurrent_loops if num_loops is None else int(num_loops)
            if cache.tokens > 0 and cache.num_loops != loops:
                raise ValueError(
                    f"the cache was filled with num_loops={cache.num_loops}; continue it with the same value, "
                    f"not {loops}"
                )
            cache.num_loops = loops
            incremental = cache.tokens > 0
            key_mask = None
            if incremental:
                if not bool(valid.all()):
                    raise ValueError("Dory2 generation takes padding in the prompt only (left padding)")
                key_mask = (
                    attention_mask.bool()
                    if attention_mask is not None
                    else torch.ones(rows, cache.tokens + new_tokens, dtype=torch.bool, device=valid.device)
                )
            generation = _Generation(cache, rows, incremental, new_tokens, valid, key_mask)
        stream = _rows_stream(document_ids, generation)
        flat_hidden, flat_all = self.run(inputs_embeds[valid], stream, num_loops, bool(output_hidden_states))
        hidden = _scatter_rows(flat_hidden, valid)
        all_hidden = tuple(_scatter_rows(h, valid) for h in flat_all) + (hidden,) if flat_all is not None else None
        if cache is not None:
            cache.tokens += new_tokens
        return BaseModelOutputWithPast(last_hidden_state=hidden, cache=cache, hidden_states=all_hidden)

    @staticmethod
    def _run_segment(
        layers: list[Dory2DecoderLayer],
        h: torch.Tensor,
        stream: _Stream,
        cond: torch.Tensor | None,
        slot_offset: int,
        all_hidden: list[torch.Tensor] | None,
    ) -> torch.Tensor:
        """Run consecutive layers of one segment (input block, one recurrent loop or output block).

        Args:
            layers: The segment's layers in execution order.
            h: Tensor of shape [tokens, hidden].
            stream: Layout of the token stream.
            cond: Conditioning vector of the segment, or None for the input block.
            slot_offset: Added to each layer's index to select its cache slot.
            all_hidden: Optional list that layer outputs are appended to.

        Returns:
            Tensor with the shape of ``h``.
        """
        for layer in layers:
            h = layer(h, stream, cond, layer.layer_idx + slot_offset)
            if all_hidden is not None:
                all_hidden.append(h)
        return h


class Dory2PreTrainedModel(PreTrainedModel):
    """Hugging Face base class of Dory2: configuration class and weight initialization."""

    config_class = Dory2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Dory2DecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_sdpa = True

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize the parameters ``module`` owns directly, skipping those loaded from a checkpoint.

        Projections and embeddings are drawn from ``N(0, initializer_range)``. The loop-conditioning heads, the seam
        and the adapter gates (:class:`ZeroInitLinear`) start at zero, which makes every modulation the identity and
        closes the exit gates of the loops after the first; ``softplus(0) * sigmoid(0)`` is the initial state-update
        step.

        Args:
            module: A submodule visited by ``post_init``.
        """
        from transformers import initialization as init

        std = self.config.initializer_range
        if isinstance(module, ZeroInitLinear):
            init.zeros_(module.weight)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, Dory2StateUpdate):
            init.zeros_(module.base_alpha_raw)
        elif isinstance(module, Dory2GatedDeltaProduct):
            init.ones_(module.dt_bias)
            init.zeros_(module.A_log)
            init.ones_(module.norm.weight)
        elif isinstance(module, Dory2RMSNorm):
            init.ones_(module.weight)
        elif isinstance(module, nn.Embedding):
            init.normal_(module.weight, 0.0, std)
        elif isinstance(module, (nn.Linear, nn.Conv1d)):
            init.normal_(module.weight, 0.0, std)
            if module.bias is not None:
                init.zeros_(module.bias)


class Dory2ForCausalLM(Dory2PreTrainedModel, GenerationMixin):
    """Dory2.0 causal LM.

    Args:
        config: The model configuration (``config.n_recurrent_loops`` is the default loop count and
            ``config.gdp_kernel`` the GDP kernel).
    """

    # The cache holds recurrent states that cannot be cropped, so assisted generation (which rolls rejected tokens
    # back) is refused, and the loss is a plain per-call mean, so the Trainer must scale it for gradient accumulation.
    _is_stateful = True
    accepts_loss_kwargs = False

    def __init__(self, config: Dory2Config) -> None:
        """Build the model.

        Raises:
            ValueError: For an invalid ``config`` (checked again here, since overrides can follow its own checks).
        """
        config.validate_layer_type()
        config.validate_architecture()
        super().__init__(config)
        self.model = Dory2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        """Return the token embedding.

        Returns:
            The ``nn.Embedding`` with weight [vocab, hidden].
        """
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        """Replace the token embedding.

        Args:
            value: Embedding module mapping token ids to [..., hidden].
        """
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        """Return the LM head.

        Returns:
            The ``nn.Linear`` with weight [vocab, hidden].
        """
        return self.lm_head

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        """Tell ``generate`` not to create a ``DynamicCache``.

        Returns:
            ``False``: :meth:`prepare_inputs_for_generation` creates a :class:`Dory2Cache` instead.
        """
        return False

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        cache: Dory2Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Prepare one ``generate`` step's model inputs, starting a :class:`Dory2Cache` when caching.

        Args:
            input_ids: Token ids of shape [batch, sequence] generated so far.
            cache: The cache of the previous steps, or None at the first step.
            attention_mask: Tensor of shape [batch, total_sequence] (1 = valid token, left padding).
            inputs_embeds: Optional embeddings of shape [batch, sequence, hidden] for the first step.
            use_cache: Whether to keep a cache.
            **kwargs: Generation model kwargs, forwarded unchanged to ``GenerationMixin.prepare_inputs_for_generation``.

        Returns:
            The keyword arguments of :meth:`forward` for this step.
        """
        if cache is None and use_cache:
            cache = Dory2Cache()
        return super().prepare_inputs_for_generation(
            input_ids,
            cache=cache,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Dory2Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        num_loops: int | None = None,
        past_key_values: Dory2Cache | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        """Run the looped decoder and the LM head.

        Args:
            input_ids: Token ids of shape [batch, sequence].
            attention_mask: Tensor of shape [batch, total_sequence] (1 = valid token, including cached tokens);
                document ids (``> 1``) split a row into documents.
            position_ids: Not an input (the model has no positional embedding); positions that restart at 0
                inside a row mark the documents of a packed batch.
            cache: A :class:`Dory2Cache` when generating (called ``past_key_values`` before transformers 5.24).
            inputs_embeds: Tensor of shape [batch, sequence, hidden]; replaces ``input_ids``.
            labels: Target ids of the shape of ``input_ids``, shifted inside; ``-100`` is ignored.
            use_cache: Return a cache for generation.
            output_hidden_states: Also return the layer outputs, followed by the final hidden states.
            return_dict: Unused; a :class:`CausalLMOutputWithPast` is always returned.
            logits_to_keep: Number of trailing positions, or integer position indices of shape [kept], whose logits
                are computed; ``0`` computes all of them.
            num_loops: Recurrent loops for this call; ``None`` runs ``config.n_recurrent_loops``.
            past_key_values: Alias of ``cache`` kept for callers written against older transformers.
            **kwargs: Other keys from the trainer or ``generate``; the document ids ``_packed_seq_ids`` of shape
                [batch, sequence] (0 = padding) are read, the rest is ignored.

        Returns:
            :class:`CausalLMOutputWithPast` with ``logits`` of shape [batch, sequence, vocab], the FP32 ``loss`` when
            ``labels`` are given, the cache and the hidden states when requested.

        Raises:
            ValueError: For an incremental forward with padded new tokens, or ``labels`` with ``logits_to_keep``.
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            cache=cache if cache is not None else past_key_values,
            use_cache=use_cache,
            num_loops=num_loops,
            output_hidden_states=output_hidden_states,
            **kwargs,
        )
        hidden = outputs.last_hidden_state
        if labels is not None and not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
            raise ValueError("labels need the logits of every position: pass logits_to_keep=0")
        if isinstance(logits_to_keep, int):
            kept = hidden if logits_to_keep == 0 else hidden[:, -logits_to_keep:, :]
        else:
            kept = hidden[:, logits_to_keep, :]
        logits = self.lm_head(kept)
        loss = None
        if labels is not None:
            targets = labels.reshape(logits.shape[:-1])[..., 1:].clone()
            documents = kwargs.get("_packed_seq_ids")
            if documents is None:
                documents = _packed_ids_from_positions(position_ids, attention_mask, targets.shape[-1] + 1)
            if documents is None and attention_mask is not None and bool((attention_mask > 1).any()):
                documents = attention_mask[:, -labels.shape[-1] :].long()  # document ids, as the backbone reads them
            if documents is not None and documents.shape == labels.shape:
                # The first token of a packed document is not a target of the last token of the one before it.
                targets[documents[..., 1:] != documents[..., :-1]] = -100
            loss = F.cross_entropy(
                logits[..., :-1, :].float().reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
        )
