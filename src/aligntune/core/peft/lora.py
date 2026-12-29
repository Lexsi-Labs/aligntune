"""
LoRA adapter implementation.
"""
import logging
from typing import Any, List

from .loop_targets import with_loop_targets
from .embedding_utils import resolve_embedding_module_names

logger = logging.getLogger(__name__)


def get_peft_value(config: Any, *names: str, default: Any = None) -> Any:
    """Resolve a PEFT option from explicit factory kwargs or config fields."""
    extra_params = getattr(getattr(config, "train", None), "extra_params", {}) or {}
    model_config = getattr(config, "model", None)
    peft_config = _field(model_config, "peft")
    for name in names:
        if name in extra_params:
            return extra_params[name]
        for source in (peft_config, model_config):
            value = _field(source, name)
            if value is not None:
                return value
    return default


def _field(obj: Any, name: str) -> Any:
    """``obj.name``, or ``obj[name]`` for a dict model config."""
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def plain_module_names(value: Any) -> Any:
    """A string of module names ("q_proj" or "q_proj,v_proj") becomes a list.

    Left as a string it is read as a regex by peft and iterated character by character
    elsewhere ("Target modules {'r', '_', 'j', 'p', 'q', 'o'} not found"). "all-linear" and
    strings with regex characters are kept as they are.
    """
    if isinstance(value, str) and value.lower() != "all-linear" and not any(c in value for c in ".*+?[](){}|^$\\"):
        return [n.strip() for n in value.split(",") if n.strip()]
    return value


class LoraAdapter:
    """Standard LoRA adapter with support for rsLoRA and initializations.

    Previously subclassed a PEFTAdapterBase ABC (core/peft/base.py, now
    merged in here). MoA/Text2LoRA/Doc2LoRA are the only other adapter
    variants in the codebase and are deliberately standalone tools with
    their own APIs (see docs/advanced/adapters.md) rather than
    PEFTAdapterBase subclasses, so the base class had exactly one
    implementation by design, not as a placeholder for more.
    """

    def __init__(self, config: Any):
        self.config = config
        self.target_modules = self._resolve_target_modules()

    def _resolve_target_modules(self) -> List[str]:
        if hasattr(self.config.model, 'peft') and self.config.model.peft is not None:
            if getattr(self.config.model.peft, 'target_modules', None) is not None:
                return plain_module_names(self.config.model.peft.target_modules)

        model_config = self.config.model
        if isinstance(model_config, dict):
            target_modules = model_config.get('target_modules', model_config.get('lora_target_modules'))
        else:
            target_modules = getattr(model_config, 'target_modules', getattr(model_config, 'lora_target_modules', None))
        # Looped models resolve default targets to their own linears (loop_targets.with_loop_targets).
        self._default_targets = target_modules is None
        if target_modules is None:
            # Fallback will happen dynamically based on the model if needed
            return ["q_proj", "k_proj", "v_proj", "o_proj"]
        return plain_module_names(target_modules)

    def _resolve_all_linear_target_modules(self, model: Any) -> List[str]:
        """
        Resolve the HF-PEFT "all-linear" shorthand into an explicit list of leaf
        module names (e.g. "q_proj", "gate_proj", ...) for every nn.Linear
        submodule, excluding the output/LM-head layer. Unlike HF's own
        peft.LoraConfig, target_modules here is a plain string iterated
        character-by-character if left as "all-linear" - this resolves it to a
        real list before that happens, and works for both the transformers and
        Unsloth code paths (Unsloth does not understand the "all-linear" string
        either).
        """
        import torch.nn as nn

        output_module = None
        get_output_embeddings = getattr(model, "get_output_embeddings", None)
        if callable(get_output_embeddings):
            output_module = get_output_embeddings()

        leaf_names = set()
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if output_module is not None and module is output_module:
                continue
            leaf_names.add(name.rsplit(".", 1)[-1])

        return sorted(leaf_names)

    def _scope_to_language_model(self, model: Any, target_modules: List[str]) -> Any:
        """
        For vision-language models (image-text-to-text heads such as aya_vision
        or cohere_compass), return a PEFT regex restricting ``target_modules`` to
        the language model, so the vision tower and projector get no adapters.
        Other models get ``target_modules`` back unchanged. Disable with
        ``language_model_only=False`` in the PEFT config.
        """
        import re
        from transformers.models.auto.modeling_auto import (
            MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
            MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
        )

        model_type = getattr(model.config, "model_type", None)
        if (
            not get_peft_value(self.config, "language_model_only", default=True)
            or model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
            or model_type not in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
            or not callable(getattr(model, "get_decoder", None))
        ):
            return target_modules
        decoder = model.get_decoder()
        prefix = next((name for name, module in model.named_modules() if module is decoder and name), None)
        if prefix is None:
            return target_modules
        names = "|".join(re.escape(m) for m in target_modules)
        return rf"{re.escape(prefix)}\..*\.(?:{names})"

    def _auto_detect_target_modules(self, available_modules: List[str], model_type: str) -> List[str]:
        patterns = [
            ("c_attn", "c_proj"),  # GPT-2 style
            ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),  # LLaMA style (full)
            ("q_proj", "k_proj", "v_proj", "o_proj"),  # LLaMA style (base)
            ("query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"),  # Falcon/Bloom style
        ]

        for pattern in patterns:
            if all(any(m in name for name in available_modules) for m in pattern):
                return list(pattern)

        # Architecture-based fallback
        model_type = model_type.lower()
        if any(x in model_type for x in ["qwen", "llama", "mistral", "gemma"]):
            return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        elif "phi" in model_type:
            return ["q_proj", "k_proj", "v_proj", "dense"]
        elif any(x in model_type for x in ["gpt2", "gpt", "dialogpt"]):
            return ["c_attn", "c_proj", "c_fc"]
        return ["q_proj", "k_proj", "v_proj", "o_proj"]

    def _resolve_lora_hyperparams(
        self,
        default_r: int = 16,
        default_alpha: int = 32,
        default_dropout: float = 0.05,
    ) -> "tuple[int, int, float]":
        """
        Resolve (r, alpha, dropout), preferring the nested config.model.peft.*
        (the PeftConfigData object create_sft_trainer()/create_rl_trainer()
        actually populate from lora_r=/lora_alpha=/lora_dropout=) over flat
        config.model.lora_r/lora_alpha/lora_dropout attributes, which most
        config types never set at all.

        Mirrors the resolution lora.py's LoraAdapter already does correctly;
        subclasses that read the flat attributes only (skipping .peft
        entirely) silently ignore whatever the caller actually configured
        and always fall through to this method's hardcoded defaults instead.
        """
        return (
            get_peft_value(self.config, 'lora_r', 'lora_rank', 'rank', default=default_r),
            get_peft_value(self.config, 'lora_alpha', 'alpha', default=default_alpha),
            get_peft_value(self.config, 'lora_dropout', 'dropout', default=default_dropout),
        )

    def _get_loftq_config(self) -> Any:
        if get_peft_value(self.config, 'loftq_init', default=False):
            try:
                from peft import LoftQConfig
                return LoftQConfig(loftq_bits=4)
            except ImportError:
                logger.warning("PEFT LoftQConfig not available. Ignoring loftq_init.")
        return None

    def apply_to_sentence_transformer(self, model: Any, fast_sentence_transformer: Any = None) -> Any:
        """Apply the shared LoRA settings to a sentence encoder.

        Sentence Transformers wraps the underlying HF model in its first
        module. Unsloth's FastSentenceTransformer patches that wrapper, so
        the language-model-specific ``apply_to_unsloth`` path is unsuitable.
        Without ``fast_sentence_transformer`` (no Unsloth: mps/cpu) the same
        settings go to PEFT through ``SentenceTransformer.add_adapter``.
        """
        encoder = model[0].auto_model
        available = {name.rsplit(".", 1)[-1] for name, _ in encoder.named_modules()}
        configured = plain_module_names(getattr(self.config.model, "lora_target_modules", None))
        if isinstance(configured, str) and configured.lower() == "all-linear":
            targets = self._resolve_all_linear_target_modules(encoder)
        elif configured is not None:
            targets = [configured] if isinstance(configured, str) else list(configured)
            missing = [name for name in targets if name not in available]
            if missing:
                raise ValueError(f"LoRA target modules absent from encoder: {missing}")
        else:
            targets = [
                name for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
                if name in available
            ]
            if not targets:
                targets = [name for name in ("query", "key", "value", "dense") if name in available]
            if not targets:
                # DistilBERT names its attention projections q_lin/k_lin/v_lin.
                targets = [name for name in ("q_lin", "k_lin", "v_lin") if name in available]
        if not targets:
            raise ValueError(
                "Could not identify LoRA target modules in the sentence encoder "
                f"({type(encoder).__name__}); set lora_target_modules to its layer names"
            )

        settings = dict(
            r=get_peft_value(self.config, "lora_r", "lora_rank", "rank", default=16),
            lora_alpha=get_peft_value(self.config, "lora_alpha", "alpha", default=32),
            lora_dropout=get_peft_value(self.config, "lora_dropout", "dropout", default=0.0),
            target_modules=targets,
            use_rslora=get_peft_value(self.config, "use_rslora", "rslora_enabled", "rslora", default=False),
            task_type="FEATURE_EXTRACTION",
        )
        if fast_sentence_transformer is None:
            from peft import LoraConfig

            model.add_adapter(LoraConfig(**settings))
            return model
        return fast_sentence_transformer.get_peft_model(
            model,
            **settings,
            use_gradient_checkpointing=getattr(self.config.model, "gradient_checkpointing", False),
            random_state=getattr(self.config.model, "seed", 42),
        )
    
    def apply_to_cross_encoder(self, model: Any) -> Any:
        """Apply LoRA to a Sentence Transformers ``CrossEncoder`` as ``SEQ_CLS``.

        ``task_type="SEQ_CLS"`` makes PEFT keep the score head (``classifier``
        or ``score``) fully trainable and save it with the adapter
        (``modules_to_save``). ``CrossEncoder.add_adapter`` does neither on
        sentence-transformers 5.x, so the HF model is wrapped directly. By
        default the adapter targets the encoder's attention and feed-forward
        projections, never the head. A head that PEFT does not keep trainable
        is refused, since the adapter would then train without it.
        """
        from peft import LoraConfig, get_peft_model

        module = model[0]
        attr = next(
            (name for name in ("model", "auto_model") if name in getattr(module, "_modules", {})),
            None,
        )
        if attr is None:
            raise ValueError("Could not find the transformer inside the cross-encoder")
        encoder = getattr(module, attr)
        head = {"classifier", "score"}
        names = [name for name, _ in encoder.named_modules() if name]
        configured = plain_module_names(getattr(self.config.model, "lora_target_modules", None))
        if isinstance(configured, str) and configured.lower() == "all-linear":
            targets = self._resolve_all_linear_target_modules(encoder)
        elif configured is not None:
            targets = [configured] if isinstance(configured, str) else list(configured)
            available = {name.rsplit(".", 1)[-1] for name in names}
            missing = [name for name in targets if name not in available]
            if missing:
                raise ValueError(f"LoRA target modules absent from the cross-encoder: {missing}")
        else:
            body = [name for name in names if name.split(".", 1)[0] not in head]
            for group in (
                ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
                ("query", "key", "value", "dense"),
                ("q_lin", "k_lin", "v_lin", "out_lin", "lin1", "lin2"),
            ):
                targets = [name for name in body if name.rsplit(".", 1)[-1] in group]
                if targets:
                    break
        if not targets:
            raise ValueError(
                "Could not identify LoRA target modules in the cross-encoder "
                f"({type(encoder).__name__}); set lora_target_modules to its layer names"
            )
        settings = LoraConfig(
            r=get_peft_value(self.config, "lora_r", "lora_rank", "rank", default=16),
            lora_alpha=get_peft_value(self.config, "lora_alpha", "alpha", default=32),
            lora_dropout=get_peft_value(self.config, "lora_dropout", "dropout", default=0.0),
            target_modules=targets,
            use_rslora=get_peft_value(self.config, "use_rslora", "rslora_enabled", "rslora", default=False),
            task_type="SEQ_CLS",
        )
        wrapped = get_peft_model(encoder, settings)
        trainable_head = [
            name for name, parameter in wrapped.named_parameters()
            if parameter.requires_grad and any(f".{part}." in f".{name}" for part in head)
            and "lora_" not in name
        ]
        if not trainable_head:
            raise ValueError(
                "LoRA is refused for this cross-encoder: PEFT did not keep its score head "
                "(classifier/score) trainable, so it would be neither trained nor saved"
            )
        setattr(module, attr, wrapped)
        return model

    def apply_to_transformers(self, model: Any, task_type: str = "CAUSAL_LM") -> Any:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as e:
            raise ImportError("PEFT required for LoRA. Install with: pip install peft") from e

        # Extract config values
        lora_r = get_peft_value(self.config, 'lora_r', 'lora_rank', 'rank', default=16)
        lora_alpha = get_peft_value(self.config, 'lora_alpha', 'alpha', default=32)
        lora_dropout = get_peft_value(self.config, 'lora_dropout', 'dropout', default=0.05)
        bias = get_peft_value(self.config, 'bias', default='none')
        use_dora = get_peft_value(self.config, 'use_dora', 'dora_enabled', default=False)
        use_rslora = get_peft_value(self.config, 'use_rslora', 'rslora_enabled', 'rslora', default=False)
        init_weights = get_peft_value(self.config, 'init_lora_weights', 'init_weights', default=True)

        # Check PiSSA
        if get_peft_value(self.config, 'pissa_init', default=False):
            init_weights = "pissa"

        # Auto-detect target modules if needed
        available_modules = [name for name, _ in model.named_modules()]
        model_type = getattr(model.config, "model_type", "unknown")

        if isinstance(self.target_modules, str) and self.target_modules.lower() == "all-linear":
            # Resolve the HF-PEFT shorthand ourselves instead of iterating the raw
            # string character-by-character below.
            target_modules = self._resolve_all_linear_target_modules(model)
        else:
            target_modules = self.target_modules

        valid_modules = [m for m in target_modules if any(m in name for name in available_modules)]
        if not valid_modules:
            valid_modules = self._auto_detect_target_modules(available_modules, model_type)
        valid_modules = with_loop_targets(valid_modules, available_modules, model_type, getattr(self, '_default_targets', False), model)
        if not valid_modules:
            logger.warning(
                f"Target modules {self.target_modules} not found. "
                f"Attempting to proceed with auto-detected: {valid_modules}"
            )

        modules_to_save = None
        if getattr(self.config.model, 'train_embeddings', False):
            modules_to_save = resolve_embedding_module_names(model)
            logger.info(
                "Training full embedding modules alongside LoRA: %s",
                modules_to_save,
            )

        valid_modules = self._scope_to_language_model(model, valid_modules)
        logger.info(f"Building LoRA config: r={lora_r}, alpha={lora_alpha}, targets={valid_modules}")

        config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=valid_modules,
            modules_to_save=modules_to_save,
            lora_dropout=lora_dropout,
            bias=bias,
            task_type=task_type,
            use_dora=use_dora,
            use_rslora=use_rslora,
            init_lora_weights=init_weights,
        )

        if use_dora:
            logger.info("DoRA (Weight-Decomposed LoRA) enabled")
        if use_rslora:
            logger.info("rsLoRA (Rank-Stabilized LoRA) enabled")
        if init_weights in ["pissa", "pissa_niter_4", "pissa_niter_16"]:
            logger.info(f"PiSSA initialization enabled: {init_weights}")

        peft_model = get_peft_model(model, config)
        peft_model.print_trainable_parameters()
        return peft_model

    def apply_to_unsloth(self, model: Any, model_type: str, available_modules: List[str]) -> Any:
        from unsloth import FastLanguageModel

        if isinstance(self.target_modules, str) and self.target_modules.lower() == "all-linear":
            # Resolve the HF-PEFT shorthand ourselves - Unsloth's own get_peft_model
            # does not understand it either and would iterate the raw string too.
            target_modules = self._resolve_all_linear_target_modules(model)
        else:
            target_modules = self.target_modules

        valid_modules = [m for m in target_modules if any(m in name for name in available_modules)]
        if not valid_modules:
            valid_modules = self._auto_detect_target_modules(available_modules, model_type)

        if not valid_modules:
            raise ValueError(
                f"Target modules {target_modules} not found in the base model (type: {model_type}). "
                f"Available modules include: {available_modules[:10]}... "
            )
        valid_modules = with_loop_targets(valid_modules, available_modules, model_type, getattr(self, '_default_targets', False), model)

        logger.info(f"Using target modules for {model_type}: {valid_modules}")

        # Some config types (e.g. UnifiedESConfig) nest LoRA hyperparameters
        # under config.model.peft.* instead of flat config.model.lora_* -
        # apply_to_transformers() above already handles this; mirror it here.
        # Getting this wrong isn't just a wrong-default issue for ES: its
        # vLLM rollout backend is separately configured with
        # max_lora_rank=config.model.peft.rank, so an adapter built here at
        # the flat-attribute fallback (16) instead of the real configured
        # rank crashes vLLM with "LoRA rank 16 is greater than
        # max_lora_rank 8".
        lora_r = get_peft_value(self.config, 'lora_r', 'lora_rank', 'rank', default=16)
        lora_alpha = get_peft_value(self.config, 'lora_alpha', 'alpha', default=16)
        lora_dropout = get_peft_value(self.config, 'lora_dropout', 'dropout', default=0.0)
        # Unsloth's fast-patching path only fully optimizes bias="none" (a
        # non-"none" value still works - Unsloth just logs a one-time warning
        # and falls back to patching every other layer, at a performance
        # cost) - still forwarded rather than hardcoded so the config actually
        # takes effect, matching apply_to_transformers() above.
        bias = get_peft_value(self.config, 'bias', default='none')
        use_dora = get_peft_value(self.config, 'use_dora', 'dora_enabled', default=False)

        # Not every config type nests a `.train` section (e.g. UnifiedESConfig
        # has `.es` instead) - fall back to the same defaults `getattr` below
        # would have applied if `.train` existed but lacked these fields.
        train_config = getattr(self.config, 'train', None)

        unsloth_model = FastLanguageModel.get_peft_model(
            model,
            r=lora_r,
            target_modules=valid_modules,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias=bias,
            # SFT configs keep gradient_checkpointing on `.train`, RL and distill configs on `.model`.
            use_gradient_checkpointing=getattr(
                train_config, 'gradient_checkpointing',
                getattr(getattr(self.config, 'model', None), 'gradient_checkpointing', "unsloth")),
            random_state=getattr(train_config, 'seed', 3407),
            use_rslora=get_peft_value(self.config, 'use_rslora', 'rslora_enabled', 'rslora', default=False),
            use_dora=use_dora,
            loftq_config=self._get_loftq_config(),
        )
        return unsloth_model
