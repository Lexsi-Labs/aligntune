"""Compatibility shims for model architectures transformers doesn't fully cover."""

import importlib
import logging

logger = logging.getLogger(__name__)

# (model_type, model package, pretrained base class, new class name)
_SEQUENCE_CLASSIFICATION_GAPS = [
    ("cohere", "transformers.models.cohere", "CoherePreTrainedModel", "CohereForSequenceClassification"),
    ("cohere2", "transformers.models.cohere2", "Cohere2PreTrainedModel", "Cohere2ForSequenceClassification"),
]


def register_missing_sequence_classification() -> None:
    """Give Cohere-family text models an AutoModelForSequenceClassification class.

    transformers ships no CohereForSequenceClassification / Cohere2ForSequenceClassification,
    so reward and PPO value models built from Aya Expanse / Tiny Aya fail with
    "Unrecognized configuration class". Build them from GenericForSequenceClassification,
    the same base transformers uses for Llama/Qwen, and register them. Idempotent.

    AutoModelForSequenceClassification.register() is a silent no-op for config classes
    defined inside transformers (it guards against remote code hijacking native models),
    so this declares the class the way transformers declares its own: an entry in the
    model-type -> class-name table plus the class exposed on the model package.
    """
    try:
        from transformers.modeling_layers import GenericForSequenceClassification
        from transformers.models.auto.modeling_auto import MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES
    except ImportError:
        return

    for model_type, module_path, pretrained_name, cls_name in _SEQUENCE_CLASSIFICATION_GAPS:
        if model_type in MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES:
            continue  # natively supported, or already registered
        try:
            module = importlib.import_module(module_path)
            pretrained_cls = getattr(module, pretrained_name)
        except (ImportError, AttributeError):
            continue
        if not hasattr(module, cls_name):
            model_cls = type(cls_name, (GenericForSequenceClassification, pretrained_cls), {"__module__": module_path})
            setattr(module, cls_name, model_cls)
        MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES[model_type] = cls_name
        logger.debug("Registered %s for AutoModelForSequenceClassification", cls_name)


def register_dory2() -> bool:
    """Make ``model_type: dory2`` checkpoints load through the Auto classes.

    NVIDIA's Dory2 (``nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16``) has no class in the transformers releases checked
    (up to 5.27.1) and the checkpoint ships no modelling file, so ``AutoConfig`` and ``AutoModelForCausalLM`` fail on it
    and ``trust_remote_code`` does not help. This registers the copy vendored in
    ``aligntune.third_party.dory2``. When the installed transformers already knows ``dory2``, nothing is registered and
    transformers' own class is used.

    The vendored model is registered for ``AutoModelForCausalLM`` only. Idempotent.

    Returns:
        True when the vendored classes are registered (now or earlier), False when transformers has its own ``dory2`` or
        the vendored code cannot be imported.
    """
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    except ImportError:
        return False
    try:
        from aligntune.third_party.dory2 import Dory2Config, Dory2ForCausalLM
    except ImportError as exc:
        logger.debug("Dory2 is not registered: %s", exc)
        return False
    if "dory2" in CONFIG_MAPPING:
        return CONFIG_MAPPING["dory2"] is Dory2Config
    AutoConfig.register("dory2", Dory2Config)
    AutoModelForCausalLM.register(Dory2Config, Dory2ForCausalLM)
    logger.debug("Registered Dory2Config and Dory2ForCausalLM with the Auto classes")
    return True
