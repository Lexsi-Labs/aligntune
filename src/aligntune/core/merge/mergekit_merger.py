"""
MergekitMerger — thin wrapper around the `mergekit` library.

Mergekit handles the actual merge algorithms. This build supports:
- Basic: linear
- Task vectors: task_arithmetic
- RL-optimized: ram

This class only generates a mergekit YAML config from AlignTune
parameters and invokes mergekit via subprocess.

Install mergekit with:
    pip install mergekit
"""

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Union, Dict, Any

import yaml

from .base import BaseMerger

logger = logging.getLogger(__name__)

SUPPORTED_METHODS = [
    # Basic methods
    "linear",           # Simple weighted average
    "slerp",            # Spherical interpolation (2 models only)

    # Task vector methods
    "task_arithmetic",  # Basic task vector merging
    "ties",             # Task vectors + sparsification + sign consensus
    "dare_ties",        # DARE random pruning + TIES
    "della",            # Adaptive magnitude-based pruning

    # RL-optimized methods (for PPO/DPO agents)
    "ram",              # Reinforced Agent Merging (sparse RL task vectors)
    "ramplus_tl",       # RAM+ with adaptive rescaling
]


# Methods with no base model. mergekit takes a base that is not among the inputs as one more input,
# so naming one for a linear merge of two tuned models stops it with "Missing required parameter weight".
METHODS_WITHOUT_BASE = ("linear",)

# Listed for forward compatibility, but mergekit does not ship them (yet).
_UNIMPLEMENTED_UPSTREAM_METHODS = ("ram", "ramplus_tl")


def _mergekit_has_method(method: str) -> bool:
    """Return True if the installed mergekit registers ``method``."""
    try:
        from mergekit.merge_methods import REGISTERED_MERGE_METHODS
    except ImportError:
        # Cannot introspect; let mergekit-yaml report any problem itself.
        return True
    return method in REGISTERED_MERGE_METHODS


def restore_chat_template(source_model: str, output_path) -> bool:
    """Give a merged model back the chat template mergekit leaves out.

    mergekit rebuilds the tokenizer files in the output and does not carry the
    chat template over, so a merged chat model could no longer format a
    conversation. When the output has none, copy the one from ``source_model``
    (the base model, else the first model). Never fails the merge; returns
    whether a template was written.
    """
    try:
        from transformers import AutoTokenizer

        output_path = str(output_path)
        merged = AutoTokenizer.from_pretrained(output_path)
        if getattr(merged, "chat_template", None):
            return False
        template = getattr(AutoTokenizer.from_pretrained(str(source_model)), "chat_template", None)
        if not template:
            return False
        merged.chat_template = template
        merged.save_pretrained(output_path)
        logger.info("Copied the chat template from %s into the merged model", source_model)
        return True
    except Exception as e:  # a missing template must not fail a finished merge
        logger.warning("Could not restore the chat template from %s: %s", source_model, e)
        return False


PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json")


def restore_processor_files(source_model, output_path) -> list:
    """Give a merged model back the processor files mergekit leaves out.

    mergekit writes the weights, config and tokenizer but not ``preprocessor_config.json`` and its
    siblings. A model whose architecture loads a processor (Qwen3.5 goes through the Qwen3-VL one)
    then cannot be served: vLLM stops with "Can't load image processor ... preprocessor_config.json".
    Copy each file the output lacks from ``source_model`` (a local folder or a hub id; a list is tried in
    order, first hit wins). Never fails the merge; returns the names copied.
    """
    import shutil
    from pathlib import Path

    sources = [source_model] if isinstance(source_model, (str, Path)) else list(source_model or [])
    output_path, copied = Path(output_path), []
    for name in PROCESSOR_FILES:
        if (output_path / name).exists():
            continue
        for source in sources:
            try:
                if Path(str(source)).is_dir():  # a local folder is only ever read locally, never looked up on the Hub
                    src = Path(str(source)) / name
                    if not src.is_file():
                        continue
                else:
                    from huggingface_hub import hf_hub_download

                    src = Path(hf_hub_download(str(source), name))
                shutil.copyfile(src, output_path / name)
                copied.append(name)
                break
            except Exception as e:  # most models have no processor files: that is fine
                logger.debug("No %s to copy from %s: %s", name, source, e)
    if copied:
        logger.info("Copied %s from %s into the merged model", copied, source_model)
    return copied


def _models_named_in(yaml_content: str) -> list:
    """The models a mergekit config names, base model first (``a+lora`` counts as ``a``). Never raises."""
    try:
        cfg = yaml.safe_load(yaml_content)
        refs = [cfg.get("base_model")]
        refs += [m.get("model") for m in cfg.get("models") or [] if isinstance(m, dict)]
        for part in cfg.get("slices") or []:
            refs += [s.get("model") for s in part.get("sources") or [] if isinstance(s, dict)]
        # a model with a LoRA adapter is written as {"model": {"model": name, "lora": adapter}}
        refs = [r.get("model") if isinstance(r, dict) else r for r in refs]
    except Exception:  # an odd config must not fail a finished merge
        return []
    names = [r.split("+")[0] for r in refs if isinstance(r, str) and r]
    return list(dict.fromkeys(names))


def _require_mergekit() -> None:
    """Raise a helpful ImportError if mergekit is not installed."""
    try:
        import mergekit  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "mergekit is required for this merge method.\n"
            "Install it with:  pip install mergekit\n"
            "See https://github.com/arcee-ai/mergekit for details."
        ) from exc


class MergekitMerger(BaseMerger):
    """
    Wraps the mergekit library to perform model merges.

    Supported methods:
    - Basic: linear
    - Task vectors: task_arithmetic
    - RL-optimized: ram

    mergekit is NOT imported at module level so the rest of AlignTune continues
    to work even when mergekit is not installed.
    """

    def supports_method(self) -> list[str]:
        return list(SUPPORTED_METHODS)

    # ------------------------------------------------------------------
    # YAML config generation
    # ------------------------------------------------------------------

    def build_config(
        self,
        models: list[str],
        method: str,
        base_model: Optional[str] = None,
        weights: Optional[list[float]] = None,
        density: Optional[float] = None,
        epsilon: Optional[float] = None,
        t: Optional[float] = None,
        dtype: str = "bfloat16",
        global_params: Optional[Dict[str, Any]] = None,
        lora_adapters: Optional[list[Optional[str]]] = None,
    ) -> dict:
        """
        Build a mergekit config dict from AlignTune parameters.

        Args:
            models: List of model paths / HF IDs to merge. If lora_adapters provided, these are base models.
            method: One of SUPPORTED_METHODS.
            base_model: Base model path (required for task_arithmetic / ram).
            weights: Per-model weight list (must align with *models*).
            density: Sparsity density for TIES / DARE-TIES / DELLA (0.0 – 1.0).
            epsilon: Per-model epsilon for DELLA adaptive pruning range (density ± epsilon).
            t: SLERP interpolation factor (0.0 – 1.0).
            dtype: Target dtype for the merged model.
            global_params: Additional global parameters:
                - For RAM: {"epsilon": 1e-5} - threshold for unchanged parameters
            lora_adapters: Optional list of LoRA adapter paths, one per model. None = no adapter for that model.

        Returns:
            dict suitable for yaml.dump() → mergekit YAML.
        """
        method = method.lower()
        if method not in SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported merge method '{method}'. "
                f"Supported: {SUPPORTED_METHODS}"
            )

        if method in _UNIMPLEMENTED_UPSTREAM_METHODS and not _mergekit_has_method(method):
            raise ValueError(
                f"Merge method '{method}' is not implemented by the installed mergekit. "
                "Use 'della', 'ties' or 'dare_ties' instead."
            )

        if weights is None:
            n = len(models)
            weights = [round(1.0 / n, 6)] * n

        if len(weights) != len(models):
            raise ValueError(
                f"Number of weights ({len(weights)}) must match "
                f"number of models ({len(models)})."
            )

        # Validate base_model requirements
        methods_requiring_base = ("slerp", "task_arithmetic", "ties", "dare_ties", "della", "ram", "ramplus_tl")
        if method in methods_requiring_base:
            if base_model is None:
                logger.warning(
                    f"base_model not provided for {method}. Using first model as base. "
                    f"For task vector and RL methods, "
                    f"base should be the original pretrained model."
                )
                base_model = models[0]
            elif base_model in models:
                logger.warning(
                    f"base_model '{base_model}' is also in models list. "
                    f"For task vector and RL methods, base should typically be a separate pretrained model."
                )

        # An empty list means no adapters, the same as None
        if not lora_adapters:
            lora_adapters = None

        # Validate lora_adapters if provided
        if lora_adapters is not None:
            if len(lora_adapters) != len(models):
                raise ValueError(
                    f"Number of lora_adapters ({len(lora_adapters)}) must match "
                    f"number of models ({len(models)})."
                )

        # Build model list entries
        model_entries = []
        for i, (model, weight) in enumerate(zip(models, weights)):
            # Determine if we need nested model format (for LoRA support)
            lora_path = lora_adapters[i] if lora_adapters else None

            if lora_path is not None:
                # Use nested format for LoRA
                entry: dict = {
                    "model": {
                        "model": model,
                        "lora": lora_path,
                    }
                }
            else:
                # Use simple format (backward compatible)
                entry: dict = {"model": model}

            # Build parameters
            params: dict = {}

            # DELLA: weight + density + epsilon (all per-model)
            if method == "della":
                params["weight"] = weight
                if density is not None:
                    params["density"] = density
                if epsilon is not None:
                    params["epsilon"] = epsilon

            # TIES/DARE: weight + density (per-model)
            elif method in ("ties", "dare_ties"):
                params["weight"] = weight
                if density is not None:
                    params["density"] = density

            # Linear/Task Arithmetic: weight only (per-model)
            elif method in ("linear", "task_arithmetic"):
                params["weight"] = weight

            # RAM methods don't use per-model parameters (use global_params instead)
            # SLERP doesn't use per-model parameters (uses global t parameter)

            if params:
                entry["parameters"] = params
            model_entries.append(entry)

        config: dict = {
            "models": model_entries,
            "merge_method": method,
            "dtype": dtype,
        }

        # Name the base model only for a method that uses one (see METHODS_WITHOUT_BASE)
        if base_model is not None and method not in METHODS_WITHOUT_BASE:
            config["base_model"] = base_model

        # Add global parameters
        if global_params:
            config["parameters"] = global_params
        elif method == "slerp":
            # SLERP uses global 't' parameter (default 0.5 if not provided)
            t_value = t if t is not None else 0.5
            config["parameters"] = {"t": t_value}

        return config

    def generate_yaml(
        self,
        models: list[str],
        method: str,
        **kwargs,
    ) -> str:
        """
        Generate a mergekit YAML string from AlignTune parameters.

        Args:
            models: Model paths / HF IDs.
            method: Merge method.
            **kwargs: Forwarded to build_config().

        Returns:
            YAML string.
        """
        config = self.build_config(models, method, **kwargs)
        return yaml.dump(config, default_flow_style=False, sort_keys=False)

    @staticmethod
    def _vocab_sizes(models: list) -> list:
        """Vocabulary size of each model from its config; None where it cannot be read."""
        sizes = []
        for model in models:
            try:
                # config.json only: no model code is imported or run
                from transformers import PretrainedConfig
                cfg, _ = PretrainedConfig.get_config_dict(model)
                size = cfg.get("vocab_size") or (cfg.get("text_config") or {}).get("vocab_size")
            except Exception:
                size = None
            sizes.append(size)
        return sizes

    def _with_tokenizer_source(self, yaml_str: str, models: list, base_model: Optional[str]) -> str:
        """
        Add ``tokenizer_source`` when the models' vocabularies differ in size.

        A model whose embeddings were resized to the tokenizer length differs in vocabulary size from the original
        (padded) base, and a method that subtracts the base failed with "The size of tensor a
        (248077) must match the size of tensor b (248320)". With a tokenizer source, mergekit maps each model's
        embeddings onto one vocabulary. Nothing changes when the sizes match, are unreadable, or the config
        already names a tokenizer.
        """
        config = yaml.safe_load(yaml_str)
        if not isinstance(config, dict) or config.get("tokenizer_source") or config.get("tokenizer"):
            return yaml_str
        if not config.get("base_model"):  # the method has no base, so "base" cannot be the tokenizer source
            base_model = None
        sizes = self._vocab_sizes(list(models) + ([base_model] if base_model else []))
        known = {s for s in sizes if s}
        if len(known) < 2:
            return yaml_str
        config["tokenizer_source"] = "base" if base_model else models[0]
        logger.info("Vocabulary sizes differ (%s): merging with tokenizer_source=%s", sorted(known), config["tokenizer_source"])
        return yaml.dump(config, default_flow_style=False, sort_keys=False)

    # ------------------------------------------------------------------
    # Merge execution
    # ------------------------------------------------------------------

    @staticmethod
    def _check_adapter_vocab_sizes(models: list, lora_adapters: list) -> None:
        """Fail early when an adapter was trained on a larger (extended) vocabulary.

        mergekit loads each adapter into its unmodified base model, so an
        adapter whose embeddings were resized for new tokens cannot be applied
        and otherwise fails deep inside mergekit with a tensor size mismatch.
        """
        try:
            from transformers import AutoConfig
            from .peft_merger import _adapter_vocab_size
        except ImportError:
            return
        for model, adapter in zip(models, lora_adapters):
            if not adapter or not Path(str(adapter)).exists():
                continue
            adapter_vocab = _adapter_vocab_size(str(adapter), None)
            if adapter_vocab is None:
                continue
            try:
                base_vocab = AutoConfig.from_pretrained(model).vocab_size
            except Exception:
                continue
            if adapter_vocab > base_vocab:
                raise ValueError(
                    f"LoRA adapter '{adapter}' was trained with a vocabulary of {adapter_vocab} "
                    f"tokens but base model '{model}' has {base_vocab}. mergekit cannot apply "
                    "an adapter trained on an extended vocabulary to the original base. Merge the "
                    "adapter first with PEFTMerger.merge_lora(), which resizes the base embeddings, "
                    "or extend the base model's embeddings before using mergekit."
                )

    def merge(
        self,
        models: list[str],
        output_path: str,
        method: str = "linear",
        base_model: Optional[str] = None,
        weights: Optional[list[float]] = None,
        density: Optional[float] = None,
        epsilon: Optional[float] = None,
        t: Optional[float] = None,
        dtype: str = "bfloat16",
        global_params: Optional[Dict[str, Any]] = None,
        lora_adapters: Optional[list[Optional[str]]] = None,
        extra_mergekit_args: Optional[list[str]] = None,
        **kwargs,
    ) -> str:
        """
        Merge models using mergekit.

        Generates a temporary mergekit YAML config, then invokes
        ``mergekit-yaml config.yaml <output_path>`` via subprocess.

        Args:
            models: Local paths or HuggingFace model IDs to merge. If lora_adapters provided, these are base models.
            output_path: Directory where the merged model will be saved.
            method: Merge method. Options:
                - "linear": Simple weighted average
                - "task_arithmetic": Basic task vector merging
                - "ram": Reinforced Agent Merging (for RL tasks)
            base_model: Base model (required for all methods except linear, which ignores it).
            weights: Per-model weights.
            density: Unused by the supported methods (kept for API compatibility).
            epsilon: Unused by the supported methods (kept for API compatibility, except
                RAM's global_params, see below).
            t: Unused by the supported methods (kept for API compatibility).
            dtype: Output dtype.
            global_params: Method-specific global parameters:
                - RAM: {"epsilon": 1e-5} - threshold for unchanged parameters
            lora_adapters: Optional list of LoRA adapter paths to merge. Must match length of models.
            extra_mergekit_args: Additional CLI args passed to mergekit-yaml.

        Returns:
            Absolute path to merged model directory.

        Raises:
            ImportError: If mergekit is not installed.
            RuntimeError: If mergekit-yaml subprocess exits non-zero.

        Examples:
            # Multilingual LoRA merge via task arithmetic
            >>> merger.merge(
            ...     models=["base_model", "base_model", "base_model"],
            ...     lora_adapters=["lora_en", "lora_hi", "lora_zh"],
            ...     method="task_arithmetic",
            ...     base_model="base_model",
            ...     weights=[0.33, 0.33, 0.34],
            ...     output_path="./multilingual_merged"
            ... )

            # RL agents merge with RAM
            >>> merger.merge(
            ...     models=["base"] * 3,
            ...     lora_adapters=["rl_task1", "rl_task2", "rl_task3"],
            ...     method="ram",
            ...     base_model="base",
            ...     global_params={"epsilon": 1e-5},
            ...     output_path="./rl_merged"
            ... )
        """
        _require_mergekit()

        self.validate_models(models)

        if lora_adapters:
            self._check_adapter_vocab_sizes(models, lora_adapters)

        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        yaml_str = self.generate_yaml(
            models=models,
            method=method,
            base_model=base_model,
            weights=weights,
            density=density,
            epsilon=epsilon,
            t=t,
            dtype=dtype,
            global_params=global_params,
            lora_adapters=lora_adapters,
        )

        yaml_str = self._with_tokenizer_source(yaml_str, models, base_model)

        logger.info("Generated mergekit YAML config:\n%s", yaml_str)

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".yaml",
            delete=False,
            prefix="aligntune_merge_",
        ) as tmp:
            tmp.write(yaml_str)
            config_path = tmp.name

        try:
            cmd = ["mergekit-yaml", config_path, str(output_path)]
            if extra_mergekit_args:
                cmd.extend(extra_mergekit_args)
            if lora_adapters and any(lora_adapters) and not any(a.startswith("--lora-merge-cache") for a in cmd):
                # mergekit needs a cache dir to merge LoRA adapters into the models
                cmd.extend(["--lora-merge-cache", str(output_path / ".lora_merge_cache")])

            logger.info("Running: %s", " ".join(cmd))
            result = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
            )

            if result.stdout:
                logger.info("mergekit stdout:\n%s", result.stdout)
            if result.stderr:
                logger.warning("mergekit stderr:\n%s", result.stderr)

            if result.returncode != 0:
                raise RuntimeError(
                    f"mergekit-yaml exited with code {result.returncode}.\n"
                    f"stderr: {result.stderr}"
                )
        finally:
            try:
                os.unlink(config_path)
            except OSError:
                pass

        restore_chat_template(base_model or models[0], output_path)
        restore_processor_files([m for m in [base_model, *models] if m], output_path)

        logger.info("Merge complete. Output: %s", output_path)
        return str(output_path.resolve())

    def merge_from_yaml(
        self,
        yaml_path: str,
        output_path: str,
        extra_mergekit_args: Optional[list[str]] = None,
    ) -> str:
        """
        Merge models using an existing mergekit YAML config file.

        This enables advanced features not supported by the basic API:
        - Weight gradients: weight: [0.3, 0.5, 0.7, 0.9, 1.0]
        - Filters: filter-specific parameters for mlp, self_attn, etc.
        - Layer ranges: layer_range: [0, 40]

        Only methods in SUPPORTED_METHODS are accepted; the YAML's
        `merge_method` is validated before mergekit is invoked.

        Args:
            yaml_path: Path to mergekit YAML config file.
            output_path: Directory where the merged model will be saved.
            extra_mergekit_args: Additional CLI args passed to mergekit-yaml.

        Returns:
            Absolute path to merged model directory.

        Raises:
            ImportError: If mergekit is not installed.
            FileNotFoundError: If YAML config file not found.
            RuntimeError: If mergekit-yaml subprocess exits non-zero.

        Example:
            >>> merger = MergekitMerger()
            >>> merger.merge_from_yaml(
            ...     yaml_path="./my_advanced_merge.yaml",
            ...     output_path="./merged_model"
            ... )
        """
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"YAML config not found: {yaml_path}")

        # Read and log the config
        with open(yaml_path, 'r') as f:
            yaml_content = f.read()

        parsed_config = yaml.safe_load(yaml_content) or {}
        yaml_method = parsed_config.get("merge_method")
        if yaml_method is not None and yaml_method not in SUPPORTED_METHODS:
            raise ValueError(
                f"Merge method '{yaml_method}' (from {yaml_path}) is not supported. "
                f"Supported: {SUPPORTED_METHODS}"
            )

        _require_mergekit()

        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info("Using mergekit YAML config:\n%s", yaml_content)

        cmd = ["mergekit-yaml", str(yaml_path), str(output_path)]
        if extra_mergekit_args:
            cmd.extend(extra_mergekit_args)

        logger.info("Running: %s", " ".join(cmd))
        result = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
        )

        if result.stdout:
            logger.info("mergekit stdout:\n%s", result.stdout)
        if result.stderr:
            logger.warning("mergekit stderr:\n%s", result.stderr)

        if result.returncode != 0:
            raise RuntimeError(
                f"mergekit-yaml exited with code {result.returncode}.\n"
                f"stderr: {result.stderr}"
            )

        sources = _models_named_in(yaml_content)
        if sources:
            restore_chat_template(sources[0], output_path)
            restore_processor_files(sources, output_path)

        logger.info("Merge complete. Output: %s", output_path)
        return str(output_path.resolve())
