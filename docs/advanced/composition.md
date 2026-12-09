# Production Compositions

`core/composition/` (`Composition`, `Stage`, `CompositionLoader`, `CompositionRunner`) defines multi-stage pipelines such as `SFT → MoA → ES → DPO → audit` in YAML and walks through them in order, passing each stage's checkpoint directory to the stage that names it in `init_from`.

!!! warning "The runner does not train yet"
    In this release `CompositionRunner` only handles the pipeline bookkeeping: it loads each stage config, applies `target_params`, resolves `init_from`, creates the stage output folder and records a checkpoint path. The steps that would create a trainer, run it and save a checkpoint are placeholders (`_create_trainer` returns `None`, `_run_trainer` returns fixed numbers, `_save_checkpoint` only creates an empty `checkpoint/` folder). `aligntune compose run` therefore reports every stage as successful without training anything, and the metrics it shows (`final_loss` 0.5, 1000 steps) are not real. To train each stage, run its config with the normal trainer entry points.

## Composition Files

A composition is a YAML file listing ordered stages, each pointing at a normal training config and optionally overriding parameters. The example below uses recipe configs that ship in this repo, a base SFT run, then a Mixture-of-Adapters (MoA) stage that names it in `init_from`, then an Evolution-Strategies (ES) stage that names the MoA stage:

```yaml
name: "sft_moa_es"
description: "SFT -> MoA -> ES pipeline using real repo recipe configs"

stages:
  - name: "sft"
    algo: "sft"
    config_path: "recipes/configs/sft/llama3_2_3b_rbi_compliance.yaml"

  - name: "moa"
    algo: "sft"
    config_path: "recipes/configs/sft/llama3_moa_4experts.yaml"
    init_from: "sft"
    target_params:
      train:
        epochs: 2
        learning_rate: 1e-4

  - name: "es"
    algo: "es"
    config_path: "recipes/configs/es/moa_router_tune.yaml"
    init_from: "moa"
```

`init_from` names an earlier stage whose checkpoint the current stage starts from; `target_params` overrides specific fields of that stage's config without duplicating the whole file. A stage without `init_from` starts from the checkpoint of the stage right before it. A relative `config_path` is resolved against the parent folder of the output directory, not the current directory, so use absolute paths (or run with an output directory whose parent is the repo root, for example `--output-dir ./out`). With the default output directory (`./output/<name>`), the relative paths above are not found.

!!! note
    The two bundled templates in `recipes/configs/compositions/`, `full_stack.yaml` and
    `minimal_stack.yaml`, describe a longer `SFT → MoA → ES → DPO → audit` pipeline, but several of the
    per-stage `config_path` entries they reference (`recipes/configs/sft/llama3_supervised.yaml`,
    `recipes/configs/sft/llama3_audit.yaml` and the files under `recipes/configs/rl/`) do not
    exist in this repo, and there is no `recipes/configs/rl/` directory. Treat those two files
    as structural templates to copy and adapt with your own config paths, not as files to run as they are.

## Running Compositions

```bash
# Run a composition pipeline
aligntune compose run recipes/configs/compositions/full_stack.yaml

# Continue past a failed stage; pin device and log level
aligntune compose run recipes/configs/compositions/full_stack.yaml --device cuda --skip-failed --log-level DEBUG

# List available composition templates
aligntune compose list

# Inspect a composition's stages without running it
aligntune compose inspect recipes/configs/compositions/full_stack.yaml
```

See the [CLI Commands reference](../cli/commands.md#composition-commands) for full options.

## See Also

- [Advanced Adapters](adapters.md): MoA/Text2LoRA stages a composition can chain
- [Model Merging](merging.md)
- [CLI Commands: compose](../cli/commands.md#composition-commands)
