# Third-Party Licenses

AlignTune's own code is distributed under the MIT License (see [LICENSE](LICENSE)).
The published `aligntune` wheel bundles third-party packages under their own
licenses, so its PEP 639 license expression is
`MIT AND Apache-2.0 AND LGPL-3.0-only`. License map:

| Path | License | Notes |
|---|---|---|
| `src/aligntune/` | MIT | AlignTune's own code, except the directory below |
| `src/aligntune/backends/native/ppo/` | Apache-2.0 | PPO trainer files copied from TRL 1.7.1 (see section 3) |
| `third_party/mergekit/` | LGPL-3.0 | vendored with two compatibility patches (see its PATCH_NOTES) |
| `third_party/tokenizer-extension/` | Apache-2.0 | vendored |
| `src/aligntune/third_party/dory2/` | Apache-2.0 | Dory2 model code from NVIDIA NeMo Automodel, patched (see section 3b) |
| Unsloth (`aligntune[unsloth]`, not bundled) | see section 4 | optional; installed separately by the user |
| CuratorKIT (installed as a dependency, not bundled) | Lexsi Labs Source Available License v1.1 | required; noncommercial |

AlignTune does not ship any GPL or AGPL code: none is in this repository, the
sdist or the wheel, and `scripts/check_licences.py` fails CI if any appears. It
vendors two third-party projects directly, contains a few source files copied
from TRL, and depends on several others at install/runtime. Each remains under
its own license; the ones with non-permissive or otherwise notable terms are
detailed below.

---

## 1. mergekit (vendored, patched)

- **Upstream:** https://github.com/arcee-ai/mergekit
- **License:** GNU Lesser General Public License v3.0 (LGPL-3.0) — see
  `third_party/mergekit/LICENSE` for the full text.
- **Vendored at:** `third_party/mergekit/`, built into the same wheel as
  `aligntune` (see `setup.py`'s package discovery and the console-script
  entries in `pyproject.toml`).
- **Modifications:** two small compatibility patches (a `Task` pydantic-schema
  fix and an `Any`-typing workaround for `PretrainedConfig`) for pydantic
  2.11+/transformers 5.x, documented in `third_party/mergekit/PATCH_NOTES.md`.
  Re-verify these patches against upstream before bumping the vendored
  version.
- mergekit's own `CLA.md` and `CONTRIBUTING.md` (upstream's, not AlignTune's)
  ship alongside it under `third_party/mergekit/`.

Because mergekit is compiled into the AlignTune wheel rather than kept as a
separate installed distribution, the combined distribution includes LGPL-3.0
code alongside AlignTune's own MIT-licensed code. LGPL-3.0 permits this as long as
the LGPL-covered portion remains available under its own license (satisfied
here — the vendored copy keeps its own `LICENSE`) and users retain the ability
to obtain, inspect, and relink a modified version of the LGPL component.

---

## 2. tokenizer-extension (vendored, verbatim)

- **Upstream:** https://github.com/taidopurason/tokenizer-extension
- **License:** Apache-2.0 — see `third_party/tokenizer-extension/LICENSE` for
  the full text.
- **Vendored at:** `third_party/tokenizer-extension/`, built into the same
  wheel as `aligntune` (see `setup.py`'s package discovery). Imported as
  `tokenizer_extension`.
- **Modifications:** none — vendored verbatim (research code from Purason et
  al., 2025, used for Indic/multilingual tokenizer vocabulary extension and
  pruning). Its `data.py` optionally uses `dask`, which stays an optional
  dependency (matching upstream); nothing in AlignTune imports that module.

Apache-2.0 permits redistribution inside the AlignTune wheel; the vendored
copy keeps its own `LICENSE`.

---

## 3. TRL: PPO trainer (source files copied into `src/aligntune/`)

- **Upstream:** TRL (Transformer Reinforcement Learning), The HuggingFace Team —
  https://github.com/huggingface/trl
- **Version copied:** 1.7.1 (tag `v1.7.1`).
- **License:** Apache License 2.0 — full text at
  `src/aligntune/backends/native/ppo/LICENSE` (TRL's own `LICENSE` file at that
  tag), listed in `license-files` in `pyproject.toml` so it ships in the built
  distribution. TRL has no `NOTICE` file at that tag.
- **Location:** `src/aligntune/backends/native/ppo/`. These files remain under
  Apache-2.0; AlignTune's MIT license does not replace it for them.

  | File here | Original path in TRL 1.7.1 |
  |---|---|
  | `ppo_trainer.py` | `trl/experimental/ppo/ppo_trainer.py` |
  | `ppo_config.py` | `trl/experimental/ppo/ppo_config.py` |
  | `__init__.py` | `trl/experimental/ppo/__init__.py` |
  | `utils.py` | `selective_log_softmax` from `trl/trainer/utils.py`; `first_true_indices` and `get_reward` from `trl/experimental/utils.py` |

- **Modifications:** `ppo_config.py` differs from the original in its import
  lines only. `ppo_trainer.py` has changed imports and three behaviour
  changes, listed in its file header: a positive `max_steps` bounds the number
  of updates; `generate()` returns the model's raw logits over the sampling
  temperature instead of the scores left after generation's logits processors;
  and generation sets `repetition_penalty` explicitly. `__init__.py` drops the
  exports of the value-head module, which is not copied; `utils.py` gathers
  three functions, bodies unchanged, with the imports they need. Each file
  keeps TRL's copyright and license header and carries a note saying where it
  came from and what was changed.
- **Why copied:** TRL removed `trl.experimental.ppo` in 1.13.0. The rest of TRL
  is still used as an installed dependency (section 5).

---

## 3b. NVIDIA Dory2 model code (source files copied into `src/aligntune/third_party/dory2/`)

- **Upstream:** NVIDIA NeMo Automodel — https://github.com/NVIDIA-NeMo/Automodel
  (`nemo_automodel/components/models/dory2/`), commit `81f606b9`.
- **License:** Apache License 2.0 — full text at `src/aligntune/third_party/dory2/LICENSE` (Automodel's own `LICENSE`),
  listed in `license-files` in `pyproject.toml`. Every copied file keeps its "Copyright (c) 2026, NVIDIA CORPORATION" header.
  Automodel has no `NOTICE` file for this code.
- **Modifications:** the distributed and Transformer Engine paths are removed and the GDP kernel is chosen per call;
  every change is listed in `src/aligntune/third_party/dory2/PATCH_NOTES.md`. The files stay under Apache-2.0.
- **Not covered:** the Dory2 model weights are a separate work under the OpenMDW-1.1 licence
  (https://openmdw.ai/license/1-1/), not part of this repository or the wheel. Read the terms on the model card before
  you download or redistribute them.
- **Optional kernels:** `flash-linear-attention` (`aligntune[dory2]`, MIT) is installed separately and not bundled.

---

## 4. Unsloth (optional, not bundled)

**unsloth** and **unsloth_zoo**: https://github.com/unslothai/unsloth, https://github.com/unslothai/unsloth-zoo
Used only by the optional Unsloth backend. AlignTune does not ship any
Unsloth code: it is not in this repository, the sdist or the wheel (a CI
check, `scripts/check_licences.py`, fails if any GPL/AGPL file appears).
You install it yourself, after the `aligntune[unsloth]` extra, with
`pip install --no-deps unsloth==2026.11.13 unsloth_zoo==2026.11.13`
(`--no-deps` because Unsloth's declared pins cap transformers below the
version AlignTune requires). As upstream declares it for 2026.11.13:
`unsloth`'s package metadata says Apache-2.0, but most of its source files
carry `AGPL-3.0-only` headers; `unsloth_zoo`'s metadata says
LGPL-3.0-or-later, and most of its source files carry AGPL-3.0 headers.
Those terms apply to your installed copy, not to AlignTune. AlignTune's
only runtime change to it is a small fix written from scratch in
`src/aligntune/backends/unsloth/patches.py`, applied only on the tested
release.

---

## 5. Runtime dependencies (not vendored)

These are installed via `pip`/`uv` as separate distributions, not copied into
this repository. Most (transformers, trl, peft, accelerate, torch, datasets,
bitsandbytes, torchao, etc.) are under standard permissive licenses
(Apache-2.0, BSD, or MIT) and are not called out individually — see
`pyproject.toml` / `requirements.txt` for the full list. The following carry
terms worth knowing about specifically:

- **CuratorKIT** — [Lexsi Labs Source Available License (LSAL) v1.1](https://github.com/Lexsi-Labs/CuratorKIT/blob/main/LICENSE.md)
  — https://github.com/Lexsi-Labs/CuratorKIT
  Required dependency (`curatorkit[connectors]`, see `pyproject.toml`) for
  AlignTune's data-loading/curation pipeline; `aligntune[curation]` adds its
  remaining connectors. Same
  noncommercial-without-a-separate-license terms (Section 2 of CuratorKIT's own
  `LICENSE.md`). It is **not** bundled in the wheel, but `pip install aligntune`
  installs it. AlignTune's own
  code is MIT; installing CuratorKIT means accepting its noncommercial terms
  for that component. It is listed here because it materially changes what
  the curation pipeline may be used for.

See each project's repository for full license text. This file covers
license terms only and is not legal advice; contact **support@lexsi.ai** with
questions about combining AlignTune with any of the above in a commercial
product.
