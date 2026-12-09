# FAQ

**Which backend should I use, TRL or Unsloth?**
Unsloth gives faster training and lower memory use on supported model/GPU
combinations; TRL is the more general, broadly compatible backend. The default,
`backend="auto"`, uses Unsloth where it can train the run and TRL otherwise. See
[Backend Selection](../getting-started/backend-selection.md) and the
[Backend Comparison](../backends/comparison.md) for the full trade-offs.

**Does AlignTune work with my model?**
Check the [Unsloth Compatibility](../unsloth_compatibility.md) page and the
[Backend Support Matrix](../compatibility/backend-matrix.md) for known-good
and known-broken combinations.

**What algorithms are supported?**
12 RL algorithms (DPO, PPO, GRPO, GSPO, DAPO, PACE, ORPO, SPIN, and more), plus SFT and distillation,
all documented in the [Algorithm Zoo](../algorithms/overview.md).

**Where do I report a bug or ask a usage question?**
See [Support](https://github.com/Lexsi-Labs/aligntune/blob/main/SUPPORT.md) ,
GitHub Discussions for questions, GitHub Issues for bugs, Discord for chat.

**How do I get help with training that isn't converging or is erroring out?**
Start with [Troubleshooting](../user-guide/troubleshooting.md); it covers the
most common SFT/RL failure modes before you need to open an issue.

**How do I cite AlignTune?**
See the [Cite](../index.md#cite) section on the home page, or the
[`CITATION.cff`](https://github.com/Lexsi-Labs/aligntune/blob/main/CITATION.cff)
file at the repository root.

**Is AlignTune free to use?**
AlignTune's own code is released under the MIT License — a permissive,
OSI-approved license allowing use, modification, and distribution, including
commercially. Vendored components under `third_party/` (e.g. mergekit,
LGPL-3.0) carry their own licenses, whose terms continue to apply to those
components. Unsloth is not shipped; if you install it for the `unsloth`
backend, its own licence terms (largely AGPL-3.0) apply to that copy. See
[THIRD_PARTY_LICENSES.md](https://github.com/Lexsi-Labs/aligntune/blob/main/THIRD_PARTY_LICENSES.md).
