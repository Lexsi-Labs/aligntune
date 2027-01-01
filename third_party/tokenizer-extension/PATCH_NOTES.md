# Vendoring notes — tokenizer-extension

- **Upstream:** https://github.com/taidopurason/tokenizer-extension
- **License:** Apache-2.0 (see `LICENSE`)
- **Why vendored:** upstream is not published on PyPI, so depending on it via
  `git+https://…` made `aligntune` impossible to upload to PyPI (PyPI rejects
  direct-URL dependencies). Vendoring it in-tree lets a plain
  `pip install aligntune` work.

## Modifications

The `tokenizer_extension/` package is a copy of upstream `main` with one change:

- `train_vocab_extension.py`: the merge loop stops when no pair is left, and
  returns the tokens it has. Upstream pops an empty heap (`IndexError`) when the
  corpus cannot supply `extension_size` merges.

Only the parts not needed at runtime were left out of this copy:
`experiments/`, `scripts/`, and the example notebook.

## Wiring

`setup.py` adds `tokenizer_extension` (and its `pruning` subpackage) to the
`aligntune` wheel via `package_dir`. Its runtime dependencies
(`transformers`, `tokenizers`, `datasets`, `tqdm`, `requests`, `heapdict`) are
folded into `pyproject.toml`. `dask` is only used by `tokenizer_extension/data.py`,
which nothing in `aligntune` imports, so it stays optional (as upstream has it).
