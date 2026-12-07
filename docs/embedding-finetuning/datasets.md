# Embedding dataset loading

`load_embedding_dataset` reuses AlignTune's CSV, JSON, and Hugging Face
loaders, then returns a `datasets.Dataset` with only the columns needed by
Sentence Transformers. It validates every row before training.

```python
from aligntune.data.embedding import load_embedding_dataset

train = load_embedding_dataset(
    "pairs.csv",
    "retrieval",
    column_mapping={"question": "query", "passage": "positive"},
)
```

`column_mapping` maps source names to canonical names. Common aliases are
recognized automatically. Extra source fields are removed so the Sentence
Transformers trainer does not mistake them for model inputs.

| Task | Canonical columns | Label rule |
| --- | --- | --- |
| `retrieval` | `query`, `positive`, optional `negative` | No label |
| `similarity` | `sentence1`, `sentence2`, `score` | Finite numeric score, returned as float |
| `duplicate` | `sentence1`, `sentence2`, `label` | Binary integer 0 or 1 |
| `class_aware` | `text`, `label` | Integer category ID |

Pass a Hugging Face dataset ID in place of a local file. The default split
is `train`; `split`, `config_name`, and loader options such as `cache_dir`
are accepted. Local `.csv`, `.json`, and `.jsonl` files work offline.

To mine one hard negative per retrieval pair, pass a loaded dataset and a
Sentence Transformers model to `mine_embedding_hard_negatives`. It calls
Sentence Transformers' own `mine_hard_negatives` and returns canonical
`query`, `positive`, `negative` columns. If the model defines query and
document prompts, the mining call uses them; explicit `query_prompt` and
`doc_prompt` override those values.
