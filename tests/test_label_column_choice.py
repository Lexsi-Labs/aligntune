"""The label column does not depend on the process's hash seed.

CuratorKIT picks the label from several candidate names (label, rating, score, ...) in set order, which changes
with PYTHONHASHSEED, so a KTO dataset with a boolean ``label`` and a numeric ``rating`` used the rating as its
label in some runs. AlignTune keeps the first candidate in a fixed order and hides the rest from detection.
Each seed runs in its own process because the set order is fixed per process.

Author: Pratinav Seth (Lexsi Labs, AI Safety).
"""
import json
import os
import subprocess
import sys
import textwrap

import pytest

from aligntune.data.manager import _hide_extra_label_columns, _unhide_metadata

ROWS = [
    {"prompt": f"Question {i}?", "completion": f"Answer {i}.", "label": bool(i % 2), "rating": 5 - i % 5}
    for i in range(8)
]

SCRIPT = textwrap.dedent("""
    import json, sys
    from aligntune.data.manager import DataManager
    from aligntune.data.schemas import TaskType
    out = DataManager(task_type=TaskType.KTO).load_dataset(sys.argv[1])
    train = out["train"] if isinstance(out, dict) else out
    print("LABELS" + json.dumps({"labels": [bool(x) for x in train["label"]], "values": sorted(set(map(str, train["label"])))}))
""")


@pytest.mark.parametrize("seed", ["0", "2", "5"])  # seeds that picked `rating` before the fix
def test_exact_label_column_wins_under_every_hash_seed(tmp_path, seed):
    data = tmp_path / "kto.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    env = {**os.environ, "PYTHONHASHSEED": seed, "HF_HUB_OFFLINE": "1"}
    res = subprocess.run([sys.executable, "-c", SCRIPT, str(data)], capture_output=True, text=True, env=env,
                         timeout=300)
    line = next((ln for ln in res.stdout.splitlines() if ln.startswith("LABELS")), None)
    assert line is not None, res.stderr[-2000:]
    got = json.loads(line[len("LABELS"):])
    assert set(got["values"]) <= {"True", "False", "1.0", "0.0", "1", "0"}, got["values"]  # never a rating value
    assert sorted(got["labels"]) == sorted(r["label"] for r in ROWS)


def test_hidden_candidates_are_fixed_and_never_hide_a_mapped_column():
    cols = ["prompt", "label", "rating", "score"]
    assert _hide_extra_label_columns(cols, {}) == {
        "rating": "_aligntune_hidden_rating", "score": "_aligntune_hidden_score"}
    # with no column named `label`, the first candidate in the fixed order stays: score before rating
    assert _hide_extra_label_columns(["prompt", "rating", "score"], {}) == {"rating": "_aligntune_hidden_rating"}
    # a single candidate, or a user mapping onto `label`, changes nothing
    assert _hide_extra_label_columns(["prompt", "rating"], {}) == {}
    assert _hide_extra_label_columns(cols, {"good": "label"}) == {"good": "label"}
    # a candidate the user already mapped is theirs and is not hidden
    assert _hide_extra_label_columns(cols, {"rating": "reward"}) == {
        "rating": "reward", "score": "_aligntune_hidden_score"}


def test_hidden_columns_come_back_under_their_own_names():
    assert _unhide_metadata({"_aligntune_hidden_rating": 4, "source": "x"}) == {"rating": 4, "source": "x"}
