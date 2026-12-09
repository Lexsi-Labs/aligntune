"""Message-list preference rows keep their messages through curation, so the chat template applies."""

import json

import pytest

from aligntune.data.manager import DataManager

PROMPT = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
YES = [{"role": "assistant", "content": "yes"}]
NO = [{"role": "assistant", "content": "no"}]
CASES = {
    "dpo": {"prompt": PROMPT, "chosen": YES, "rejected": NO},
}


def load(tmp_path, task, rows, **options):
    path = tmp_path / f"{task}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return DataManager(task_type=task, **options).load_dataset(str(path))["train"]


def turns(messages):
    return [(turn["role"], turn["content"]) for turn in messages]


def rows_of(case, count=8, **extra):
    """Distinct rows, so a mix-up between rows would show."""
    out = []
    for i in range(count):
        row = json.loads(json.dumps(case))
        row["prompt"][1]["content"] = f"hi {i}"
        out.append({**row, **{key: value(i) for key, value in extra.items()}})
    return out


@pytest.mark.parametrize("keep_columns", [False, True])
@pytest.mark.parametrize("task", sorted(CASES))
def test_message_lists_survive_curation(tmp_path, task, keep_columns):
    rows = rows_of(CASES[task])
    data = load(tmp_path, task, rows, keep_columns=keep_columns)
    assert len(data) == len(rows)
    for got, sent in zip(data, rows):
        for column in set(sent) & {"prompt", "chosen", "rejected", "completion"}:
            assert turns(got[column]) == turns(sent[column]), column


@pytest.mark.parametrize("keep_columns", [False, True])
def test_integer_ids_from_zero(tmp_path, keep_columns):
    data = load(tmp_path, "dpo", rows_of(CASES["dpo"], id=lambda i: i), keep_columns=keep_columns)
    assert [row["prompt"][1]["content"] for row in data] == [f"hi {i}" for i in range(8)]


def test_prompt_repeated_inside_the_replies_is_not_trained_twice(tmp_path):
    row = {"prompt": PROMPT, "chosen": PROMPT + YES, "rejected": PROMPT + NO}
    got = load(tmp_path, "dpo", [row])[0]
    assert turns(got["prompt"]) == turns(PROMPT)
    assert turns(got["chosen"]) == turns(YES) and turns(got["rejected"]) == turns(NO)


@pytest.mark.parametrize("keep_columns", [False])
def test_list_prompt_with_text_replies_stays_text(tmp_path, keep_columns):
    got = load(tmp_path, "dpo", [{"prompt": PROMPT, "chosen": "yes", "rejected": "no"}], keep_columns=keep_columns)[0]
    assert isinstance(got["prompt"], str) and (got["chosen"], got["rejected"]) == ("yes", "no")


def test_plain_text_preference_rows_stay_text(tmp_path):
    got = load(tmp_path, "dpo", [{"prompt": "hi", "chosen": "yes", "rejected": "no"}])[0]
    assert (got["prompt"], got["chosen"], got["rejected"]) == ("hi", "yes", "no")


def test_blank_prompt_in_a_later_row_comes_from_the_shared_turns(tmp_path):
    full = {"prompt": PROMPT, "chosen": PROMPT + YES, "rejected": PROMPT + NO}
    data = load(tmp_path, "dpo", [full, {**full, "prompt": []}])
    assert [turns(row["prompt"]) for row in data] == [turns(PROMPT)] * 2


def test_one_irregular_row_keeps_the_whole_dataset_as_text(tmp_path):
    full = {"prompt": PROMPT, "chosen": YES, "rejected": NO}
    data = load(tmp_path, "dpo", [full, full, {**full, "rejected": None}])
    assert len(data) and all(isinstance(row["prompt"], str) and isinstance(row["chosen"], str) for row in data)


def test_user_ids_come_back_unchanged(tmp_path):
    rows = rows_of(CASES["dpo"], id=lambda i: 101 + i)
    data = load(tmp_path, "dpo", rows, keep_columns=True)
    assert [str(row["id"]) for row in data] == [str(row["id"]) for row in rows]


# --- cases found in review: when message lists must NOT be handed on, and ids --------------------------

def test_column_mapping_onto_the_preference_columns_is_followed(tmp_path):
    rows = [{**row, "q": f"Q{i}", "better": f"BETTER{i}", "worse": f"W{i}"} for i, row in enumerate(rows_of(CASES["dpo"]))]
    mapping = {"q": "prompt", "better": "chosen", "worse": "rejected"}
    data = load(tmp_path, "dpo", rows, column_mapping=mapping)
    assert [(r["prompt"], r["chosen"], r["rejected"]) for r in data][:2] == [
        ("Q0", "BETTER0", "W0"), ("Q1", "BETTER1", "W1")]


def test_text_cleaning_still_applies_to_message_lists(tmp_path):
    rows = rows_of(CASES["dpo"])
    for row in rows:
        row["prompt"][1]["content"] = "hi    there"
    data = load(tmp_path, "dpo", rows, curator_clean=True)
    assert all(isinstance(r["prompt"], str) and "    " not in r["prompt"] for r in data)


@pytest.mark.parametrize("keep_columns", [False, True])
def test_a_zero_id_keeps_its_value(tmp_path, keep_columns):
    rows = rows_of(CASES["dpo"], count=3, id=lambda i: [5, 0, 9][i])
    data = load(tmp_path, "dpo", rows, keep_columns=keep_columns)
    assert [(str(r["id"]), r["prompt"][1]["content"]) for r in data] == [("5", "hi 0"), ("0", "hi 1"), ("9", "hi 2")]


def test_every_split_gets_the_same_format(tmp_path):
    rows = rows_of(CASES["dpo"], count=20)
    rows[3]["rejected"] = None  # one row that is not a message list, wherever the split puts it
    manager = DataManager(task_type="dpo", val_split_ratio=0.3)
    path = tmp_path / "dpo.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    splits = manager.load_dataset(str(path))
    kinds = {type(r["prompt"]).__name__ for name in splits for r in splits[name]}
    assert len(kinds) == 1


def test_a_null_content_turn_keeps_the_text_path(tmp_path):
    from datasets import Dataset

    rows = rows_of(CASES["dpo"], count=4)
    rows[1]["chosen"] = [{"role": "assistant", "content": None}]
    data = DataManager(task_type="dpo").load_dataset(Dataset.from_list(rows))["train"]
    assert all(isinstance(r["prompt"], str) for r in data)
