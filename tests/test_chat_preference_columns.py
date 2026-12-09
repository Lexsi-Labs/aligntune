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
