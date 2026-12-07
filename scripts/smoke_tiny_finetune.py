#!/usr/bin/env python
"""Tiny-sample sanity check: fine-tune on ~25 random rows, then check the answers are not gibberish.

It draws N random rows (default 24) of a small public instruction dataset, trains a LoRA
adapter on them for a few steps with AlignTune, generates greedily on a few prompts, and applies
simple automatic checks to every answer:

  * not empty and has at least one letter or digit;
  * mostly printable characters, mostly ASCII-range words (can be switched off for other languages);
  * not one token repeated (distinct-word ratio, share of the commonest word, no 6-gram loop);
  * the held-out loss is finite and did not blow up compared with the base model.

Exit status 0 when every check passes, 1 otherwise. A summary is written to
``<out_dir>/smoke_summary.json``. It runs on CPU or a GPU and needs only the TRL extra
(``pip install "aligntune[trl]"``).

The backend is never switched silently. ``--backend trl`` (default) trains with TRL.
``--backend unsloth`` requires Unsloth and a CUDA GPU and stops with an error when either is
missing; it does not fall back to TRL. The backend actually used is printed and stored in the summary.

Usage:
    python scripts/smoke_tiny_finetune.py
    python scripts/smoke_tiny_finetune.py --backend unsloth --model unsloth/Qwen2.5-0.5B-Instruct
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_DATASET = "yahma/alpaca-cleaned"
DEFAULT_PROMPTS = [
    "What is the capital of France?",
    "Write one sentence about the ocean.",
    "List three fruits.",
    "Explain in one sentence why the sky is blue.",
]

_WORD = re.compile(r"[^\W_]+(?:['-][^\W_]+)*", re.UNICODE)


# --------------------------------------------------------------------------------------
# Output checks (pure functions, unit-tested in tests/test_smoke_tiny_finetune.py)
# --------------------------------------------------------------------------------------
def check_generation(text: str, *, require_ascii: bool = True, min_words_for_repeat_checks: int = 8) -> Dict:
    """Return ``{"ok": bool, "problems": [str], "stats": {...}}`` for one generated answer."""
    problems: List[str] = []
    text = text or ""
    stripped = text.strip()
    words = _WORD.findall(stripped.lower())
    stats = {"chars": len(stripped), "words": len(words)}

    if not stripped:
        return {"ok": False, "problems": ["empty"], "stats": stats}
    if not any(ch.isalnum() for ch in stripped):
        problems.append("no letter or digit")

    printable = sum(1 for ch in stripped if ch.isprintable() or ch in "\n\t")
    stats["printable_share"] = round(printable / len(stripped), 3)
    if stats["printable_share"] < 0.95:
        problems.append(f"only {stats['printable_share']:.0%} printable characters")

    if "�" in stripped:
        problems.append("contains the Unicode replacement character")

    if require_ascii and words:
        ascii_words = sum(1 for w in words if w.isascii())
        stats["ascii_word_share"] = round(ascii_words / len(words), 3)
        if stats["ascii_word_share"] < 0.8:
            problems.append(f"only {stats['ascii_word_share']:.0%} of words are ASCII")

    if len(words) >= min_words_for_repeat_checks:
        counts = Counter(words)
        top_word, top_count = counts.most_common(1)[0]
        stats["distinct_word_ratio"] = round(len(counts) / len(words), 3)
        stats["top_word_share"] = round(top_count / len(words), 3)
        if stats["top_word_share"] > 0.5:
            problems.append(f"one word ({top_word!r}) is {stats['top_word_share']:.0%} of the answer")
        if stats["distinct_word_ratio"] < 0.3:
            problems.append(f"only {stats['distinct_word_ratio']:.0%} of the words are distinct")
        grams = [tuple(words[i:i + 6]) for i in range(len(words) - 5)]
        if grams:
            gram_counts = Counter(grams)
            repeated = max(gram_counts.values())
            stats["max_6gram_repeats"] = repeated
            if repeated >= 4:
                problems.append(f"a 6-word phrase repeats {repeated} times")
    elif words and len(set(words)) == 1 and len(words) >= 4:
        problems.append(f"one word ({words[0]!r}) repeated")

    # A long run of one character ("!!!!!!!!!!!!!!!"); Markdown rules and dot leaders are fine.
    runs = [m.group(0) for m in re.finditer(r"(.)\1*", stripped, flags=re.DOTALL) if m.group(0)[0] not in "-=_*#. \n"]
    run = max((len(r) for r in runs), default=0)
    stats["longest_char_run"] = run
    if run >= 15:
        problems.append(f"a character repeats {run} times in a row")

    return {"ok": not problems, "problems": problems, "stats": stats}


def evaluate_answers(answers: List[str], *, max_broken_share: float = 0.25, require_ascii: bool = True) -> Dict:
    """Check every answer; the run passes when at most ``max_broken_share`` of them fail."""
    results = [check_generation(a, require_ascii=require_ascii) for a in answers]
    broken = [r for r in results if not r["ok"]]
    share = len(broken) / len(results) if results else 1.0
    return {"results": results, "broken": len(broken), "total": len(results),
            "broken_share": share, "ok": bool(results) and share <= max_broken_share}


# --------------------------------------------------------------------------------------
# Data and model steps
# --------------------------------------------------------------------------------------
def pick_random_rows(dataset: str, n: int, seed: int, pool: int = 2000) -> List[dict]:
    """Return ``n`` random rows of ``dataset`` as ``{"messages": [...]}`` chat rows."""
    from datasets import load_dataset

    raw = load_dataset(dataset, split=f"train[:{pool}]").shuffle(seed=seed).select(range(n))
    rows = []
    for r in raw:
        if "messages" in r:
            rows.append({"messages": r["messages"]})
        else:
            question = r["instruction"] + ("\n\n" + r["input"] if r.get("input") else "")
            rows.append({"messages": [{"role": "user", "content": question},
                                      {"role": "assistant", "content": r["output"]}]})
    return rows


def mean_loss(model, tokenizer, rows: List[dict], max_len: int = 192) -> float:
    import torch

    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for r in rows:
            ids = tokenizer.apply_chat_template(r["messages"], tokenize=True, return_dict=True,
                                                return_tensors="pt")["input_ids"][:, :max_len].to(model.device)
            n = ids.shape[1] - 1
            if n > 0:
                total += model(input_ids=ids, labels=ids).loss.item() * n
                count += n
    return total / max(count, 1)


def generate_answers(model, tokenizer, prompts: List[str], max_new_tokens: int) -> List[str]:
    import torch

    model.eval()
    answers = []
    for prompt in prompts:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                            add_generation_prompt=True, return_dict=True,
                                            return_tensors="pt")["input_ids"].to(model.device)
        with torch.no_grad():
            out = model.generate(input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        answers.append(tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
    return answers


def run(args: argparse.Namespace) -> Dict:
    os.environ.setdefault("WANDB_DISABLED", "true")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from aligntune.core.backend_factory import create_sft_trainer

    rows = pick_random_rows(args.dataset, args.n_train + args.n_heldout, args.seed)
    train_rows, heldout_rows = rows[:args.n_train], rows[args.n_train:]
    train_file = out_dir / "smoke_train.jsonl"
    train_file.write_text("".join(json.dumps(r) + "\n" for r in train_rows), encoding="utf-8")
    print(f"Picked {len(train_rows)} random training rows and {len(heldout_rows)} held-out rows "
          f"from {args.dataset} (seed {args.seed}).")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)
    loss_before = mean_loss(base, tokenizer, heldout_rows)
    del base
    print(f"Held-out loss before training: {loss_before:.4f}")

    # The backend is passed explicitly and is never replaced silently: asking for "unsloth"
    # without Unsloth or a CUDA GPU raises here instead of training with TRL.
    trainer = create_sft_trainer(
        model_name=args.model,
        dataset_name=str(train_file),
        backend=args.backend,
        chat_template=None,
        output_dir=str(out_dir / "run"),
        max_steps=args.steps,
        batch_size=4,
        learning_rate=2e-4,
        max_seq_length=256,
        use_peft=True,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        precision="fp32" if device == "cpu" else "bf16",
        use_gradient_checkpointing=False,
        logging_steps=max(args.steps // 4, 1),
        save_strategy="no",
        eval_strategy="no",
        disable_tqdm=True,
        seed=args.seed,
        sample_check={"enabled": False},  # this script checks the answers itself, below
    )
    backend_used = type(trainer).__module__
    print(f"Backend requested: {args.backend}. Trainer built: {type(trainer).__name__} ({backend_used}).")
    started = time.time()
    result = trainer.train()
    seconds = time.time() - started
    log = [h for h in trainer.trainer.state.log_history if "loss" in h] if hasattr(trainer, "trainer") else []
    print(f"Trained {result.get('steps', args.steps)} steps in {seconds:.0f} s on {device}.")

    model = trainer.model
    loss_after = mean_loss(model, tokenizer, heldout_rows)
    print(f"Held-out loss after training:  {loss_after:.4f}")

    prompts = DEFAULT_PROMPTS + [r["messages"][0]["content"][:300] for r in heldout_rows[:3]]
    answers = generate_answers(model, tokenizer, prompts, args.max_new_tokens)
    verdict = evaluate_answers(answers, max_broken_share=args.max_broken_share, require_ascii=not args.allow_non_ascii)

    for prompt, answer, res in zip(prompts, answers, verdict["results"]):
        flag = "ok " if res["ok"] else "BAD"
        print(f"[{flag}] {prompt[:60]!r} -> {answer.strip()[:120]!r}" + ("" if res["ok"] else f"  {res['problems']}"))

    loss_ok = math.isfinite(loss_after) and loss_after <= loss_before * 1.10 + 0.05
    summary = {
        "model": args.model, "dataset": args.dataset, "seed": args.seed, "device": device,
        "backend_requested": args.backend, "trainer": type(trainer).__name__, "trainer_module": backend_used,
        "n_train": len(train_rows), "steps": args.steps, "train_seconds": round(seconds, 1),
        "train_loss_first": log[0]["loss"] if log else None, "train_loss_last": log[-1]["loss"] if log else None,
        "heldout_loss_before": loss_before, "heldout_loss_after": loss_after, "heldout_loss_ok": loss_ok,
        "answers": [{"prompt": p, "answer": a, **r} for p, a, r in zip(prompts, answers, verdict["results"])],
        "broken": verdict["broken"], "total": verdict["total"], "answers_ok": verdict["ok"],
        "passed": bool(verdict["ok"] and loss_ok),
    }
    (out_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\n{verdict['broken']}/{verdict['total']} answers flagged; held-out loss "
          f"{loss_before:.3f} -> {loss_after:.3f} ({'ok' if loss_ok else 'WORSE'}). "
          f"RESULT: {'PASS' if summary['passed'] else 'FAIL'}")
    return summary


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dataset", default=DEFAULT_DATASET, help="HF dataset with instruction/input/output or messages columns")
    p.add_argument("--backend", default="trl", choices=["trl", "unsloth"],
                   help="never switched silently: 'unsloth' raises if Unsloth or CUDA is missing")
    p.add_argument("--n-train", type=int, default=24, help="random training rows (20 to 25)")
    p.add_argument("--n-heldout", type=int, default=8)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--max-broken-share", type=float, default=0.25)
    p.add_argument("--allow-non-ascii", action="store_true", help="skip the ASCII-word check (non-English data)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="out_smoke_tiny_finetune")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    summary = run(parse_args(argv))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
