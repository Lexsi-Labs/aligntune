"""Post-training sample check: generate a few answers and flag the broken ones.

A model, looped models above all, can lose fluency at the depth it is run at while the training
loss still looks fine. When ``train()`` returns on the TRL and Unsloth SFT, DPO and GRPO trainers
(and the trainers built on GRPO), this check draws ``n`` prompts (seeded) from the evaluation split,
generates greedily at the trained loop depth and classifies every answer with
:func:`broken_reason`. The answers and verdicts are written to ``sample_check.jsonl`` in the output
directory and a short table is printed. With ``on_fail="error"`` the run fails (the model is already
saved) when more than ``max_broken_share`` of the answers are broken; with ``"warn"`` it only warns.
Unless ``on_fail`` is set, it is ``"error"`` for looped-model configs (``model.loop`` set, or a
looped architecture) and ``"warn"`` for every other model. Fewer than 8 evaluation prompts are
topped up with training rows (marked ``train``: not held out); with fewer than 8 prompts in all the
check only warns. A prompt too long to leave room for the answer is passed over; under Unsloth the
room ends at the training ``max_seq_length``, which Unsloth sizes its attention masks to. Under
DeepSpeed ZeRO-3 with more than one process it is skipped (a sharded model
cannot generate on one rank), with a log line.

An answer is broken when it is

* empty, or has no letter or digit at all;
* an unspaced token loop: a word of 30+ characters in which a 1-12 letter unit repeats 6+ more
  times (``fofofofofofofo...``);
* 15+ of the same punctuation mark in a row (``,,,,,,,,,,,,,,,``), not counting box-drawing
  characters and Markdown rules (``-``, ``=``, ``_``, ``*``, ``#``, ``|``);
* 20+ words whose distinct-bigram ratio is below 0.35 (the same word pairs over and over).

The rules are English-oriented: the token-loop rule only looks at Latin letters, and a loop in
another script may pass. Two rules keep normal text in other scripts from being flagged: the letter
test accepts any Unicode letter or digit, and there is no "long text without spaces" rule (it would
flag Chinese, Japanese or Thai). No perplexity is used, so word salad that does not repeat passes,
as do unspaced loops of digits and symbols (``11+21+21+21+...``).

Known false positives (answers that are fine for their task but match a rule): NER or other tag
strings (``O O B-PER I-PER O O O ...``) and 0/1 grids (``0 1 0 0 1 0 ...``) repeat word pairs; long
runs of one punctuation mark used on purpose (``...............`` leaders, ``!!!!!!!!!!!!!!!``); and
answers made only of symbols (an arrow, a check mark, emoji, a bare operator), which have no letter
or digit and count as empty. Set ``on_fail="warn"`` or ``enabled=False`` for tasks that answer like
this.

Settings (``sample_check={...}`` on ``create_sft_trainer`` / ``create_rl_trainer``, or
``train.sample_check``): ``enabled`` (True), ``n`` (16), ``max_new_tokens`` (128),
``max_broken_share`` (0.25), ``on_fail`` ("error" or "warn"; None: see above), ``seed`` (the
training seed), ``loop_depth`` (None: the depth in the saved loop card, else the configured one)
and ``batch_size`` (4). ``ALIGNTUNE_SAMPLE_CHECK=0`` in the environment turns the default off (the
test suite does this for its tiny random models); an explicit ``enabled`` setting still wins.

Author: Pratinav Seth (Lexsi Labs, AI Safety).
"""

import json
import logging
import os
import random
import re
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

SAMPLES_FILE = "sample_check.jsonl"
DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "n": 16,
    "max_new_tokens": 128,
    "max_broken_share": 0.25,
    "on_fail": None,  # None: "error" for looped models, "warn" for the rest
    "seed": None,
    "loop_depth": None,
    "batch_size": 4,
}

MIN_SAMPLES = 8  # fewer prompts than this: top up from training rows, then only warn
_TOKEN_LOOP = re.compile(r"([A-Za-z]{1,12})\1{6,}")  # the unit, then 6+ more copies
# 15+ of one mark that is not a letter, digit, space, Markdown rule mark or box-drawing/block character.
_PUNCT_RUN = re.compile(r"([^\w\s\-=_*#|─-▟])\1{14,}")


class SampleCheckFailed(RuntimeError):
    """More of the post-training samples were broken than ``max_broken_share`` allows."""


def broken_reason(text: Optional[str], min_words: int = 20, min_distinct_bigrams: float = 0.35) -> Optional[str]:
    """Why ``text`` is a broken answer ("empty", "token_loop", "punctuation_run", "repeated_bigrams"), or None."""
    t = (text or "").strip()
    if not any(ch.isalnum() for ch in t):
        return "empty"
    words = t.split()
    if any(len(w) >= 30 and _TOKEN_LOOP.search(w) for w in words):
        return "token_loop"
    if _PUNCT_RUN.search(t):
        return "punctuation_run"
    if len(words) >= min_words:
        bigrams = list(zip(words, words[1:]))
        if len(set(bigrams)) / len(bigrams) < min_distinct_bigrams:
            return "repeated_bigrams"
    return None


def is_broken(text: Optional[str]) -> bool:
    return broken_reason(text) is not None


def check_settings(raw: Any, seed: Optional[int] = None) -> Dict[str, Any]:
    """The ``sample_check`` setting with defaults filled in. Raises ValueError on an unknown key or value."""
    if raw is None:
        raw = {}
    elif isinstance(raw, bool):
        raw = {"enabled": raw}
    elif not isinstance(raw, dict):
        raise ValueError(f"sample_check must be a dict or a bool, got {type(raw).__name__}")
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"sample_check: unknown key(s) {sorted(unknown)}; valid keys are {sorted(DEFAULTS)}")
    defaults = dict(DEFAULTS)
    if os.environ.get("ALIGNTUNE_SAMPLE_CHECK") == "0":
        defaults["enabled"] = False  # ponytail: an off switch for test suites; an explicit setting still wins
    settings = {**defaults, **raw}
    if settings["seed"] is None:
        settings["seed"] = 42 if seed is None else seed
    if settings["on_fail"] not in (None, "error", "warn"):
        raise ValueError(f"sample_check.on_fail must be 'error' or 'warn', got {settings['on_fail']!r}")
    if not 0 <= float(settings["max_broken_share"]) <= 1:
        raise ValueError(f"sample_check.max_broken_share must be between 0 and 1, got {settings['max_broken_share']}")
    for key in ("n", "max_new_tokens", "batch_size"):
        if int(settings[key]) < 1:
            raise ValueError(f"sample_check.{key} must be at least 1, got {settings[key]}")
    return settings


def _prompt_text(row: Dict[str, Any], tokenizer: Any, enable_thinking: bool = False,
                 chat_prompts: bool = False) -> Tuple[Optional[str], bool]:
    """The prompt part of one dataset row, and whether the chat template formatted it.

    Read in the order the TRL SFT trainer reads a row: ``messages`` (formatted with the
    chat template, the last assistant turns removed), else ``prompt`` (messages or text),
    else the first half of ``text``. ``chat_prompts``: a plain-text ``prompt`` is a user
    turn through the chat template, as the Unsloth SFT trainer wraps prompt/completion rows.
    """
    messages = row.get("messages")
    prompt = row.get("prompt")
    if not (isinstance(messages, list) and messages) and isinstance(prompt, list):
        messages = prompt
    if not (isinstance(messages, list) and messages) and chat_prompts and isinstance(prompt, str) and prompt.strip():
        messages = [{"role": "user", "content": prompt}]
    if isinstance(messages, list) and messages:
        messages = list(messages)
        while messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "assistant":
            messages.pop()
        if not messages:
            return None, False
        kwargs = {"enable_thinking": enable_thinking, **(row.get("chat_template_kwargs") or {})}
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs), True
        except Exception as e:  # no usable chat template: the last user turn as plain text, said so
            logger.warning(f"Sample check: the chat template failed ({e}); using the plain user turn as the prompt.")
            return str(messages[-1].get("content") or "") or None, False
    if isinstance(prompt, str):
        return (prompt if prompt.strip() else None), False
    text = row.get("text")
    if isinstance(text, str) and text.strip():
        # ponytail: a plain-text row has no prompt/answer split; continue its first half.
        return text[: max(1, len(text) // 2)], False
    return None, False


def _rows(dataset: Any, n: int, seed: int) -> List[Any]:
    """Up to ``4 * n`` rows in a seeded random order (the first rows of a stream)."""
    try:
        if len(dataset) <= 4 * n:
            rows = [dataset[i] for i in range(len(dataset))]
        else:
            rows = [dataset[i] for i in random.Random(seed).sample(range(len(dataset)), 4 * n)]
    except TypeError:  # a stream has no len(): read the first rows
        rows = list(islice(iter(dataset), 16 * n))
    random.Random(seed).shuffle(rows)
    return rows


def pick_prompts(eval_dataset: Any, train_dataset: Any, tokenizer: Any, n: int, seed: int,
                 enable_thinking: bool = False, chat_prompts: bool = False,
                 fits: Optional[Callable[[str], bool]] = None) -> List[Dict[str, str]]:
    """Up to ``n`` prompts drawn at random (seeded) from the evaluation split.

    With fewer than ``MIN_SAMPLES`` there, training rows top them up (``source``: "train").
    ``fits`` passes over prompts the model has no room to answer.
    """
    prompts: List[Dict[str, str]] = []
    for dataset, source in ((eval_dataset, "eval"), (train_dataset, "train")):
        if dataset is None or (source == "train" and len(prompts) >= min(MIN_SAMPLES, n)):
            continue
        for row in _rows(dataset, n, seed):
            if len(prompts) == n:
                break
            text, templated = (_prompt_text(row, tokenizer, enable_thinking, chat_prompts)
                               if isinstance(row, dict) else (None, False))
            if text and (fits is None or fits(text)):
                prompts.append({"prompt": text, "source": source, "templated": templated})
    return prompts


def _window(model: Any, unsloth: bool = False) -> Optional[int]:
    """The longest sequence the model can generate to, or None when it does not say."""
    config = getattr(model, "config", None)
    limits = [getattr(config, "max_position_embeddings", None) or getattr(config, "n_positions", None)]
    if unsloth:
        limits.append(getattr(model, "max_seq_length", None))
    return min((int(v) for v in limits if v), default=None)


def generate_greedy(model: Any, tokenizer: Any, prompts: Sequence[str], max_new_tokens: int,
                    batch_size: int = 4, window: Optional[int] = None) -> List[str]:
    """Greedy, left-padded generation; returns only the new text of each prompt."""
    import torch

    tok = getattr(tokenizer, "tokenizer", tokenizer)  # a processor (Inkling) wraps the text tokenizer
    padding_side = tok.padding_side
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    device = next(model.parameters()).device
    answers: List[str] = []
    try:
        for start in range(0, len(prompts), batch_size):
            batch = list(prompts[start:start + batch_size])
            # A chat-formatted prompt already starts with the template's own special tokens.
            special = not (tok.bos_token and batch[0].startswith(tok.bos_token))
            encoded = tok(batch, return_tensors="pt", padding=True, add_special_tokens=special).to(device)
            limit = window or _window(model)
            room = max_new_tokens if not limit else min(max_new_tokens, limit - encoded["input_ids"].shape[1])
            if room < 1:
                raise ValueError(f"a prompt fills the model's {limit} positions; there is no room to generate")
            with torch.inference_mode():
                output = model.generate(**encoded, max_new_tokens=room, do_sample=False, pad_token_id=pad_id)
            new = output[:, encoded["input_ids"].shape[1]:]
            answers += tok.batch_decode(new, skip_special_tokens=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        tok.padding_side = padding_side
    return answers


def run_sample_check(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[Dict[str, str]],
    output_dir: Any,
    *,
    max_new_tokens: int = 128,
    max_broken_share: float = 0.25,
    loop_depth: Optional[int] = None,
    batch_size: int = 4,
    window: Optional[int] = None,
    generate: Optional[Callable[[Any, Any, List[str], int], List[str]]] = None,
) -> Dict[str, Any]:
    """Generate an answer for each prompt, classify it, write ``sample_check.jsonl`` and print a table.

    ``prompts`` are dicts with ``prompt`` and ``source``. ``loop_depth`` runs a
    looped model at that many passes (restored afterwards). ``generate`` replaces
    :func:`generate_greedy` (called as ``generate(model, tokenizer, texts, max_new_tokens)``).
    Returns the summary; never raises for broken answers (see :func:`check_after_training`).
    """
    texts = [p["prompt"] for p in prompts]
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    try:
        # A caller-supplied generator wins; otherwise greedy decoding at this batch size.
        generate = generate or (lambda m, t, x, k: generate_greedy(m, t, x, k, batch_size=batch_size, window=window))
        if loop_depth is not None:
            from aligntune.core.peft.loop_settings import apply_loop_settings, loop_card_config, loop_state

            config = loop_card_config(model)
            previous = loop_state(config)["num_passes"]
            apply_loop_settings(config, {"num_passes": int(loop_depth)})
            try:
                answers = generate(model, tokenizer, texts, max_new_tokens)
            finally:
                apply_loop_settings(config, {"num_passes": previous})
        else:
            answers = generate(model, tokenizer, texts, max_new_tokens)
    finally:
        if was_training and hasattr(model, "train"):
            model.train()

    reasons = [broken_reason(a) for a in answers]
    broken = sum(r is not None for r in reasons)
    share = broken / len(answers) if answers else 0.0
    summary = {
        "samples": len(answers),
        "broken": broken,
        "broken_share": round(share, 4),
        "max_broken_share": max_broken_share,
        "passed": share <= max_broken_share,
        "loop_depth": loop_depth,
        "max_new_tokens": max_new_tokens,
        "sources": dict(Counter(p.get("source") for p in prompts)),
        "reasons": dict(Counter(r for r in reasons if r)),
        "file": SAMPLES_FILE,
    }
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / SAMPLES_FILE, "w", encoding="utf-8") as f:
        for i, (p, answer, reason) in enumerate(zip(prompts, answers, reasons)):
            f.write(json.dumps({"index": i, "source": p.get("source"), "templated": p.get("templated"),
                                "prompt": p["prompt"], "answer": answer, "broken": reason is not None,
                                "reason": reason}, ensure_ascii=False) + "\n")
    print(format_summary(summary, answers, reasons))
    return summary


def format_summary(summary: Dict[str, Any], answers: Sequence[str] = (), reasons: Sequence[Optional[str]] = ()) -> str:
    """The short table printed after the check."""
    lines = [
        f"Sample check: {summary['broken']}/{summary['samples']} broken "
        f"({summary['broken_share']:.0%}; limit {summary['max_broken_share']:.0%}) -> "
        f"{'PASS' if summary['passed'] else 'FAIL'}"
        f"  [loop depth {summary['loop_depth'] if summary['loop_depth'] is not None else 'n/a'}, "
        f"prompts from {summary['sources']}]",
        f"  {'#':>3}  {'verdict':<17}  answer",
    ]
    for i, (answer, reason) in enumerate(zip(answers, reasons)):
        preview = " ".join((answer or "").split())[:70]
        lines.append(f"  {i:>3}  {reason or 'ok':<17}  {preview}")
    return "\n".join(lines)


def _training_seed(config: Any) -> Optional[int]:
    return getattr(getattr(config, "train", None), "seed", None)


def _setting(config: Any) -> Any:
    train = getattr(config, "train", None)
    raw = getattr(train, "sample_check", None)
    if raw is None:
        raw = (getattr(train, "extra_params", None) or {}).get("sample_check")
    return raw


def _looped(model: Any, config: Any) -> bool:
    """``model.loop`` is set, or the model is a looped architecture."""
    from aligntune.core.peft.loop_settings import loop_card_config, loop_state

    if getattr(getattr(config, "model", None), "loop", None):
        return True
    try:
        loop_state(loop_card_config(model))
        return True
    except ValueError:
        return False


def _sharded_zero3(config: Any) -> bool:
    """DeepSpeed ZeRO-3 with more than one process: the model cannot generate on the main rank alone."""
    import torch.distributed as dist

    from aligntune.core.trainer_base import _zero3_enabled

    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else int(os.environ.get("WORLD_SIZE", "1"))
    return world > 1 and _zero3_enabled(config)


def _trained_depth(model: Any, output_dir: Any, config: Any) -> Optional[int]:
    """The loop card in the output folder, else ``model.loop.num_passes``, else the model's current depth."""
    from aligntune.core.peft.loop_settings import loop_card_config, loop_state, read_loop_card

    model_config = loop_card_config(model)
    try:
        current = loop_state(model_config)["num_passes"]
    except ValueError:
        return None  # not a looped model
    card = read_loop_card(output_dir) or {}
    configured = (getattr(getattr(config, "model", None), "loop", None) or {}).get("num_passes")
    return int(card.get("num_passes") or configured or current)


def check_after_training(trainer: Any) -> Optional[Dict[str, Any]]:
    """Run the check on a trainer that has just finished ``train()``. Called by the trainer base class.

    A problem that stops the check itself (no prompts, a generation error) is a
    WARNING, not a failure. Broken answers over the limit raise
    :class:`SampleCheckFailed` when ``on_fail="error"``; the model is already
    saved by then.
    """
    from aligntune.core.trainer_base import _MODEL_ATTRS

    config = trainer.config
    settings = check_settings(_setting(config), _training_seed(config))
    if not settings["enabled"]:
        return None
    if not getattr(getattr(trainer, "trainer", None), "is_world_process_zero", lambda: True)():
        return None  # the main process checks; the others go on
    if _sharded_zero3(config):
        logger.info("Sample check skipped: DeepSpeed ZeRO-3 with more than one process (the model is sharded).")
        return None
    output_dir = getattr(getattr(config, "logging", None), "output_dir", None) or "./output"
    try:
        hf = getattr(trainer, "trainer", None)
        candidates = [getattr(hf, "model", None)] + [getattr(trainer, n, None) for n in _MODEL_ATTRS]
        model = next((m for m in candidates if m is not None), None)
        tokenizer = getattr(trainer, "tokenizer", None) or getattr(hf, "processing_class", None)
        if model is None or tokenizer is None or not hasattr(model, "generate"):
            raise RuntimeError("the trained model or its tokenizer is not available on the trainer")
        train_data = next((d for d in (getattr(trainer, "train_dataset", None), getattr(trainer, "dataset", None))
                           if d is not None), None)
        enable_thinking = bool(getattr(getattr(config, "train", None), "enable_thinking", False))
        window = _window(model, unsloth=".backends.unsloth." in type(trainer).__module__)
        text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        fits = None
        if window:
            room = min(int(settings["max_new_tokens"]), window // 2)
            fits = lambda text: len(text_tokenizer(text)["input_ids"]) <= window - room
        prompts = pick_prompts(getattr(trainer, "eval_dataset", None), train_data, tokenizer, int(settings["n"]),
                               int(settings["seed"]), enable_thinking,
                               chat_prompts=getattr(trainer, "SAMPLE_CHECK_CHAT_PROMPTS", False), fits=fits)
        if not prompts:
            raise RuntimeError("no prompt that leaves room for an answer could be read from the evaluation "
                               "or training data")
        depth = settings["loop_depth"] if settings["loop_depth"] is not None else _trained_depth(model, output_dir, config)
        if settings["on_fail"] is None:
            settings["on_fail"] = "error" if _looped(model, config) else "warn"
        if len(prompts) < MIN_SAMPLES:
            logger.warning(f"Sample check: only {len(prompts)} prompts (fewer than {MIN_SAMPLES}), so it only warns.")
            settings["on_fail"] = "warn"
        if any(p["source"] == "train" for p in prompts):
            logger.info("Sample check: some or all prompts are training rows (not held out).")
        summary = run_sample_check(
            model, tokenizer, prompts, output_dir,
            max_new_tokens=int(settings["max_new_tokens"]), max_broken_share=float(settings["max_broken_share"]),
            loop_depth=depth, batch_size=int(settings["batch_size"]), window=window,
        )
    except Exception as e:  # the check could not run: say so loudly, do not fail the run for it
        logger.warning(f"Sample check skipped: {e}")
        summary = {"skipped": str(e)[:300]}
    trainer.sample_check = summary
    if summary.get("passed") is False:
        message = (
            f"Sample check failed: {summary['broken']} of {summary['samples']} post-training answers are broken "
            f"({summary['reasons']}), more than max_broken_share={summary['max_broken_share']}. The model is saved "
            f"in {output_dir}; the answers are in {Path(output_dir) / SAMPLES_FILE}. Set "
            "sample_check={'on_fail': 'warn'} to only warn, or {'enabled': False} to skip the check."
        )
        if settings["on_fail"] == "error":
            raise SampleCheckFailed(message)
        logger.warning(message)
    return summary
