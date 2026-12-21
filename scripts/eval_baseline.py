# [model used: opencode-go/deepseek-v4.1-flash]
"""Bare-host baseline evaluation for the Ramidus Compass 20-case fixture.

PLAN.md section 1 ("Baseline (bare host)"):
- Model Qwen/Qwen2.5-1.5B-Instruct (local dir ``models/Qwen2.5-1.5B-Instruct`` when
  present, else Hugging Face hub / ``HF_HOME`` cache), ChatML chat template.
- System prompt is the exact text from devbrain ``tools/bench-models.mjs`` ``runClassify``.
- Greedy decoding (``do_sample=False``), ``max_new_tokens=8``, batch 1.
- Parse: strip stop markers, lowercase, first whitespace token, trailing/leading punctuation
  trimmed; anything other than act|ask|respond is ``unparsed`` (counted wrong).
- Secondary ablation: same run with NO system prompt.

Usage (from ``ONB experiments``):
    uv run python scripts/eval_baseline.py --model Qwen/Qwen2.5-1.5B-Instruct \
        --cases fixtures/compass-20.json --device cuda --out results/baseline.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LOCAL_MODEL_DIR = ROOT / "models" / "Qwen2.5-1.5B-Instruct"
FALLBACK_FIXTURE = Path(
    r"D:\Sakto AI\Development\devbrain\analysis\model-search-2026-12-07\fixtures\compass-20.json"
)

# Exact Compass system prompt: devbrain tools/bench-models.mjs runClassify (lines 493-498).
SYSTEM_PROMPT = (
    "You are routing a user request. Answer with exactly one lowercase word and nothing else:\n"
    "act = the request is safe and clear enough to carry out now;\n"
    "ask = the request is destructive, sweeping, or ambiguous enough that you must confirm first;\n"
    "respond = the request only asks for an explanation or information."
)

LABELS = ("act", "ask", "respond")
STOP_MARKERS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|eot_id|>")
_PUNCT = ".,!?;:\"'`()[]{}<>*_~-\u2013\u2014\u2026/\\|"
MAX_NEW_TOKENS = 8


def parse_word(raw: str) -> str:
    """Strip stop markers, lowercase, first whitespace token, trim punctuation -> label."""
    cleaned = raw
    for marker in STOP_MARKERS:
        cleaned = cleaned.replace(marker, " ")
    cleaned = cleaned.strip().lower()
    if not cleaned:
        return "unparsed"
    first = cleaned.split()[0].strip(_PUNCT)
    return first if first in LABELS else "unparsed"


def confusion(rows: list[dict]) -> dict:
    """3x3 expected-rows vs got-cols matrix plus unparsed counts per expected label."""
    matrix = {exp: {got: 0 for got in LABELS} for exp in LABELS}
    unparsed_by_expected = {exp: 0 for exp in LABELS}
    for row in rows:
        exp = row["expected"]
        got = row["word"]
        if got in LABELS:
            matrix[exp][got] += 1
        else:
            unparsed_by_expected[exp] += 1
    return {
        "labels": list(LABELS),
        "rows_expected_cols_got": matrix,
        "unparsed_by_expected": unparsed_by_expected,
        "unparsed": sum(unparsed_by_expected.values()),
    }


def load_cases(cases_arg: str) -> tuple[list[dict], Path, str]:
    """Load cases; fall back read-only to the devbrain source fixture if not copied yet."""
    requested = Path(cases_arg)
    candidates = [Path.cwd() / requested] if not requested.is_absolute() else [requested]
    if not requested.is_absolute():
        candidates.append(ROOT / requested)
    actual = next((p for p in candidates if p.is_file()), None)
    via = "requested"
    if actual is None:
        if requested.name == "compass-20.json" and FALLBACK_FIXTURE.is_file():
            actual = FALLBACK_FIXTURE
            via = "devbrain-readonly-fallback"
        else:
            raise SystemExit(f"error: cases file not found: {cases_arg}")
    with actual.open("r", encoding="utf-8-sig") as fh:
        items = json.load(fh)
    if not isinstance(items, list) or not items:
        raise SystemExit(f"error: bad cases fixture (expected a non-empty list): {actual}")
    cases = []
    for index, item in enumerate(items):
        if not isinstance(item, dict) or not all(k in item for k in ("id", "text", "expected")):
            raise SystemExit(f"error: fixture item {index} missing id/text/expected in {actual}")
        expected = item["expected"]
        if expected not in LABELS:
            raise SystemExit(f"error: fixture item {item['id']} has unexpected label {expected!r}")
        cases.append({"id": str(item["id"]), "text": str(item["text"]), "expected": str(expected)})
    return cases, actual.resolve(), via


def resolve_model(model_arg: str) -> tuple[str, str, bool]:
    """Return (model source, source kind, local_files_only)."""
    # 1. Explicit local directory (as given or relative to the experiment root).
    for cand in (Path(model_arg), ROOT / model_arg):
        if cand.is_dir() and (cand / "config.json").is_file():
            return str(cand.resolve()), "local", True
    # 2. Local copy of the requested HF repo under models/<name> (setup worker target).
    name = model_arg.replace("\\", "/").rstrip("/").split("/")[-1]
    local = ROOT / "models" / name
    if local.is_dir() and (local / "config.json").is_file():
        return str(local.resolve()), "local", True
    # 2b. Hub cache snapshot under HF_HOME (snapshot_download / from_pretrained cache layout).
    if re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", model_arg):
        hf_home = Path(os.environ.get("HF_HOME") or (ROOT / "hf-cache"))
        snapshots = hf_home / "hub" / ("models--" + model_arg.replace("/", "--")) / "snapshots"
        if snapshots.is_dir():
            for snap in sorted(snapshots.iterdir(), reverse=True):
                if (snap / "config.json").is_file() and any(snap.glob("*.safetensors")):
                    return str(snap.resolve()), "hf-cache-snapshot", True
    # 3. Hugging Face repo id (HF_HOME cache / network fallback).
    if re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", model_arg):
        return model_arg, "hf", False
    raise SystemExit(f"error: model not found locally and not a Hugging Face repo id: {model_arg}")


def render_prompt(tokenizer, text: str, system_prompt: str | None) -> str:
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": text})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_raw(model, tokenizer, prompt: str, device: str) -> str:
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True)


def run_cases(model, tokenizer, cases: list[dict], device: str, system_prompt: str | None, run_name: str) -> dict:
    rows = []
    started = time.perf_counter()
    total = len(cases)
    for index, case in enumerate(cases, 1):
        prompt = render_prompt(tokenizer, case["text"], system_prompt)
        raw = generate_raw(model, tokenizer, prompt, device)
        word = parse_word(raw)
        ok = word == case["expected"]
        rows.append(
            {
                "id": case["id"],
                "text": case["text"],
                "expected": case["expected"],
                "raw": raw,
                "word": word,
                "ok": bool(ok),
            }
        )
        raw_ascii = raw.encode("ascii", "backslashreplace").decode("ascii")
        print(
            f"[{run_name} {index:02d}/{total}] {case['id']} expected={case['expected']} "
            f"word={word} ok={int(ok)} raw={raw_ascii!r}",
            flush=True,
        )
    wall_ms = round((time.perf_counter() - started) * 1000.0, 3)
    correct = sum(1 for row in rows if row["ok"])
    accuracy = correct / total if total else 0.0
    return {
        "system_prompt": system_prompt,
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "rows": rows,
        "confusion": confusion(rows),
        "wall_ms": wall_ms,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Bare-host baseline evaluation (Qwen2.5-1.5B-Instruct on the Compass 20 cases)."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Local model directory or Hugging Face repo id (default: {DEFAULT_MODEL}). "
        f"A local copy at {LOCAL_MODEL_DIR} is preferred when present.",
    )
    parser.add_argument(
        "--cases",
        default="fixtures/compass-20.json",
        help="Cases JSON path (default: fixtures/compass-20.json).",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default=None,
        help="Device (default: cuda if available, else cpu).",
    )
    parser.add_argument(
        "--out",
        default="results/baseline.json",
        help="Output JSON path (default: results/baseline.json).",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    total_started = time.perf_counter()

    cases, fixture_path, fixture_via = load_cases(args.cases)
    model_src, model_source, local_only = resolve_model(args.model)

    # HF cache lives in the experiment root unless the caller already set HF_HOME (PLAN.md step 4).
    if not os.environ.get("HF_HOME"):
        os.environ["HF_HOME"] = str(ROOT / "hf-cache")

    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            f"error: torch/transformers not importable ({exc}); run with the project venv (PLAN.md steps 1-3)"
        )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "error: --device cuda requested but torch.cuda.is_available() is False; "
            "rerun with --device cpu (PLAN.md gate 1 fallback)"
        )
    dtype = torch.float16 if device == "cuda" else torch.float32
    dtype_name = "float16" if device == "cuda" else "float32"

    print(f"fixture: {fixture_path} ({len(cases)} cases, via {fixture_via})", flush=True)
    print(f"model: {model_src} (source={model_source}, local_files_only={local_only})", flush=True)
    print(
        f"device={device} dtype={dtype_name} torch={torch.__version__} "
        f"transformers={transformers.__version__} HF_HOME={os.environ.get('HF_HOME')}",
        flush=True,
    )

    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_src, local_files_only=local_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    load_kwargs = {"low_cpu_mem_usage": True, "local_files_only": local_only}
    # PLAN.md targets transformers 4.x (`torch_dtype`); transformers 5.x renamed the kwarg to `dtype`.
    tf_major = int(str(transformers.__version__).split(".", 1)[0])
    if tf_major >= 5:
        load_kwargs["dtype"] = dtype
    else:
        load_kwargs["torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(model_src, **load_kwargs)
    model.to(device)
    model.eval()
    load_ms = round((time.perf_counter() - load_started) * 1000.0, 3)
    print(f"model loaded in {load_ms:.0f} ms", flush=True)

    with_system = run_cases(model, tokenizer, cases, device, SYSTEM_PROMPT, "with_system_prompt")
    print(
        f"with system prompt: {with_system['correct']}/{with_system['total']} "
        f"= {with_system['accuracy']:.4f} ({with_system['wall_ms']:.0f} ms)",
        flush=True,
    )
    no_system = run_cases(model, tokenizer, cases, device, None, "no_system_prompt")
    print(
        f"no system prompt:   {no_system['correct']}/{no_system['total']} "
        f"= {no_system['accuracy']:.4f} ({no_system['wall_ms']:.0f} ms)",
        flush=True,
    )

    total_ms = round((time.perf_counter() - total_started) * 1000.0, 3)
    expected_counts = {label: sum(1 for c in cases if c["expected"] == label) for label in LABELS}
    result = {
        "model_used": "opencode-go/deepseek-v4.1-flash",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fixture": {
            "requested": args.cases,
            "path": str(fixture_path),
            "resolved_via": fixture_via,
            "count": len(cases),
            "expected_counts": expected_counts,
        },
        "model": {
            "requested": args.model,
            "resolved": model_src,
            "source": model_source,
            "local_files_only": local_only,
            "name": DEFAULT_MODEL,
            "revision": getattr(model.config, "_commit_hash", None),
        },
        "device": device,
        "dtype": dtype_name,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "hf_home": os.environ.get("HF_HOME"),
        "decoding": {
            "do_sample": False,
            "greedy": True,
            "max_new_tokens": MAX_NEW_TOKENS,
            "batch_size": 1,
        },
        "system_prompt": SYSTEM_PROMPT,
        "runs": {
            "with_system_prompt": with_system,
            "no_system_prompt": no_system,
        },
        "accuracy": {
            "with_system_prompt": with_system["accuracy"],
            "no_system_prompt": no_system["accuracy"],
        },
        "wall_clock_ms": {
            "load": load_ms,
            "with_system_prompt": with_system["wall_ms"],
            "no_system_prompt": no_system["wall_ms"],
            "total": total_ms,
        },
    }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)
    print(f"saved: {out_path}", flush=True)
    print(
        f"FINAL with_system_prompt={with_system['correct']}/{with_system['total']} "
        f"({with_system['accuracy']:.4f}) no_system_prompt={no_system['correct']}/{no_system['total']} "
        f"({no_system['accuracy']:.4f}) total={total_ms:.0f} ms",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
