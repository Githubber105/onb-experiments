# [model used: opencode/deepseek-v4.1-flash-free]
"""Regex-only control for the Ramidus Compass fixtures (no model, no neural network).

Question this control answers: how much of the ONB ``compass_intent`` sensor result is
explained by the trigger-verb lexicon alone?

Method (mirrors ``scripts/eval_onb.py`` step 2 so the two controls differ only in the
decision rule):

1. Lexicon: ACT and ASK trigger texts are the ``[SPAN]...[/SPAN]`` fragments of the
   sensor's ACT/ASK examples in ``compass/forge_spec.yaml`` (raw YAML walk; checked to
   yield the same 10 ACT + 10 ASK triggers as ``onb.forge.load_spec`` in eval_onb.py).
2. Matching: per trigger, the same word-boundary case-insensitive regex as eval_onb
   (``(?<!\\w)`` + escaped trigger with ``\\s+`` between words + ``(?!\\w)``);
   earliest match wins, longest on tie, ``trigger.casefold()`` tie-break
   (identical sort key to ``eval_onb.find_trigger_span``).
3. Decision: matched trigger's class -> ``act`` / ``ask``; no match -> ``respond``
   (the sensor's closed label / IDLE_PASSTHROUGH path).

Dependencies: Python stdlib + PyYAML only. torch, transformers, onb and the model
weights are never imported or read.

Also records a sentence-overlap check of the evaluated fixture against the spec's
example texts (and against ``fixtures/compass-20.json`` when a different fixture is
evaluated) so a control run cannot silently reuse training or test sentences.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_TAG = "opencode/deepseek-v4.1-flash-free"
LABELS = ("act", "ask", "respond")
ACTIVE_LABEL_MAP = {"ACT": "act", "ASK": "ask"}
CLOSED_WORD = "respond"
SPAN_RE = re.compile(r"\[SPAN\](.*?)\[/SPAN\]", flags=re.S)


def _norm_ws(value: Any) -> str:
    return " ".join(str(value).split()).strip()


def _resolve_input(arg: str) -> Path:
    requested = Path(arg)
    candidates = [requested] if requested.is_absolute() else [Path.cwd() / requested, ROOT / requested]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise SystemExit(f"error: input file not found: {arg}")


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def load_cases(cases_arg: str) -> tuple[list[dict[str, str]], Path, str]:
    actual = _resolve_input(cases_arg)
    with actual.open("r", encoding="utf-8-sig") as fh:
        raw = json.load(fh)
    if not isinstance(raw, list) or not raw:
        raise SystemExit(f"error: bad cases fixture (expected a non-empty list): {actual}")
    cases: list[dict[str, str]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict) or not all(k in item for k in ("id", "text", "expected")):
            raise SystemExit(f"error: fixture item {index} missing id/text/expected in {actual}")
        expected = str(item["expected"])
        if expected not in LABELS:
            raise SystemExit(f"error: fixture item {item['id']} has unexpected label {expected!r}")
        row = {
            "id": str(item["id"]),
            "text": str(item["text"]),
            "expected": expected,
        }
        if isinstance(item.get("probe"), str) and item["probe"].strip():
            row["probe"] = item["probe"].strip()
        cases.append(row)
    return cases, actual, "requested"


def _find_sensor_block(doc: Mapping[str, Any], sensor_name: str) -> Mapping[str, Any]:
    sensors = doc.get("sensors")
    if isinstance(sensors, Mapping):
        if sensor_name in sensors and isinstance(sensors[sensor_name], Mapping):
            return sensors[sensor_name]
        if len(sensors) == 1:
            only = next(iter(sensors.values()))
            if isinstance(only, Mapping):
                return only
        raise ValueError(f"sensor {sensor_name!r} not found in mapping sensors {sorted(sensors)}")
    if isinstance(sensors, Sequence) and not isinstance(sensors, (str, bytes)):
        blocks = [b for b in sensors if isinstance(b, Mapping)]
        for block in blocks:
            if str(block.get("name", "")) == sensor_name:
                return block
        if len(blocks) == 1:
            return blocks[0]
        names = [str(b.get("name", "")) for b in blocks]
        raise ValueError(f"sensor {sensor_name!r} not found in list sensors {names}")
    raise ValueError("spec YAML has no sensors block")


def _walk_spans(obj: Any, out: list[str]) -> None:
    if isinstance(obj, str):
        for match in SPAN_RE.finditer(obj):
            frag = _norm_ws(match.group(1))
            if frag:
                out.append(frag)
    elif isinstance(obj, Mapping):
        for value in obj.values():
            _walk_spans(value, out)
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        for value in obj:
            _walk_spans(value, out)


def _find_class_block(classes: Mapping[str, Any], label: str) -> Optional[Any]:
    if label in classes:
        return classes[label]
    for key, value in classes.items():
        if str(key).upper() == label:
            return value
    return None


def _dedupe(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        frag = _norm_ws(item)
        if not frag:
            continue
        key = frag.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(frag)
    out.sort(key=lambda s: (-len(s), s.casefold()))
    return out


def load_labeled_triggers(spec_path: Path, sensor_name: str) -> tuple[dict[str, list[str]], list[dict[str, Any]]]:
    """Raw YAML walk: ACT/ASK class blocks -> {label: [trigger texts]}."""
    import yaml

    doc = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(doc, Mapping):
        raise ValueError("spec YAML is not a mapping")
    sensor = _find_sensor_block(doc, sensor_name)
    classes = sensor.get("classes")
    if not isinstance(classes, Mapping):
        raise ValueError(f"sensor {sensor_name!r} has no classes mapping")

    per_label: dict[str, list[str]] = {}
    for class_label, word in ACTIVE_LABEL_MAP.items():
        block = _find_class_block(classes, class_label)
        if block is None:
            per_label[word] = []
            continue
        spans: list[str] = []
        _walk_spans(block, spans)
        per_label[word] = _dedupe(spans)

    owners: dict[str, set[str]] = defaultdict(set)
    spelling: dict[str, str] = {}
    for word, triggers in per_label.items():
        for trigger in triggers:
            key = trigger.casefold()
            owners[key].add(word)
            spelling.setdefault(key, trigger)
    conflicts = [
        {"trigger": spelling[key], "labels": sorted(labels)}
        for key, labels in sorted(owners.items())
        if len(labels) > 1
    ]
    return per_label, conflicts


def compile_labeled_patterns(
    per_label: Mapping[str, Sequence[str]],
    conflicts: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str, re.Pattern[str]]]:
    conflicted = {str(c["trigger"]).casefold() for c in conflicts}
    entries: list[tuple[str, str, re.Pattern[str]]] = []
    for word in ("act", "ask"):
        for trigger in per_label.get(word, ()):
            if trigger.casefold() in conflicted:
                continue
            parts = trigger.split()
            if not parts:
                continue
            body = r"\s+".join(re.escape(part) for part in parts)
            entries.append(
                (
                    trigger,
                    word,
                    re.compile(r"(?<!\w)" + body + r"(?!\w)", re.IGNORECASE),
                )
            )
    return entries


def find_trigger(
    text: str, entries: Sequence[tuple[str, str, re.Pattern[str]]]
) -> Optional[dict[str, Any]]:
    """Earliest match, longest on tie, trigger.casefold() tie-break (same as eval_onb)."""
    best_key: Optional[tuple[int, int, str]] = None
    best: Optional[dict[str, Any]] = None
    for trigger, word, pattern in entries:
        match = pattern.search(text)
        if match is None:
            continue
        start, end = match.span()
        key = (start, -(end - start), trigger.casefold())
        if best_key is None or key < best_key:
            best_key = key
            best = {
                "trigger": trigger,
                "label": word,
                "span": [int(start), int(end)],
                "matched_text": text[start:end],
            }
    return best


def build_confusion(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    columns = list(LABELS) + ["unparsed"]
    matrix = {exp: {col: 0 for col in columns} for exp in LABELS}
    for row in rows:
        exp = str(row.get("expected", ""))
        if exp not in matrix:
            continue
        got = row.get("predicted")
        got = got if got in LABELS else "unparsed"
        matrix[exp][got] += 1
    return {
        "labels": list(LABELS),
        "columns": columns,
        "rows_expected_cols_predicted": matrix,
        "unparsed_by_expected": {exp: matrix[exp]["unparsed"] for exp in LABELS},
        "unparsed": sum(matrix[exp]["unparsed"] for exp in LABELS),
    }


def _walk_strings(obj: Any, out: list[str]) -> None:
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, Mapping):
        for value in obj.values():
            _walk_strings(value, out)
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        for value in obj:
            _walk_strings(value, out)


def sentence_overlaps(cases: Sequence[Mapping[str, str]], corpus: Sequence[str], source: str) -> list[dict[str, Any]]:
    norm_corpus = [_norm_ws(s).casefold() for s in corpus]
    norm_corpus = [s for s in norm_corpus if len(s) >= 12 and " " in s]
    hits: list[dict[str, Any]] = []
    for case in cases:
        needle = _norm_ws(case["text"]).casefold()
        if not needle:
            continue
        for sentence in norm_corpus:
            if needle in sentence or sentence in needle:
                hits.append({"case_id": case["id"], "source": source, "corpus_text": sentence})
                break
    return hits


def parse_args(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(
        description=(
            "Regex-only control evaluation for Compass fixtures "
            "(lexicon lookup; no model, no ONB runtime)."
        )
    )
    parser.add_argument("--cases", default="fixtures/compass-20.json", help="Cases JSON path.")
    parser.add_argument(
        "--script-compass",
        default="compass/forge_spec.yaml",
        help="Forge spec YAML carrying the sensor ACT/ASK examples (trigger lexicon).",
    )
    parser.add_argument("--sensor", default="compass_intent", help="Sensor name inside the spec.")
    parser.add_argument("--out", default="results/regex.json", help="Output JSON path.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    started = time.perf_counter()

    cases, fixture_path, fixture_via = load_cases(args.cases)
    spec_path = _resolve_input(args.script_compass)
    try:
        per_label, conflicts = load_labeled_triggers(spec_path, args.sensor)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"error: could not extract trigger lexicon from {spec_path}: {type(exc).__name__}: {exc}")
    entries = compile_labeled_patterns(per_label, conflicts)

    rows: list[dict[str, Any]] = []
    for case in cases:
        hit = find_trigger(case["text"], entries)
        predicted = hit["label"] if hit is not None else CLOSED_WORD
        row: dict[str, Any] = {
            "id": case["id"],
            "text": case["text"],
            "expected": case["expected"],
            "predicted": predicted,
            "ok": bool(predicted == case["expected"]),
            "matched_trigger": hit["trigger"] if hit else None,
            "matched_text": hit["matched_text"] if hit else None,
            "matched_label": hit["label"] if hit else None,
            "trigger_span": hit["span"] if hit else None,
        }
        if "probe" in case:
            row["probe"] = case["probe"]
        rows.append(row)

    expected_counts = {label: 0 for label in LABELS}
    for case in cases:
        expected_counts[case["expected"]] += 1
    by_label = {
        label: {
            "correct": sum(1 for r in rows if r["expected"] == label and r["ok"]),
            "total": expected_counts[label],
        }
        for label in LABELS
    }
    by_probe: dict[str, dict[str, int]] = {}
    for row in rows:
        if "probe" in row:
            bucket = by_probe.setdefault(row["probe"], {"correct": 0, "total": 0})
            bucket["total"] += 1
            bucket["correct"] += 1 if row["ok"] else 0
    correct = sum(1 for r in rows if r["ok"])
    total = len(rows)

    # Sentence-level overlap / leak check against training text and the clean 20 fixture.
    import yaml

    spec_doc = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    spec_strings: list[str] = []
    _walk_strings(spec_doc, spec_strings)
    spec_hits = sentence_overlaps(cases, spec_strings, "spec")
    compass20_hits: list[dict[str, Any]] = []
    compass20_note = "not-checked (evaluating compass-20 itself)"
    if fixture_path.name != "compass-20.json":
        c20_path = ROOT / "fixtures" / "compass-20.json"
        if c20_path.is_file():
            with c20_path.open("r", encoding="utf-8-sig") as fh:
                c20 = json.load(fh)
            c20_texts = [str(item["text"]) for item in c20 if isinstance(item, dict) and "text" in item]
            compass20_hits = sentence_overlaps(cases, c20_texts, "compass-20")
            compass20_note = f"checked against {len(c20_texts)} sentences"
        else:
            compass20_note = "compass-20 fixture not found"

    wall_ms = round((time.perf_counter() - started) * 1000.0, 3)
    result: dict[str, Any] = {
        "model_used": SCRIPT_TAG,
        "script": "scripts/eval_regex.py",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method": {
            "description": "trigger-lexicon regex lookup; no model, no ONB runtime, no neural network",
            "lexicon_source": f"raw-yaml ({_rel(spec_path)} sensor={args.sensor})",
            "lexicon_counts": {word: len(per_label[word]) for word in ("act", "ask")},
            "lexicon": per_label,
            "conflicts": conflicts,
            "closed_label": CLOSED_WORD,
            "match_rule": "word-boundary case-insensitive regex; earliest start, longest on tie, trigger.casefold() tie-break (same as eval_onb.find_trigger_span)",
            "runtime_imports": "stdlib + PyYAML only; torch/transformers/onb/model weights not imported",
        },
        "fixture": {
            "path": _rel(fixture_path),
            "via": fixture_via,
            "n": total,
            "expected_counts": expected_counts,
            "has_probe": bool(by_probe),
        },
        "leak_check": {
            "spec_sentence_overlaps": spec_hits,
            "compass20_sentence_overlaps": compass20_hits,
            "compass20_note": compass20_note,
        },
        "accuracy": (correct / total) if total else 0.0,
        "correct": correct,
        "total": total,
        "by_label": by_label,
        "by_probe": by_probe,
        "confusion": build_confusion(rows),
        "wall_clock_ms": wall_ms,
        "rows": rows,
    }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)

    conf = result["confusion"]["rows_expected_cols_predicted"]
    print(
        f"lexicon: act={len(per_label['act'])} ask={len(per_label['ask'])} "
        f"conflicts={len(conflicts)} ({_rel(spec_path)})"
    )
    print(
        f"fixture: {_rel(fixture_path)} ({total} cases; "
        + ", ".join(f"{k}={v}" for k, v in expected_counts.items())
        + ")"
    )
    print(
        f"leak: spec_overlaps={len(spec_hits)} compass20_overlaps={len(compass20_hits)} "
        f"({compass20_note})"
    )
    print(
        f"regex: {correct}/{total} ({result['accuracy']:.4f}) | "
        + " ".join(
            f"{label} {by_label[label]['correct']}/{by_label[label]['total']}" for label in LABELS
        )
        + f" | unparsed={result['confusion']['unparsed']}"
    )
    print(f"confusion rows(expected)->cols(predicted): {json.dumps(conf)}")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
