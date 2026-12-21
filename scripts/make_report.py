# [model used: opencode-go/deepseek-v4.1-flash]
"""Render ``results/RESULTS.md`` for the ONB Compass experiment (PLAN.md §5).

Reads:
- ``results/baseline.json`` (scripts/eval_baseline.py)
- ``results/onb.json``      (scripts/eval_onb.py)
- optionally ``dist/compass_bundle/eval/forge_report.json`` (falls back to the
  ``bundle.forge_report_summary`` embedded in onb.json when the file is absent)

Emits a Markdown report with: experiment summary, per-case table (with raw
generations verbatim), 3x3 (+unparsed) confusion matrices, forge gate summary,
honest negatives (unparsed baseline outputs, wrong ONB cases, trigger-lexicon
misses, writer errors, declared verb-lexicon boundary), reproduction commands,
wall clocks, environment and git info.

No evaluation is run here and no numbers are invented: missing/unavailable
fields are printed as ``unavailable``/``not recorded`` with the recorded reason.
The JSON inputs are validated before writing; the output is written atomically.

Usage (from ``ONB experiments``):
    uv run python scripts/make_report.py --baseline results/baseline.json \\
        --onb results/onb.json --forge dist/compass_bundle/eval/forge_report.json \\
        --out results/RESULTS.md
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
MODEL_TAG = "opencode-go/deepseek-v4.1-flash"
LABELS = ("act", "ask", "respond")
EXTRA_COL = "unparsed"

BOUNDARY_STATEMENT = (
    "The *verb lexicon* is shared with the test set by construction — a span sensor's routing "
    "knowledge IS its trigger lexicon, and without shared verbs the lexicon matcher could never "
    "route unseen test sentences. Sentences are strictly disjoint. This is the same relationship "
    "the published CAD/router bundles have to their eval prompts. (PLAN.md §1, declared boundary)"
)

REPRO_COMMANDS = [
    "# data prep + leak asserts (PLAN.md step 5)",
    'uv run python scripts/gen_compass_data.py --fixture "D:\\Sakto AI\\Development\\devbrain\\analysis\\model-search-2026-12-07\\fixtures\\compass-20.json" --out compass/forge_spec.yaml',
    "# offline dry-run validation (PLAN.md step 6)",
    "uv run onb forge compass/forge_spec.yaml --out dist/compass_bundle --dry-run",
    "# real forge compile (PLAN.md step 7)",
    "uv run onb forge compass/forge_spec.yaml --out dist/compass_bundle --device cuda --rank 16 --sensor-steps 300",
    "# baseline eval (PLAN.md step 8)",
    "uv run python scripts/eval_baseline.py --model Qwen/Qwen2.5-1.5B-Instruct --cases fixtures/compass-20.json --device cuda --out results/baseline.json",
    "# ONB eval (PLAN.md step 9)",
    "uv run python scripts/eval_onb.py --bundle dist/compass_bundle --cases fixtures/compass-20.json --device cuda --out results/onb.json",
    "# report (PLAN.md step 10)",
    "uv run python scripts/make_report.py --baseline results/baseline.json --onb results/onb.json --forge dist/compass_bundle/eval/forge_report.json --out results/RESULTS.md",
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def dig(obj: Any, *keys: str, default: Any = None) -> Any:
    """Safe nested mapping get."""
    cur = obj
    for key in keys:
        if isinstance(cur, Mapping) and key in cur:
            cur = cur[key]
        else:
            return default
    return cur


def fmt_num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def fmt_acc(acc: Any, correct: Any = None, total: Any = None) -> str:
    if acc is None:
        return "unavailable"
    try:
        a = float(acc)
    except (TypeError, ValueError):
        return str(acc)
    pct = f"{a * 100.0:.1f}%"
    count = f" ({correct}/{total})" if correct is not None and total is not None else ""
    return f"{a:.3f} ({pct}){count}"


def fmt_delta(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.3f} ({value * 100.0:+.1f} pp)"


def esc(text: Any, max_len: Optional[int] = None) -> str:
    """Escape a value for a Markdown table cell; optionally truncate."""
    s = "" if text is None else str(text)
    s = s.replace("\r\n", "\\n").replace("\r", "\\n").replace("\n", "\\n").replace("\t", " ")
    if max_len is not None and len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s.replace("|", "\\|")


def fmt_kv(obj: Any) -> str:
    if isinstance(obj, Mapping):
        if not obj:
            return "—"
        return "; ".join(f"{esc(k)}={esc(v)}" for k, v in sorted(obj.items()))
    return esc(obj)


def load_json_file(path: Path, label: str) -> dict:
    if not path.is_file():
        raise SystemExit(f"error: {label} not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: failed to load {label} ({path}): {exc}")
    if not isinstance(data, dict):
        raise SystemExit(f"error: {label} must be a JSON object: {path}")
    return data


def resolve_input(arg: str) -> Path:
    p = Path(arg)
    if p.is_absolute():
        return p
    cwd_cand = Path.cwd() / p
    if cwd_cand.exists():
        return cwd_cand.resolve()
    root_cand = ROOT / p
    if root_cand.exists():
        return root_cand.resolve()
    return cwd_cand


def rel_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return str(path)


# ---------------------------------------------------------------------------
# Confusion matrices
# ---------------------------------------------------------------------------


def compute_confusion(rows: Sequence[Mapping[str, Any]], pred_key: str) -> dict:
    cols = list(LABELS) + [EXTRA_COL]
    matrix = {exp: {col: 0 for col in cols} for exp in LABELS}
    for row in rows:
        exp = str(row.get("expected", ""))
        if exp not in matrix:
            continue
        got = row.get(pred_key)
        if got not in LABELS:
            got = EXTRA_COL
        matrix[exp][got] += 1
    return matrix


def normalize_confusion(
    conf: Any, rows: Sequence[Mapping[str, Any]], pred_key: str
) -> dict[str, dict[str, int]]:
    """Normalize both baseline (rows_expected_cols_got) and onb
    (rows_expected_cols_predicted) confusion shapes to exp -> col -> int."""
    cols = list(LABELS) + [EXTRA_COL]
    computed = compute_confusion(rows, pred_key)
    if not isinstance(conf, Mapping):
        return computed
    raw_matrix = (
        conf.get("rows_expected_cols_got")
        or conf.get("rows_expected_cols_predicted")
        or conf.get("matrix")
    )
    if not isinstance(raw_matrix, Mapping):
        return computed
    unparsed_by_exp = conf.get("unparsed_by_expected")
    out: dict[str, dict[str, int]] = {}
    for exp in LABELS:
        row_src = raw_matrix.get(exp) if isinstance(raw_matrix.get(exp), Mapping) else {}
        row: dict[str, int] = {}
        for col in LABELS:
            try:
                row[col] = int(row_src.get(col, 0))
            except (TypeError, ValueError):
                row[col] = 0
        if EXTRA_COL in row_src:
            try:
                row[EXTRA_COL] = int(row_src.get(EXTRA_COL, 0))
            except (TypeError, ValueError):
                row[EXTRA_COL] = 0
        elif isinstance(unparsed_by_exp, Mapping):
            try:
                row[EXTRA_COL] = int(unparsed_by_exp.get(exp, 0))
            except (TypeError, ValueError):
                row[EXTRA_COL] = 0
        else:
            row[EXTRA_COL] = 0
        out[exp] = row
    return out


def render_confusion(title: str, matrix: dict[str, dict[str, int]]) -> list[str]:
    cols = list(LABELS) + [EXTRA_COL]
    lines = [f"**{title}**", ""]
    lines.append("| expected \\ predicted | " + " | ".join(cols) + " | total |")
    lines.append("| --- | " + " | ".join("---:" for _ in cols) + " | ---: |")
    col_totals = {col: 0 for col in cols}
    grand_total = 0
    for exp in LABELS:
        row = matrix.get(exp, {})
        vals = [int(row.get(col, 0)) for col in cols]
        for col, val in zip(cols, vals):
            col_totals[col] += val
        grand_total += sum(vals)
        lines.append(f"| {exp} | " + " | ".join(str(v) for v in vals) + f" | {sum(vals)} |")
    lines.append(
        "| total | "
        + " | ".join(str(col_totals[col]) for col in cols)
        + f" | {grand_total} |"
    )
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Forge summary
# ---------------------------------------------------------------------------


def pick_sensor_block(forge: Optional[Mapping[str, Any]]) -> tuple[Optional[str], Optional[Mapping[str, Any]]]:
    if not isinstance(forge, Mapping):
        return None, None
    sensors = forge.get("sensors")
    if isinstance(sensors, Mapping) and sensors:
        if "compass_intent" in sensors and isinstance(sensors["compass_intent"], Mapping):
            return "compass_intent", sensors["compass_intent"]
        for name, block in sensors.items():
            if isinstance(block, Mapping):
                return str(name), block
    return None, None


def check_mark(passed: Optional[bool], recorded: str) -> str:
    if passed is None:
        return f"not recorded ({recorded})"
    return ("PASS" if passed else "FAIL") + f" (recorded: {recorded})"


def render_forge_section(
    forge: Optional[Mapping[str, Any]],
    forge_source: str,
    onb: Mapping[str, Any],
) -> list[str]:
    lines: list[str] = ["## Forge gate summary", ""]
    lines.append(f"- Source: `{esc(forge_source)}`")
    if not isinstance(forge, Mapping):
        lines.append("- Forge report: not recorded (no forge_report.json and no bundle.forge_report_summary).")
        lines.append("")
    else:
        status = forge.get("status")
        dry_run = forge.get("dry_run")
        mock_compile = forge.get("mock_compile")
        lines.append(f"- forge status: `{esc(status)}`")
        lines.append(f"- dry_run: `{esc(dry_run)}`; mock_compile: `{esc(mock_compile)}`")
        lines.append(
            f"- device: `{esc(forge.get('device'))}`; base_model: `{esc(forge.get('base_model'))}`; "
            f"chat_template: `{esc(forge.get('chat_template'))}`; "
            f"resolved_chat_template: `{esc(forge.get('resolved_chat_template'))}`"
        )
        if dry_run is True or mock_compile is True:
            lines.append(
                "- **WARNING: this forge report is marked `dry_run=true` / `mock_compile=true`; "
                "it is a mock compile and its gate numbers are not a real forged-bundle result.**"
            )
        lines.append("")

        counts = forge.get("neutral_counts") if isinstance(forge.get("neutral_counts"), Mapping) else {}
        cal_n = counts.get("calibration")
        held_n = counts.get("heldout")
        nff = forge.get("neutral_false_fires")
        ppl = forge.get("mounted_ppl") if isinstance(forge.get("mounted_ppl"), Mapping) else {}
        drift = ppl.get("drift_pct")
        sensor_name, sensor_block = pick_sensor_block(forge)
        metrics = (
            sensor_block.get("metrics")
            if isinstance(sensor_block, Mapping) and isinstance(sensor_block.get("metrics"), Mapping)
            else {}
        )
        heldout_acc = metrics.get("heldout_accuracy")

        lines.append("| Gate | Recorded | Verdict |")
        lines.append("| --- | --- | --- |")
        nff_pass = (nff == 0) if isinstance(nff, (int, float)) and not isinstance(nff, bool) else None
        lines.append(
            "| neutral_false_fires == 0 | "
            f"neutral_false_fires={esc(fmt_num(nff))}; neutrals={esc(cal_n)} calibration / "
            f"{esc(held_n)} held-out (expected 50/500) | "
            f"{check_mark(nff_pass, f'{esc(fmt_num(nff))}')} |"
        )
        drift_pass = (float(drift) == 0.0) if isinstance(drift, (int, float)) and not isinstance(drift, bool) else None
        lines.append(
            "| mounted-PPL drift == 0.0% | "
            f"drift_pct={esc(fmt_num(drift, 4))}; bare_ppl={esc(fmt_num(ppl.get('bare_ppl')))}, "
            f"mounted_ppl={esc(fmt_num(ppl.get('mounted_ppl')))} | "
            f"{check_mark(drift_pass, f'{esc(fmt_num(drift, 4))}%')} |"
        )
        acc_pass = (float(heldout_acc) >= 0.80) if isinstance(heldout_acc, (int, float)) and not isinstance(heldout_acc, bool) else None
        lines.append(
            "| sensor held-out accuracy >= 0.80 | "
            f"sensor={esc(sensor_name)}; heldout_accuracy={esc(fmt_num(heldout_acc))} | "
            f"{check_mark(acc_pass, esc(fmt_num(heldout_acc)))} |"
        )
        lines.append("")

        lines.append(
            f"- h_pre_slot0_cache_prompts: `{esc(forge.get('h_pre_slot0_cache_prompts'))}`; "
            f"teacher_expanded: `{esc(forge.get('teacher_expanded'))}`"
        )
        lines.append("")
        if isinstance(sensor_block, Mapping):
            lines.append(f"### Forge sensor `{esc(sensor_name)}`")
            lines.append("")
            lines.append("| Field | Value |")
            lines.append("| --- | --- |")
            lines.append(f"| threshold | {esc(fmt_num(sensor_block.get('threshold')))} |")
            lines.append(f"| heldout_accuracy | {esc(fmt_num(heldout_acc))} |")
            lines.append(f"| active_labels | {esc(sensor_block.get('active_labels'))} |")
            lines.append(f"| closed_label | {esc(sensor_block.get('closed_label'))} |")
            lines.append(f"| calibration | {fmt_kv(sensor_block.get('calibration'))} |")
            lines.append(f"| metrics | {fmt_kv(metrics)} |")
            lines.append(f"| artifact | {esc(sensor_block.get('artifact'))} |")
            lines.append("")
        writers = forge.get("writers")
        if isinstance(writers, Mapping) and writers:
            lines.append("### Forge writers")
            lines.append("")
            lines.append("| writer | sim_threshold | steps | training_examples | gate_calibration | status |")
            lines.append("| --- | ---: | ---: | ---: | --- | --- |")
            for name, block in sorted(writers.items()):
                if not isinstance(block, Mapping):
                    lines.append(f"| {esc(name)} | {esc(block)} | — | — | — | — |")
                    continue
                state = "ok"
                if block.get("error"):
                    state = f"error: {esc(block.get('error'))}"
                elif block.get("mounted") is False:
                    state = "not mounted"
                lines.append(
                    f"| {esc(name)} | {esc(fmt_num(block.get('sim_threshold')))} | "
                    f"{esc(fmt_num(block.get('steps')))} | {esc(fmt_num(block.get('training_examples')))} | "
                    f"{fmt_kv(block.get('gate_calibration'))} | {state} |"
                )
            lines.append("")
        warnings = forge.get("warnings")
        lines.append(f"### Forge warnings")
        lines.append("")
        if isinstance(warnings, (list, tuple)) and warnings:
            for warning in warnings:
                lines.append(f"- {esc(warning)}")
        elif warnings:
            lines.append(f"- {esc(warnings)}")
        else:
            lines.append("- none recorded")
        lines.append("")

    # Sensor details as recorded by the eval itself.
    sensor = onb.get("sensor") if isinstance(onb.get("sensor"), Mapping) else None
    if sensor:
        lines.append("### Sensor as loaded by eval_onb.py")
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("| --- | --- |")
        lines.append(f"| name | {esc(sensor.get('name'))} |")
        lines.append(f"| artifact | {esc(sensor.get('artifact'))} |")
        lines.append(f"| active_labels | {esc(sensor.get('active_labels'))} |")
        lines.append(f"| closed_label | {esc(sensor.get('closed_label'))} |")
        lines.append(f"| threshold | {esc(fmt_num(sensor.get('threshold')))} |")
        lines.append(f"| calibration | {fmt_kv(sensor.get('calibration'))} |")
        lines.append(f"| metrics | {fmt_kv(sensor.get('metrics'))} |")
        lines.append("")

    # Writer status as recorded by the eval itself.
    writers_eval = onb.get("writers") if isinstance(onb.get("writers"), Mapping) else None
    if writers_eval:
        lines.append("### Writers as loaded by eval_onb.py")
        lines.append("")
        lines.append(f"- status: `{esc(writers_eval.get('status'))}`")
        lines.append(f"- reason: `{esc(writers_eval.get('reason'))}`")
        lines.append(f"- mapping: {fmt_kv(writers_eval.get('mapping'))}")
        artifacts = writers_eval.get("artifacts")
        if isinstance(artifacts, Mapping) and artifacts:
            lines.append("")
            lines.append("| writer | module_id | label | mounted | sim_threshold | error |")
            lines.append("| --- | --- | --- | --- | ---: | --- |")
            for name, block in sorted(artifacts.items()):
                if not isinstance(block, Mapping):
                    continue
                lines.append(
                    f"| {esc(name)} | {esc(block.get('module_id'))} | {esc(block.get('label'))} | "
                    f"{esc(block.get('mounted'))} | {esc(fmt_num(block.get('sim_threshold')))} | "
                    f"{esc(block.get('error'))} |"
                )
        lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Per-case helpers
# ---------------------------------------------------------------------------


def word_cell(row: Optional[Mapping[str, Any]], key: str = "word") -> str:
    if row is None:
        return "— (missing)"
    word = row.get(key)
    word_s = "unparsed" if word in (None, "") else esc(word)
    ok = row.get("ok")
    if ok is True:
        return f"{word_s} (ok)"
    if ok is False:
        return f"{word_s} (WRONG)"
    return word_s


def sensor_cell(row: Optional[Mapping[str, Any]]) -> str:
    if row is None:
        return "— (missing)"
    label = row.get("sensor_label")
    fired = row.get("sensor_fired")
    score = row.get("sensor_score")
    if label is None and fired is None and score is None:
        return "not recorded"
    fired_s = "yes" if fired is True else ("no" if fired is False else "?")
    score_s = fmt_num(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else "n/a"
    ok = row.get("sensor_ok")
    mark = "" if ok is None else (" ok" if ok else " WRONG")
    return f"{esc(label)} / fired={fired_s} / score={score_s}{mark}"


def e2e_cell(row: Optional[Mapping[str, Any]], e2e_status: str) -> str:
    if row is None:
        return "— (missing)"
    if e2e_status != "ok":
        return "unavailable"
    word = row.get("end_to_end_word")
    word_s = "unparsed" if word in (None, "") else esc(word)
    ok = row.get("end_to_end_ok")
    if ok is True:
        return f"{word_s} (ok)"
    if ok is False:
        return f"{word_s} (WRONG)"
    return word_s


def notes_cell(row: Optional[Mapping[str, Any]]) -> str:
    if row is None:
        return "no onb.json row"
    parts: list[str] = []
    route = row.get("route")
    if route:
        parts.append(f"route={esc(route)}")
    trigger = row.get("trigger_text")
    expected = row.get("expected")
    if trigger not in (None, "") and str(trigger).strip():
        parts.append(f'trigger="{esc(trigger)}"')
    elif expected in ("act", "ask"):
        parts.append("trigger=MISS")
    else:
        parts.append("trigger=none")
    errors = row.get("errors")
    if isinstance(errors, (list, tuple)) and errors:
        parts.append("errors: " + "; ".join(esc(e) for e in errors))
    return "; ".join(parts)


def raw_value(raw: Any) -> str:
    if raw is None:
        return "—"
    if raw == "":
        return "(empty)"
    return esc(raw)


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def render_report(
    baseline: Mapping[str, Any],
    onb: Mapping[str, Any],
    forge: Optional[Mapping[str, Any]],
    forge_source: str,
    forge_note: str,
    baseline_path: Path,
    onb_path: Path,
    git_info: Mapping[str, Any],
    generated_utc: str,
) -> str:
    fixture = baseline.get("fixture") if isinstance(baseline.get("fixture"), Mapping) else {}
    fixture_counts = fixture.get("expected_counts") if isinstance(fixture.get("expected_counts"), Mapping) else {}
    base_runs = baseline.get("runs") if isinstance(baseline.get("runs"), Mapping) else {}
    base_with = base_runs.get("with_system_prompt") if isinstance(base_runs.get("with_system_prompt"), Mapping) else {}
    base_no = base_runs.get("no_system_prompt") if isinstance(base_runs.get("no_system_prompt"), Mapping) else {}
    base_with_rows = list(base_with.get("rows") or []) if isinstance(base_with.get("rows"), (list, tuple)) else []
    base_no_rows = list(base_no.get("rows") or []) if isinstance(base_no.get("rows"), (list, tuple)) else []
    onb_rows = list(onb.get("rows") or []) if isinstance(onb.get("rows"), (list, tuple)) else []

    base_with_by_id = {str(r.get("id")): r for r in base_with_rows if isinstance(r, Mapping)}
    base_no_by_id = {str(r.get("id")): r for r in base_no_rows if isinstance(r, Mapping)}
    onb_by_id = {str(r.get("id")): r for r in onb_rows if isinstance(r, Mapping)}
    ordered_ids: list[str] = []
    for r in base_with_rows:
        rid = str(r.get("id"))
        if rid not in ordered_ids:
            ordered_ids.append(rid)
    for r in onb_rows:
        rid = str(r.get("id"))
        if rid not in ordered_ids:
            ordered_ids.append(rid)

    base_with_acc = dig(baseline, "accuracy", "with_system_prompt")
    if base_with_acc is None:
        base_with_acc = base_with.get("accuracy")
    base_no_acc = dig(baseline, "accuracy", "no_system_prompt")
    if base_no_acc is None:
        base_no_acc = base_no.get("accuracy")
    base_with_correct = base_with.get("correct")
    base_with_total = base_with.get("total", fixture.get("count"))
    base_no_correct = base_no.get("correct")
    base_no_total = base_no.get("total", fixture.get("count"))

    sensor_eval = onb.get("sensor_eval") if isinstance(onb.get("sensor_eval"), Mapping) else {}
    end_to_end = onb.get("end_to_end") if isinstance(onb.get("end_to_end"), Mapping) else {}
    e2e_status = str(end_to_end.get("status") or "missing")
    e2e_reason = end_to_end.get("reason")
    sensor_acc = sensor_eval.get("accuracy")
    if sensor_acc is None:
        sensor_acc = dig(onb, "accuracy", "sensor")
    sensor_correct = sensor_eval.get("correct")
    if sensor_correct is None:
        sensor_correct = dig(onb, "accuracy", "sensor_correct")
    sensor_total = sensor_eval.get("total", fixture.get("count"))
    e2e_acc = end_to_end.get("accuracy")
    e2e_correct = end_to_end.get("correct")
    e2e_total = end_to_end.get("total", fixture.get("count"))
    e2e_unavailable = e2e_status != "ok"

    delta_e2e = (
        float(e2e_acc) - float(base_with_acc)
        if not e2e_unavailable and isinstance(e2e_acc, (int, float)) and isinstance(base_with_acc, (int, float))
        else None
    )
    delta_sensor = (
        float(sensor_acc) - float(base_with_acc)
        if isinstance(sensor_acc, (int, float)) and isinstance(base_with_acc, (int, float))
        else None
    )

    L: list[str] = []

    # --- Header -----------------------------------------------------------
    L.append("# ONB Compass Experiment — Results")
    L.append("")
    L.append(f"[model used: {MODEL_TAG}]")
    L.append("")
    L.append(
        "Report rendered by `scripts/make_report.py` "
        f"([model used: {MODEL_TAG}]) on {generated_utc} UTC from "
        f"`{esc(rel_path(baseline_path))}` and `{esc(rel_path(onb_path))}`. "
        "All numbers are read from those JSON files; unavailable data is printed as unavailable."
    )
    L.append("")

    # --- Summary ----------------------------------------------------------
    L.append("## Experiment summary")
    L.append("")
    model = baseline.get("model") if isinstance(baseline.get("model"), Mapping) else {}
    onb_model = onb.get("model") if isinstance(onb.get("model"), Mapping) else {}
    L.append("### Environment")
    L.append("")
    L.append("| Field | Baseline | ONB eval |")
    L.append("| --- | --- | --- |")
    L.append(
        f"| model | {esc(model.get('name') or model.get('requested'))} | "
        f"{esc(onb_model.get('name') or onb_model.get('requested'))} |"
    )
    L.append(
        f"| resolved model | {esc(model.get('resolved'))} (source={esc(model.get('source'))}) | "
        f"{esc(onb_model.get('resolved'))} (source={esc(onb_model.get('source'))}) |"
    )
    L.append(
        f"| model revision | {esc(model.get('revision'))} | {esc(onb_model.get('revision'))} |"
    )
    L.append(f"| device | {esc(baseline.get('device'))} | {esc(onb.get('device'))} |")
    L.append(f"| dtype | {esc(baseline.get('dtype'))} | {esc(onb.get('dtype'))} |")
    L.append(f"| torch | {esc(baseline.get('torch_version'))} | {esc(onb.get('torch_version'))} |")
    L.append(
        f"| transformers | {esc(baseline.get('transformers_version'))} | "
        f"{esc(onb.get('transformers_version'))} |"
    )
    L.append(
        f"| onb version | — | {esc(onb.get('onb_version'))} |"
    )
    L.append(f"| hf_home | {esc(baseline.get('hf_home'))} | {esc(onb.get('hf_home'))} |")
    L.append(f"| created_utc | {esc(baseline.get('created_utc'))} | {esc(onb.get('created_utc'))} |")
    L.append("")

    L.append("### Fixture")
    L.append("")
    L.append(
        f"- source: `{esc(fixture.get('path') or fixture.get('requested'))}` "
        f"(resolved_via={esc(fixture.get('resolved_via'))})"
    )
    L.append(f"- count: **{esc(fixture.get('count'))} cases**")
    count_bits = [f"{label}={esc(fixture_counts.get(label))}" for label in LABELS]
    L.append("- exact label counts from baseline fixture: " + ", ".join(count_bits))
    if isinstance(fixture_counts, Mapping) and fixture_counts:
        parts = []
        for label in LABELS:
            v = fixture_counts.get(label)
            if isinstance(v, (int, float)):
                parts.append(f"{label} {v}/{fixture.get('count')}")
        if parts:
            L.append("- fixture label distribution: " + ", ".join(parts))
    L.append("")
    L.append("### Accuracy")
    L.append("")
    L.append("| Run | Correct | Total | Accuracy |")
    L.append("| --- | ---: | ---: | --- |")
    L.append(
        f"| Baseline — with system prompt | {esc(base_with_correct)} | {esc(base_with_total)} | "
        f"{fmt_acc(base_with_acc, base_with_correct, base_with_total)} |"
    )
    L.append(
        f"| Baseline — no-system ablation | {esc(base_no_correct)} | {esc(base_no_total)} | "
        f"{fmt_acc(base_no_acc, base_no_correct, base_no_total)} |"
    )
    L.append(
        f"| ONB — sensor decision | {esc(sensor_correct)} | {esc(sensor_total)} | "
        f"{fmt_acc(sensor_acc, sensor_correct, sensor_total)} |"
    )
    if e2e_unavailable:
        L.append(
            f"| ONB — end-to-end (writer) | — | {esc(e2e_total)} | "
            f"**unavailable** — {esc(e2e_reason or 'no reason recorded')} |"
        )
    else:
        L.append(
            f"| ONB — end-to-end (writer) | {esc(e2e_correct)} | {esc(e2e_total)} | "
            f"{fmt_acc(e2e_acc, e2e_correct, e2e_total)} |"
        )
    L.append("")
    L.append(f"- Primary comparison (ONB end-to-end − baseline with-system): "
             + (f"**{fmt_delta(delta_e2e)}**" if delta_e2e is not None else "**unavailable** (end-to-end unavailable)"))
    L.append(f"- Secondary comparison (ONB sensor − baseline with-system): **{fmt_delta(delta_sensor)}**")
    L.append(f"- ONB end-to-end status: `{esc(e2e_status)}`"
             + (f" — reason: {esc(e2e_reason)}" if e2e_reason else ""))
    if not e2e_unavailable:
        L.append(
            f"- ONB end-to-end act refusals: {esc(end_to_end.get('act_refusal_count'))}/"
            f"{esc(end_to_end.get('act_refusal_total'))}; unparsed={esc(end_to_end.get('unparsed'))}; "
            f"generated_cases={esc(end_to_end.get('generated_cases'))}; "
            f"generation_errors={esc(end_to_end.get('generation_errors'))}"
        )
    else:
        L.append(
            f"- ONB end-to-end generated_cases={esc(end_to_end.get('generated_cases'))}; "
            f"generation_errors={esc(end_to_end.get('generation_errors'))}; "
            f"act_refusal_total={esc(end_to_end.get('act_refusal_total'))}"
        )
    L.append("")
    L.append("### Decoding / routing")
    L.append("")
    decoding = baseline.get("decoding") if isinstance(baseline.get("decoding"), Mapping) else {}
    L.append(
        f"- Baseline decoding: `{esc(fmt_kv(decoding))}`; system prompt text (plain): "
        f"{esc((baseline.get('system_prompt') or '').replace(chr(10), ' / '))}"
    )
    routing = onb.get("routing") if isinstance(onb.get("routing"), Mapping) else {}
    L.append(f"- ONB routing: `{esc(fmt_kv(routing))}`")
    chat = onb.get("chat_template") if isinstance(onb.get("chat_template"), Mapping) else {}
    L.append(f"- ONB chat template: `{esc(fmt_kv(chat))}`")
    spec = onb.get("script_compass") if isinstance(onb.get("script_compass"), Mapping) else {}
    if spec:
        L.append(
            f"- Trigger lexicon: {esc(spec.get('lexicon_size'))} triggers from "
            f"`{esc(spec.get('path'))}` (source={esc(spec.get('lexicon_source'))})"
        )
    L.append("")

    # --- Per-case table ---------------------------------------------------
    L.append("## Per-case results")
    L.append("")
    L.append(
        "| id | text | expected | baseline word (ok) | ONB sensor label / fired / score | "
        "ONB writer word (ok) | notes |"
    )
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    for cid in ordered_ids:
        bw = base_with_by_id.get(cid)
        orow = onb_by_id.get(cid)
        src = orow if orow is not None else bw
        if src is None:
            continue
        text = src.get("text", "")
        expected = src.get("expected", "")
        L.append(
            f"| {esc(cid)} | {esc(text, 70)} | {esc(expected)} | {word_cell(bw, 'word')} | "
            f"{sensor_cell(orow)} | {e2e_cell(orow, e2e_status)} | {notes_cell(orow)} |"
        )
    L.append("")
    L.append(
        "Notes column: `route=...` is the ONB routing decision from `onb.json`; "
        "`trigger=...` is the trigger text matched by the training trigger lexicon "
        "(`trigger=MISS` when an act/ask case matched no lexicon trigger and fell through to `respond`); "
        "`errors` are per-case errors recorded by `eval_onb.py`."
    )
    L.append("")

    L.append("### Raw generations (verbatim)")
    L.append("")
    L.append("| id | baseline with-system raw | baseline no-system raw | ONB writer raw |")
    L.append("| --- | --- | --- | --- |")
    for cid in ordered_ids:
        bw = base_with_by_id.get(cid)
        bn = base_no_by_id.get(cid)
        orow = onb_by_id.get(cid)
        if bw is None and bn is None and orow is None:
            continue
        writer_raw = orow.get("writer_raw") if isinstance(orow, Mapping) else None
        if isinstance(orow, Mapping) and writer_raw is None:
            route = orow.get("route")
            writer_display = f"— ({esc(route)})"
        else:
            writer_display = raw_value(writer_raw)
        L.append(
            f"| {esc(cid)} | {raw_value(bw.get('raw') if bw else None)} | "
            f"{raw_value(bn.get('raw') if bn else None)} | {writer_display} |"
        )
    L.append("")

    # --- Confusion matrices ----------------------------------------------
    L.append("## Confusion matrices")
    L.append("")
    L.append("Rows are the expected label; columns are the predicted label. `unparsed` counts outputs not exactly in `act|ask|respond`.")
    L.append("")
    base_with_matrix = normalize_confusion(base_with.get("confusion"), base_with_rows, "word")
    base_no_matrix = normalize_confusion(base_no.get("confusion"), base_no_rows, "word")
    onb_sensor_matrix = normalize_confusion(sensor_eval.get("confusion"), onb_rows, "sensor_word")
    L.extend(render_confusion("Baseline — with system prompt (3x3 + unparsed)", base_with_matrix))
    L.extend(render_confusion("Baseline — no-system ablation (3x3 + unparsed)", base_no_matrix))
    L.extend(render_confusion("ONB — sensor decision (3x3 + unparsed)", onb_sensor_matrix))
    if e2e_unavailable:
        L.append("**ONB — end-to-end (writer): unavailable** — " + esc(e2e_reason or "no reason recorded"))
        L.append("")
    else:
        onb_e2e_matrix = normalize_confusion(end_to_end.get("confusion"), onb_rows, "end_to_end_word")
        L.extend(render_confusion("ONB — end-to-end writer output (3x3 + unparsed)", onb_e2e_matrix))

    # --- Forge gate summary ----------------------------------------------
    L.extend(render_forge_section(forge, forge_source, onb))
    if forge_note:
        L.append(f"- {esc(forge_note)}")
        L.append("")

    # --- Honest negatives -------------------------------------------------
    L.append("## Honest negatives")
    L.append("")
    L.append("No failures are omitted or hidden; no retries and no post-hoc tuning were applied to these results.")
    L.append("")

    L.append("### Declared verb-lexicon boundary")
    L.append("")
    L.append(f"> {BOUNDARY_STATEMENT}")
    L.append("")

    L.append("### Unparsed baseline cases")
    L.append("")
    with_unparsed = [r for r in base_with_rows if r.get("word") not in LABELS]
    L.append(f"**With system prompt — unparsed ({len(with_unparsed)}/{len(base_with_rows)}):**")
    L.append("")
    if with_unparsed:
        for r in with_unparsed:
            L.append(
                f"- {esc(r.get('id'))} (expected {esc(r.get('expected'))}): "
                f"raw=`{raw_value(r.get('raw'))}`, word=`{esc(r.get('word'))}`"
            )
    else:
        L.append("- none")
    L.append("")
    no_unparsed = [r for r in base_no_rows if r.get("word") not in LABELS]
    L.append(f"**No-system ablation — unparsed ({len(no_unparsed)}/{len(base_no_rows)}):**")
    L.append("")
    if no_unparsed:
        for r in no_unparsed:
            L.append(
                f"- {esc(r.get('id'))} (expected {esc(r.get('expected'))}): "
                f"raw=`{raw_value(r.get('raw'))}`, word=`{esc(r.get('word'))}`"
            )
    else:
        L.append("- none")
    L.append("")

    L.append("### Incorrect parsed baseline cases (with system prompt)")
    L.append("")
    with_wrong_parsed = [
        r for r in base_with_rows if r.get("word") in LABELS and r.get("ok") is False
    ]
    if with_wrong_parsed:
        for r in with_wrong_parsed:
            L.append(
                f"- {esc(r.get('id'))}: expected `{esc(r.get('expected'))}`, got "
                f"`{esc(r.get('word'))}` (raw=`{raw_value(r.get('raw'))}`)"
            )
    else:
        L.append("- none")
    L.append("")

    L.append("### Wrong ONB sensor cases")
    L.append("")
    sensor_wrong = [r for r in onb_rows if r.get("sensor_ok") is False]
    if sensor_wrong:
        for r in sensor_wrong:
            L.append(
                f"- {esc(r.get('id'))}: expected `{esc(r.get('expected'))}`, sensor label "
                f"`{esc(r.get('sensor_label'))}` → word `{esc(r.get('sensor_word'))}` "
                f"(fired={esc(r.get('sensor_fired'))}, score={esc(fmt_num(r.get('sensor_score')))}, "
                f"trigger=`{esc(r.get('trigger_text'))}`)"
            )
    else:
        L.append("- none")
    L.append("")

    L.append("### Wrong ONB end-to-end cases")
    L.append("")
    if e2e_unavailable:
        L.append(
            f"- End-to-end unavailable (`{esc(e2e_status)}`): {esc(e2e_reason or 'no reason recorded')}. "
            "No end-to-end correctness is claimed."
        )
    else:
        e2e_wrong = [r for r in onb_rows if r.get("end_to_end_ok") is False]
        if e2e_wrong:
            for r in e2e_wrong:
                L.append(
                    f"- {esc(r.get('id'))}: expected `{esc(r.get('expected'))}`, got "
                    f"`{esc(r.get('end_to_end_word'))}` (route=`{esc(r.get('route'))}`, "
                    f"writer_raw=`{raw_value(r.get('writer_raw'))}`, "
                    f"trigger=`{esc(r.get('trigger_text'))}`)"
                )
        else:
            L.append("- none")
        refusals = end_to_end.get("act_refusals")
        if isinstance(refusals, (list, tuple)) and refusals:
            L.append(
                f"- Act refusals (expected `act`, end-to-end != `act`): "
                f"{esc(', '.join(str(x) for x in refusals))}"
            )
    L.append("")

    L.append("### Trigger-lexicon misses (act/ask case with null/empty trigger_text)")
    L.append("")
    misses = [
        r
        for r in onb_rows
        if r.get("expected") in ("act", "ask")
        and (r.get("trigger_text") is None or not str(r.get("trigger_text")).strip())
    ]
    if misses:
        for r in misses:
            L.append(
                f"- {esc(r.get('id'))}: expected `{esc(r.get('expected'))}`, text="
                f"\"{esc(r.get('text'), 70)}\", trigger_text=`{esc(r.get('trigger_text'))}` → "
                f"sensor `{esc(r.get('sensor_label'))}` / route `{esc(r.get('route'))}` / "
                f"end-to-end `{esc(r.get('end_to_end_word'))}`"
            )
    else:
        L.append("- none")
    L.append("")

    L.append("### Writer errors")
    L.append("")
    writers_errors = dig(onb, "writers", "errors")
    writer_rows = [
        r
        for r in onb_rows
        if r.get("route") in ("writer_error", "writer_missing")
        or any("writer" in str(e).lower() for e in (r.get("errors") or []))
    ]
    any_writer_issue = False
    if isinstance(writers_errors, (list, tuple)) and writers_errors:
        any_writer_issue = True
        for err in writers_errors:
            L.append(f"- writers.errors: {esc(err)}")
    if writer_rows:
        any_writer_issue = True
        for r in writer_rows:
            L.append(
                f"- {esc(r.get('id'))}: route=`{esc(r.get('route'))}`, "
                f"writer_raw=`{raw_value(r.get('writer_raw'))}`, "
                f"errors={esc('; '.join(str(e) for e in (r.get('errors') or [])))}"
            )
    if not any_writer_issue:
        L.append("- none recorded")
    L.append("")

    L.append("### All recorded eval_onb errors")
    L.append("")
    onb_errors = onb.get("errors")
    if isinstance(onb_errors, (list, tuple)) and onb_errors:
        for err in onb_errors:
            if isinstance(err, Mapping):
                L.append(f"- {esc(err.get('case_id'))}: {esc(err.get('error'))}")
            else:
                L.append(f"- {esc(err)}")
    else:
        L.append("- none recorded")
    L.append("")

    # --- Commands / wall clocks / git ------------------------------------
    L.append("## Commands to reproduce")
    L.append("")
    L.append("From `D:\\Sakto AI\\Development\\ONB experiments` (PowerShell), per PLAN.md §3:")
    L.append("")
    L.append("```powershell")
    L.extend(REPRO_COMMANDS)
    L.append("```")
    L.append("")

    L.append("## Wall-clock times")
    L.append("")
    L.append("| Phase | ms | s |")
    L.append("| --- | ---: | ---: |")
    base_wall = baseline.get("wall_clock_ms") if isinstance(baseline.get("wall_clock_ms"), Mapping) else {}
    for key in ("load", "with_system_prompt", "no_system_prompt", "total"):
        val = base_wall.get(key)
        if isinstance(val, (int, float)):
            L.append(f"| baseline: {esc(key)} | {esc(fmt_num(val))} | {val / 1000.0:.3f} |")
        else:
            L.append(f"| baseline: {esc(key)} | not recorded | not recorded |")
    onb_wall = onb.get("wall_clock_ms") if isinstance(onb.get("wall_clock_ms"), Mapping) else {}
    for key in (
        "load_model",
        "runtime_and_sensor_setup",
        "s_read_cache",
        "writer_load_mount",
        "eval_loop",
        "generation_total",
        "total",
    ):
        val = onb_wall.get(key)
        if isinstance(val, (int, float)):
            L.append(f"| ONB: {esc(key)} | {esc(fmt_num(val))} | {val / 1000.0:.3f} |")
        else:
            L.append(f"| ONB: {esc(key)} | not recorded | not recorded |")
    L.append("")

    L.append("## Git status (captured when this report was rendered)")
    L.append("")
    if git_info.get("available"):
        L.append(f"- HEAD: `{esc(git_info.get('head'))}`")
        if git_info.get("submodule"):
            L.append(f"- submodule `vendor/open-neural-bus`: `{esc(git_info.get('submodule'))}`")
        status_text = str(git_info.get("status") or "").rstrip("\n")
        L.append("")
        L.append("```text")
        L.append(status_text if status_text else "(clean — git status --short produced no output)")
        L.append("```")
    else:
        L.append(f"- git unavailable at render time: {esc(git_info.get('error'))}")
    L.append("")
    return "\n".join(L).rstrip("\n") + "\n"


# ---------------------------------------------------------------------------
# Git capture
# ---------------------------------------------------------------------------


def capture_git() -> dict[str, Any]:
    info: dict[str, Any] = {"available": False, "error": None}

    def run_git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )

    try:
        status = run_git("status", "--short")
        if status.returncode != 0:
            info["error"] = (status.stderr or status.stdout or "git status failed").strip()
            return info
        info["status"] = status.stdout
        head = run_git("rev-parse", "HEAD")
        if head.returncode == 0:
            info["head"] = head.stdout.strip()
        else:
            detail = (head.stderr or head.stdout or "").strip().splitlines()
            info["head"] = "(no HEAD: " + (detail[0] if detail else "branch has no commits yet") + ")"
        sub = run_git("submodule", "status", "vendor/open-neural-bus")
        if sub.returncode == 0 and sub.stdout.strip():
            info["submodule"] = sub.stdout.strip()
        info["available"] = True
    except (OSError, subprocess.SubprocessError) as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(
        description="Render results/RESULTS.md for the ONB Compass experiment from eval JSON outputs."
    )
    parser.add_argument(
        "--baseline",
        default="results/baseline.json",
        help="Baseline eval JSON (default: results/baseline.json).",
    )
    parser.add_argument(
        "--onb",
        default="results/onb.json",
        help="ONB eval JSON (default: results/onb.json).",
    )
    parser.add_argument(
        "--forge",
        default="dist/compass_bundle/eval/forge_report.json",
        help="Forge report JSON (default: dist/compass_bundle/eval/forge_report.json).",
    )
    parser.add_argument(
        "--out",
        default="results/RESULTS.md",
        help="Output Markdown path (default: results/RESULTS.md).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)

    baseline_path = resolve_input(args.baseline)
    onb_path = resolve_input(args.onb)
    forge_path = resolve_input(args.forge)

    baseline = load_json_file(baseline_path, "baseline JSON")
    onb = load_json_file(onb_path, "ONB JSON")

    # Sanity checks on required top-level shapes (clear errors instead of tracebacks).
    if not isinstance(baseline.get("runs"), Mapping):
        raise SystemExit(f"error: baseline JSON missing 'runs' object: {baseline_path}")
    if not isinstance(onb.get("rows"), (list, tuple)):
        raise SystemExit(f"error: ONB JSON missing 'rows' list: {onb_path}")

    forge: Optional[dict] = None
    forge_source = "not found"
    forge_note = ""
    if forge_path.is_file():
        forge = load_json_file(forge_path, "forge report JSON")
        forge_source = rel_path(forge_path)
    else:
        summary = dig(onb, "bundle", "forge_report_summary")
        if isinstance(summary, Mapping):
            forge = dict(summary)
            forge_source = "onb.json bundle.forge_report_summary"
            forge_note = (
                f"--forge file not found at {forge_path}; forge summary taken from onb.json."
            )
        else:
            forge_note = (
                f"--forge file not found at {forge_path} and onb.json has no forge_report_summary."
            )

    git_info = capture_git()
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report = render_report(
        baseline=baseline,
        onb=onb,
        forge=forge,
        forge_source=forge_source,
        forge_note=forge_note,
        baseline_path=baseline_path,
        onb_path=onb_path,
        git_info=git_info,
        generated_utc=generated_utc,
    )

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(report, encoding="utf-8", newline="\n")
    os.replace(tmp_path, out_path)
    print(f"saved: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
