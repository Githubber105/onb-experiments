# [model used: opencode-go/deepseek-v4.1-flash]
"""ONB end-to-end evaluation for the Ramidus Compass 20-case fixture.

PLAN.md steps 1-3 and step 9:

- Load the forged bundle (``host_profile.pt``, ``sensors/compass_intent.pt`` via
  ``SpanSensorBuild.load``, ``writers/compass_act`` + ``writers/compass_ask`` via
  ``onb.cartridge.load_nmod``) and mount the writers on an ``ONBRuntime`` built
  exactly like the ONB examples: Qwen2.5-1.5B-Instruct in fp16 on CUDA / fp32 on
  CPU with the ChatML prompt formatter (``make_prompt_formatter(tokenizer,
  use_chat_template=True)``), matching ``onb forge`` with ``chat_template: auto``.
- Per case (raw fixture text):
  1. Cache the Slot-0 ``S_read`` bus activation with
     ``examples.cad_copilot.build_student.cache_s_read_bus`` (the same feature
     path the forge used to compile the sensor).
  2. Find the sensor trigger span in the RAW prompt using the training trigger
     lexicon extracted from the forged sensor's ACT/ASK examples in
     ``compass/forge_spec.yaml`` (earliest match, longest on tie, word-boundary
     case-insensitive regex; the rule used by ``onb.server`` / capability-router
     ``sensors.find_trigger_span``). No match -> empty token indices -> the
     sensor returns its closed label ``RESPOND`` with ``fired=False``.
  3. Map the character span to token indices with
     ``span_token_indices_for_prompt(tokenizer, prompt, [span],
     use_chat_template=True)`` and read the sensor:
     ``sensor.read(feature, indices)`` -> label/fired/score/confidence.
  4. Deterministic end-to-end routing: sensor fired with label ACT/ASK -> force
     ONLY the matching writer cartridge (``mode="eval"`` + ``write_latch`` +
     forced module, mirroring ``examples/cad_copilot/run_cad_eval.py:
     _generate_with_writer``) and greedily decode up to 8 tokens; parse the
     first lowercase word. Gate closed / no fire -> ``respond``
     (IDLE_PASSTHROUGH, no generation).
- Writes ``results/onb.json`` with metadata (bundle, host profile, forge report
  summary, device/dtype, torch/transformers versions, model source/revision,
  wall-clock ms), sensor and end-to-end accuracy, act refusal count, unparsed
  count, 3x3 (+unparsed) confusion matrices and per-case rows.

If the writer emit path cannot be loaded, the sensor evaluation still runs and
``end_to_end.status`` is recorded as ``"unavailable"`` with the exact error (no
fabricated end-to-end numbers).

Usage (from ``ONB experiments``):
    uv run python scripts/eval_onb.py --bundle dist/compass_bundle \\
        --cases fixtures/compass-20.json --script-compass compass/forge_spec.yaml \\
        --model models/Qwen2.5-1.5B-Instruct --device cuda --out results/onb.json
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
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
VENDOR_ONB = ROOT / "vendor" / "open-neural-bus"
if VENDOR_ONB.is_dir() and str(VENDOR_ONB) not in sys.path:
    sys.path.insert(0, str(VENDOR_ONB))

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LOCAL_MODEL_DIR = ROOT / "models" / "Qwen2.5-1.5B-Instruct"
FALLBACK_FIXTURE = Path(
    r"D:\Sakto AI\Development\devbrain\analysis\model-search-2026-12-07\fixtures\compass-20.json"
)

LABELS = ("act", "ask", "respond")
STOP_MARKERS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|eot_id|>")
_PUNCT = ".,!?;:\"'`()[]{}<>*_~-\u2013\u2014\u2026/\\|"
MAX_NEW_TOKENS = 8
MODEL_TAG = "opencode-go/deepseek-v4.1-flash"

try:
    import torch
except ImportError as _exc:  # pragma: no cover - environment guard
    torch = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR: Optional[BaseException] = _exc
else:
    _TORCH_IMPORT_ERROR = None


# ---------------------------------------------------------------------------
# Small pure-python helpers
# ---------------------------------------------------------------------------


def parse_word(raw: str) -> str:
    """Strip stop markers, lowercase, first whitespace token, trim punctuation -> label."""
    cleaned = str(raw or "")
    for marker in STOP_MARKERS:
        cleaned = cleaned.replace(marker, " ")
    cleaned = cleaned.strip().lower()
    if not cleaned:
        return "unparsed"
    first = cleaned.split()[0].strip(_PUNCT)
    return first if first in LABELS else "unparsed"


def sensor_label_to_word(label: Any) -> str:
    """Map sensor labels (ACT/ASK/RESPOND) to routing words (act/ask/respond)."""
    if label is None:
        return "unparsed"
    text = str(label).strip().lower()
    return text if text in LABELS else "unparsed"


def build_confusion(rows: Sequence[Mapping[str, Any]], pred_key: str) -> dict[str, Any]:
    """Expected-row x predicted-column matrix with an explicit ``unparsed`` bucket."""
    columns = list(LABELS) + ["unparsed"]
    matrix = {exp: {col: 0 for col in columns} for exp in LABELS}
    for row in rows:
        exp = str(row.get("expected", ""))
        if exp not in matrix:
            continue
        got = row.get(pred_key)
        got = got if got in LABELS else "unparsed"
        matrix[exp][got] += 1
    unparsed_by_expected = {exp: matrix[exp]["unparsed"] for exp in LABELS}
    return {
        "labels": list(LABELS),
        "columns": columns,
        "rows_expected_cols_predicted": matrix,
        "unparsed_by_expected": unparsed_by_expected,
        "unparsed": sum(unparsed_by_expected.values()),
    }


def load_cases(cases_arg: str) -> tuple[list[dict[str, str]], Path, str]:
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
    cases: list[dict[str, str]] = []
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
    # 3. Hugging Face repo id (HF_HOME cache / network fallback).
    if re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", model_arg):
        return model_arg, "hf", False
    raise SystemExit(f"error: model not found locally and not a Hugging Face repo id: {model_arg}")


def resolve_input_path(arg: str) -> Path:
    """Resolve an input path against cwd first, then the experiment root."""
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


def _rel(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except (ValueError, OSError):
        return str(path)


def _load_json_if_exists(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Trigger lexicon (from compass/forge_spec.yaml) and span matching
# ---------------------------------------------------------------------------


def _dedupe_triggers(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        frag = " ".join(str(item).split()).strip()
        if not frag:
            continue
        key = frag.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(frag)
    out.sort(key=lambda s: (-len(s), s.casefold()))
    return out


def _sensor_triggers_from_forge_spec(spec_path: Path, sensor_name: str) -> list[str]:
    from onb.forge import load_spec

    spec = load_spec(spec_path)
    sensors = list(getattr(spec, "sensors", ()) or ())
    chosen = None
    for sensor in sensors:
        if str(getattr(sensor, "name", "")) == sensor_name:
            chosen = sensor
            break
    if chosen is None and len(sensors) == 1:
        chosen = sensors[0]
    if chosen is None:
        names = [str(getattr(s, "name", "")) for s in sensors]
        raise ValueError(f"sensor {sensor_name!r} not found in spec sensors {names}")
    active = {str(label) for label in (getattr(chosen, "active_labels", ()) or ())}
    triggers: list[str] = []
    for ex in getattr(chosen, "examples", ()) or ():
        label = str(getattr(ex, "label", ""))
        if active and label not in active:
            continue
        text = str(getattr(ex, "text", ""))
        for span in getattr(ex, "spans", ()) or ():
            try:
                start, end = int(span[0]), int(span[1])
            except (TypeError, ValueError, IndexError):
                continue
            frag = text[start:end]
            if frag.strip():
                triggers.append(frag)
    return _dedupe_triggers(triggers)


def _sensor_triggers_from_raw_yaml(spec_path: Path, sensor_name: str) -> list[str]:
    import yaml

    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("spec YAML is not a mapping")
    sensors_raw = raw.get("sensors")
    blocks: list[Any] = []
    if isinstance(sensors_raw, Mapping):
        if sensor_name in sensors_raw:
            blocks = [sensors_raw[sensor_name]]
        else:
            blocks = list(sensors_raw.values())
    elif isinstance(sensors_raw, (list, tuple)):
        named = [
            b for b in sensors_raw
            if isinstance(b, Mapping) and str(b.get("name", "")) == sensor_name
        ]
        blocks = named or list(sensors_raw)
    if not blocks:
        raise ValueError("spec YAML has no sensors block")
    triggers: list[str] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, str):
            for match in re.finditer(r"\[SPAN\](.*?)\[/SPAN\]", obj, flags=re.S):
                frag = match.group(1)
                if frag.strip():
                    triggers.append(frag)
        elif isinstance(obj, Mapping):
            for value in obj.values():
                _walk(value)
        elif isinstance(obj, (list, tuple)):
            for value in obj:
                _walk(value)

    for block in blocks:
        _walk(block)
    return _dedupe_triggers(triggers)


def load_trigger_lexicon(spec_path: Path, sensor_name: str) -> tuple[list[str], str]:
    """Extract all ACT/ASK trigger texts for the sensor from the forge spec."""
    errors: list[str] = []
    try:
        triggers = _sensor_triggers_from_forge_spec(spec_path, sensor_name)
        if triggers:
            return triggers, "onb.forge.load_spec"
        errors.append("onb.forge.load_spec: no triggers extracted")
    except Exception as exc:  # noqa: BLE001 - fall back to raw YAML scan
        errors.append(f"onb.forge.load_spec: {type(exc).__name__}: {exc}")
    try:
        triggers = _sensor_triggers_from_raw_yaml(spec_path, sensor_name)
        if triggers:
            return triggers, "yaml-fallback"
        errors.append("yaml-fallback: no triggers extracted")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"yaml-fallback: {type(exc).__name__}: {exc}")
    raise RuntimeError("; ".join(errors))


def compile_trigger_patterns(triggers: Sequence[str]) -> list[tuple[str, re.Pattern[str]]]:
    """Word-boundary case-insensitive patterns (whitespace-normalized, like ONB server)."""
    out: list[tuple[str, re.Pattern[str]]] = []
    for trigger in triggers:
        parts = trigger.split()
        if not parts:
            continue
        body = r"\s+".join(re.escape(part) for part in parts)
        out.append((trigger, re.compile(r"(?<!\w)" + body + r"(?!\w)", re.IGNORECASE)))
    return out


def find_trigger_span(
    prompt: str, patterns: Sequence[tuple[str, re.Pattern[str]]]
) -> Optional[tuple[int, int]]:
    """Earliest match, longest on tie, deterministic lexical tie-break."""
    best_key: Optional[tuple[int, int, str]] = None
    best_span: Optional[tuple[int, int]] = None
    for trigger, pattern in patterns:
        match = pattern.search(prompt)
        if match is None:
            continue
        start, end = match.span()
        key = (start, -(end - start), trigger.casefold())
        if best_key is None or key < best_key:
            best_key = key
            best_span = (start, end)
    return best_span


# ---------------------------------------------------------------------------
# Bundle artifact resolution
# ---------------------------------------------------------------------------


def resolve_sensor_artifact(
    bundle_dir: Path, manifest: Any
) -> tuple[str, Path]:
    files = manifest.get("files") if isinstance(manifest, Mapping) else None
    sensors = files.get("sensors") if isinstance(files, Mapping) else None
    candidates: dict[str, str] = {}
    if isinstance(sensors, Mapping):
        candidates = {str(k): str(v) for k, v in sensors.items()}
    else:
        sensor_dir = bundle_dir / "sensors"
        if sensor_dir.is_dir():
            for path in sorted(sensor_dir.glob("*.pt")):
                candidates[path.stem] = f"sensors/{path.name}"
    if not candidates:
        raise SystemExit(
            f"error: no sensor artifacts found in bundle: {bundle_dir} "
            "(expected sensors/<name>.pt or bundle_manifest.json files.sensors)"
        )
    if "compass_intent" in candidates:
        name = "compass_intent"
    elif len(candidates) == 1:
        name = next(iter(candidates))
    else:
        raise SystemExit(
            f"error: multiple sensors in bundle ({sorted(candidates)}); expected compass_intent"
        )
    path = bundle_dir / candidates[name]
    if not path.is_file():
        alt = bundle_dir / "sensors" / f"{name}.pt"
        if alt.is_file():
            path = alt
    if not path.is_file():
        raise SystemExit(f"error: sensor artifact missing: {path}")
    return name, path


def resolve_writer_artifacts(bundle_dir: Path, manifest: Any) -> dict[str, Path]:
    files = manifest.get("files") if isinstance(manifest, Mapping) else None
    writers = files.get("writers") if isinstance(files, Mapping) else None
    out: dict[str, Path] = {}
    if isinstance(writers, Mapping):
        for name, rel in writers.items():
            out[str(name)] = bundle_dir / str(rel)
    else:
        writer_dir = bundle_dir / "writers"
        if writer_dir.is_dir():
            for path in sorted(writer_dir.iterdir()):
                if path.is_dir():
                    out[path.name] = path
    return {
        name: path
        for name, path in out.items()
        if path.is_dir() and (path / "manifest.json").is_file()
    }


def writer_label_for(name: str, module_id: str) -> Optional[str]:
    """Map a writer artifact to the sensor label it emits (ACT / ASK) by name tokens."""
    for field in (str(module_id).split(".")[-1], str(name)):
        tokens = [tok for tok in re.split(r"[^a-z0-9]+", field.lower()) if tok]
        for label in ("act", "ask"):
            if label in tokens:
                return label.upper()
    return None


# ---------------------------------------------------------------------------
# Writer-forced greedy generation (mirrors run_cad_eval._generate_with_writer)
# ---------------------------------------------------------------------------


def _pick_token(logits: "torch.Tensor", seen_ids: Sequence[int], repetition_penalty: float) -> int:
    scores = logits.clone()
    penalty = float(repetition_penalty)
    if penalty != 1.0:
        for token_id in set(int(t) for t in seen_ids):
            if 0 <= token_id < scores.shape[-1]:
                if scores[token_id] > 0:
                    scores[token_id] /= penalty
                else:
                    scores[token_id] *= penalty
    return int(scores.argmax(dim=-1).item())


def generate_with_writer(
    runtime: Any,
    prompt: str,
    writer_id: str,
    *,
    max_new_tokens: int = MAX_NEW_TOKENS,
    repetition_penalty: float = 1.0,
    use_chat_template: bool = True,
) -> str:
    """Force one writer cartridge and greedily decode, restoring runtime routing state.

    Mirrors ``examples/cad_copilot/run_cad_eval.py:_generate_with_writer``: the prefill
    pass applies the writer delta only at the final prompt position, then single-token
    cached decode keeps it active for every generated token (the teacher-forced
    training mask: last prompt token + target tokens).
    """
    from onb.chat import render_chat_prompt, stop_token_ids, strip_stop_markers

    tokenizer = runtime.tokenizer
    formatter = getattr(runtime, "format_prompt", None)
    rendered = (
        formatter(prompt)
        if callable(formatter)
        else render_chat_prompt(tokenizer, prompt, use_chat_template=use_chat_template)
    )
    enc = tokenizer(rendered, return_tensors="pt", return_attention_mask=True)
    prompt_ids = enc.input_ids.to(runtime.device)
    attention_mask = getattr(enc, "attention_mask", None)
    if attention_mask is None:
        attention_mask = torch.ones_like(prompt_ids)
    else:
        attention_mask = attention_mask.to(runtime.device)
    prompt_len = int(prompt_ids.shape[1])
    eos_set = set(stop_token_ids(tokenizer))
    if tokenizer.eos_token_id is not None:
        eos_set.add(int(tokenizer.eos_token_id))

    saved = {
        "mode": runtime.mode,
        "forced": set(runtime._forced_modules),
        "from": runtime._force_from_pos,
        "latch": runtime.write_latch,
        "thresholds": dict(runtime.sim_thresholds),
    }
    generated: list[int] = []
    try:
        runtime.mode = "eval"
        runtime._forced_modules = {writer_id}
        runtime._force_from_pos = prompt_len - 1
        runtime.write_latch = {writer_id}
        with torch.no_grad():
            out = runtime.model(
                input_ids=prompt_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )
            past = getattr(out, "past_key_values", None)
            logits = out.logits[:, -1, :].float()
            if past is not None:
                # Single-token cached decode: the only token in the forward is position 0.
                runtime._force_from_pos = 0
            else:
                # Full-recompute fallback: keep the writer active from the last prompt
                # token onward (matches the training mask).
                runtime._force_from_pos = prompt_len - 1
            for step in range(int(max_new_tokens)):
                next_token = _pick_token(
                    logits[0], prompt_ids[0].tolist() + generated, repetition_penalty
                )
                if next_token in eos_set:
                    break
                generated.append(next_token)
                if step + 1 >= int(max_new_tokens):
                    break
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        torch.ones(
                            (1, 1), dtype=attention_mask.dtype, device=runtime.device
                        ),
                    ],
                    dim=1,
                )
                if past is not None:
                    next_ids = torch.tensor(
                        [[next_token]], dtype=torch.long, device=runtime.device
                    )
                    out = runtime.model(
                        input_ids=next_ids,
                        attention_mask=attention_mask,
                        past_key_values=past,
                        use_cache=True,
                    )
                    past = getattr(out, "past_key_values", None)
                else:
                    full_ids = torch.cat(
                        [
                            prompt_ids,
                            torch.tensor(
                                [generated], dtype=torch.long, device=runtime.device
                            ),
                        ],
                        dim=1,
                    )
                    out = runtime.model(
                        input_ids=full_ids, attention_mask=attention_mask, use_cache=False
                    )
                logits = out.logits[:, -1, :].float()
        decoded = tokenizer.decode(generated, skip_special_tokens=True)
        return strip_stop_markers(decoded).strip()
    finally:
        runtime.mode = saved["mode"]
        runtime._forced_modules = saved["forced"]
        runtime._force_from_pos = saved["from"]
        runtime.write_latch = saved["latch"]
        runtime.sim_thresholds = saved["thresholds"]


# ---------------------------------------------------------------------------
# Metadata summaries
# ---------------------------------------------------------------------------


def summarize_manifest(manifest: Any) -> Optional[dict[str, Any]]:
    if not isinstance(manifest, Mapping):
        return None
    return {
        "schema": manifest.get("schema"),
        "name": manifest.get("name"),
        "base_model": manifest.get("base_model"),
        "chat_template": manifest.get("chat_template"),
        "dry_run": manifest.get("dry_run"),
        "files": manifest.get("files"),
        "controller": manifest.get("controller"),
    }


def summarize_forge_report(report: Any) -> Optional[dict[str, Any]]:
    if not isinstance(report, Mapping):
        return None
    keys = (
        "schema",
        "name",
        "base_model",
        "chat_template",
        "resolved_chat_template",
        "status",
        "dry_run",
        "mock_compile",
        "device",
        "neutral_false_fires",
        "neutral_counts",
        "mounted_ppl",
        "h_pre_slot0_cache_prompts",
        "warnings",
        "sensors",
        "writers",
    )
    return {key: report.get(key) for key in keys}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(
        description=(
            "ONB end-to-end evaluation (compass_intent sensor + writer emission on "
            "the Ramidus Compass 20-case fixture)."
        )
    )
    parser.add_argument(
        "--bundle",
        default="dist/compass_bundle",
        help="Forged ONB bundle directory (default: dist/compass_bundle).",
    )
    parser.add_argument(
        "--cases",
        default="fixtures/compass-20.json",
        help="Cases JSON path (default: fixtures/compass-20.json).",
    )
    parser.add_argument(
        "--script-compass",
        default="compass/forge_spec.yaml",
        help=(
            "Compass forge spec YAML used to extract the sensor training trigger "
            "lexicon (default: compass/forge_spec.yaml)."
        ),
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            f"Local model directory or Hugging Face repo id (default: {DEFAULT_MODEL}). "
            f"A local copy at {LOCAL_MODEL_DIR} is preferred when present."
        ),
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default=None,
        help="Device (default: cuda if available, else cpu).",
    )
    parser.add_argument(
        "--out",
        default="results/onb.json",
        help="Output JSON path (default: results/onb.json).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=MAX_NEW_TOKENS,
        help=f"Writer greedy decode budget (default: {MAX_NEW_TOKENS}).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    total_started = time.perf_counter()

    if torch is None:
        raise SystemExit(
            f"error: torch not importable ({_TORCH_IMPORT_ERROR}); "
            "run with the project venv (PLAN.md steps 1-3)"
        )
    try:
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            f"error: transformers not importable ({exc}); run with the project venv (PLAN.md step 3)"
        )
    try:
        import onb
        from onb import ONBRuntime
        from onb.cartridge import load_nmod
        from onb.chat import has_chat_template, make_prompt_formatter, span_token_indices_for_prompt
        from examples.cad_copilot import build_student as bs
    except ImportError as exc:
        raise SystemExit(
            f"error: onb not importable ({exc}); install ONB from vendor/open-neural-bus (PLAN.md step 3)"
        )

    cases, fixture_path, fixture_via = load_cases(args.cases)
    model_src, model_source, local_only = resolve_model(args.model)

    # HF cache lives in the experiment root unless the caller already set HF_HOME (PLAN.md step 4).
    if not os.environ.get("HF_HOME"):
        os.environ["HF_HOME"] = str(ROOT / "hf-cache")

    bundle_dir = resolve_input_path(args.bundle)
    if not bundle_dir.is_dir():
        raise SystemExit(
            f"error: bundle directory not found: {bundle_dir} (run PLAN.md step 7 onb forge first)"
        )
    profile_path = bundle_dir / "host_profile.pt"
    if not profile_path.is_file():
        raise SystemExit(f"error: host_profile.pt not found in bundle: {profile_path}")
    manifest = _load_json_if_exists(bundle_dir / "bundle_manifest.json")
    forge_report = _load_json_if_exists(bundle_dir / "eval" / "forge_report.json")
    if bool((manifest or {}).get("dry_run")) or bool((forge_report or {}).get("dry_run")):
        raise SystemExit(
            "error: bundle is marked dry_run=true (mock compile artifacts, not a real forged "
            "bundle); re-run `onb forge` without --dry-run (PLAN.md step 7)"
        )

    spec_path = resolve_input_path(args.script_compass)
    if not spec_path.is_file():
        raise SystemExit(
            f"error: compass forge spec not found: {spec_path} "
            "(run PLAN.md step 5 gen_compass_data.py first)"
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
    print(f"bundle: {bundle_dir}", flush=True)
    print(f"spec: {spec_path}", flush=True)
    print(f"model: {model_src} (source={model_source}, local_files_only={local_only})", flush=True)
    print(
        f"device={device} dtype={dtype_name} torch={torch.__version__} "
        f"transformers={transformers.__version__} HF_HOME={os.environ.get('HF_HOME')}",
        flush=True,
    )

    # --- Model + tokenizer (same pattern as examples/cad_copilot/build_student.load_host) ---
    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_src, local_files_only=local_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    load_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True, "local_files_only": local_only}
    # PLAN.md targets transformers 4.x (`torch_dtype`); transformers 5.x renamed the kwarg to `dtype`.
    tf_major = int(str(transformers.__version__).split(".", 1)[0])
    if tf_major >= 5:
        load_kwargs["dtype"] = dtype
    else:
        load_kwargs["torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(model_src, **load_kwargs)
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    load_ms = round((time.perf_counter() - load_started) * 1000.0, 3)
    print(f"model loaded in {load_ms:.0f} ms", flush=True)

    # --- Runtime (exactly like ONB examples: ChatML prompt formatter, mode off) ---
    setup_started = time.perf_counter()
    host_profile = torch.load(str(profile_path), map_location="cpu", weights_only=False).to(device)
    profile_meta = {
        "model_name": getattr(host_profile, "model_name", None),
        "d_model": int(getattr(host_profile, "d_model", 0) or 0),
        "num_layers": int(getattr(host_profile, "num_layers", 0) or 0),
        "k_bus": int(getattr(host_profile, "k_bus", 0) or 0),
        "k_kernel": int(getattr(host_profile, "k_kernel", 0) or 0),
        "slot_layers": [int(v) for v in (getattr(host_profile, "slot_layers", None) or [])],
        "canon_id": getattr(host_profile, "canon_id", None),
    }
    hidden_size = getattr(getattr(model, "config", None), "hidden_size", None)
    if hidden_size is not None and profile_meta["d_model"] and int(hidden_size) != profile_meta["d_model"]:
        raise SystemExit(
            f"error: bundle host_profile d_model={profile_meta['d_model']} does not match "
            f"model hidden_size={hidden_size}; the bundle was forged for a different host "
            "model (or is a dry-run mock bundle)"
        )
    runtime = ONBRuntime(
        model,
        tokenizer,
        host_profile,
        device=device,
        prompt_formatter=make_prompt_formatter(tokenizer, use_chat_template=True),
    )
    runtime.mode = "off"

    sensor_name, sensor_path = resolve_sensor_artifact(bundle_dir, manifest)
    sensor = bs.SpanSensorBuild.load(sensor_path)
    sensor_meta = {
        "name": sensor.name,
        "artifact": _rel(sensor_path, bundle_dir),
        "active_labels": list(sensor.active_labels),
        "closed_label": sensor.closed_label,
        "span_mode": sensor.span_mode,
        "threshold": float(sensor.threshold),
        "calibration": dict(sensor.calibration),
        "metrics": dict(sensor.metrics),
    }
    setup_ms = round((time.perf_counter() - setup_started) * 1000.0, 3)

    try:
        triggers, lexicon_source = load_trigger_lexicon(spec_path, sensor_name)
    except RuntimeError as exc:
        raise SystemExit(f"error: could not extract trigger lexicon from {spec_path}: {exc}")
    patterns = compile_trigger_patterns(triggers)
    print(
        f"sensor: {sensor.name} active={list(sensor.active_labels)} "
        f"closed={sensor.closed_label} threshold={float(sensor.threshold):.4f} "
        f"lexicon={len(triggers)} ({lexicon_source})",
        flush=True,
    )

    # --- S_read feature cache (same call the forge used to compile the sensor) ---
    runtime.mode = "off"
    cache_started = time.perf_counter()
    prompts = [case["text"] for case in cases]
    bus = bs.cache_s_read_bus(runtime, prompts, use_chat_template=True)
    cache_ms = round((time.perf_counter() - cache_started) * 1000.0, 3)
    print(f"S_read cache: {len(bus)} prompts in {cache_ms:.0f} ms", flush=True)

    # --- Writers: load .nmod cartridges, mount, map ACT/ASK -> module_id ---
    writer_started = time.perf_counter()
    writer_artifacts = resolve_writer_artifacts(bundle_dir, manifest)
    writer_by_label: dict[str, str] = {}
    writer_reports: dict[str, dict[str, Any]] = {}
    writer_errors: list[str] = []
    for wname, wpath in sorted(writer_artifacts.items()):
        entry: dict[str, Any] = {
            "name": wname,
            "artifact": _rel(wpath, bundle_dir),
            "mounted": False,
        }
        try:
            cart = load_nmod(str(wpath), device=runtime.device)
            module_id = str(cart.module_id)
            entry["module_id"] = module_id
            entry["sim_threshold"] = float(cart.manifest.get("sim_threshold", 0.0) or 0.0)
            entry["label"] = writer_label_for(wname, module_id)
            runtime.mount(cart)
            entry["mounted"] = True
            writer_reports[wname] = entry
            label = entry["label"]
            if label in ("ACT", "ASK"):
                if label not in writer_by_label:
                    writer_by_label[label] = module_id
                else:
                    writer_errors.append(
                        f"writer {wname} maps to duplicate label {label} "
                        f"(already {writer_by_label[label]})"
                    )
        except Exception as exc:  # noqa: BLE001 - recorded, sensor eval still runs
            entry["error"] = f"{type(exc).__name__}: {exc}"
            writer_reports[wname] = entry
            writer_errors.append(f"writer {wname}: {type(exc).__name__}: {exc}")

    required_labels = [
        str(label).upper()
        for label in sensor.active_labels
        if str(label).upper() in ("ACT", "ASK")
    ]
    if not required_labels:
        required_labels = ["ACT", "ASK"]
    missing_labels = [label for label in required_labels if label not in writer_by_label]
    emit_status = "ok"
    emit_reason: Optional[str] = None
    if not writer_artifacts:
        emit_status = "unavailable"
        emit_reason = (
            "no writer artifacts found in bundle "
            "(expected writers/compass_act and writers/compass_ask)"
        )
    elif missing_labels:
        emit_status = "unavailable"
        detail = "; ".join(writer_errors) if writer_errors else f"mounted={sorted(writer_by_label)}"
        emit_reason = (
            f"missing writer cartridge(s) for sensor label(s) {missing_labels}: {detail}"
        )
    writer_ms = round((time.perf_counter() - writer_started) * 1000.0, 3)
    print(
        f"writers: status={emit_status} mapping={writer_by_label} "
        f"artifacts={sorted(writer_reports)}"
        + (f" reason={emit_reason!r}" if emit_reason else ""),
        flush=True,
    )

    # --- Per-case evaluation ---
    rows: list[dict[str, Any]] = []
    top_errors: list[dict[str, Any]] = []
    generation_ms = 0.0
    generated_cases = 0
    generation_errors = 0
    eval_started = time.perf_counter()

    try:
        for index, case in enumerate(cases, 1):
            case_id = case["id"]
            text = case["text"]
            expected = case["expected"]
            case_errors: list[str] = []

            # Always start each case from a clean runtime routing state.
            runtime.mode = "off"
            runtime.write_latch = None
            runtime._forced_modules = set()
            runtime._force_from_pos = None

            # 1. S_read feature for the ChatML-rendered prompt.
            feature = bus.get(text)
            if feature is None:
                try:
                    feature = bs.cache_s_read_bus(runtime, [text], use_chat_template=True)[text]
                except Exception as exc:  # noqa: BLE001
                    case_errors.append(f"cache_s_read_bus: {type(exc).__name__}: {exc}")
                    feature = None
            feature = feature.float() if feature is not None else None

            # 2. Trigger span in the raw prompt from the training lexicon.
            span = find_trigger_span(text, patterns)
            trigger_text = text[span[0]:span[1]] if span is not None else None
            token_indices: list[int] = []
            if span is not None:
                try:
                    indices, _rendered = span_token_indices_for_prompt(
                        tokenizer, text, [span], use_chat_template=True
                    )
                    token_indices = [int(i) for i in indices]
                except Exception as exc:  # noqa: BLE001
                    case_errors.append(
                        f"span_token_indices_for_prompt: {type(exc).__name__}: {exc}"
                    )
                    token_indices = []

            # 3. Sensor read (empty indices -> closed label RESPOND, fired=False).
            if feature is None:
                read: dict[str, Any] = {
                    "label": sensor.closed_label,
                    "fired": False,
                    "score": 0.0,
                    "confidence": 0.0,
                }
            else:
                try:
                    read = dict(sensor.read(feature, list(token_indices)))
                except Exception as exc:  # noqa: BLE001
                    case_errors.append(f"sensor.read: {type(exc).__name__}: {exc}")
                    read = {
                        "label": sensor.closed_label,
                        "fired": False,
                        "score": 0.0,
                        "confidence": 0.0,
                    }
            sensor_label = read.get("label")
            sensor_fired = bool(read.get("fired", False))
            try:
                sensor_score = float(read.get("score", 0.0) or 0.0)
            except (TypeError, ValueError):
                sensor_score = 0.0
            try:
                sensor_confidence = float(read.get("confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                sensor_confidence = 0.0
            sensor_word = sensor_label_to_word(sensor_label)
            sensor_ok = sensor_word == expected

            # 4. End-to-end ONB routing + emission.
            route: str
            writer_module_id: Optional[str] = None
            writer_raw: Optional[str] = None
            end_to_end_word: Optional[str]
            end_to_end_ok: bool
            if emit_status != "ok":
                route = "unavailable"
                end_to_end_word = None
                end_to_end_ok = False
            else:
                label_word = str(sensor_label or "").strip().upper()
                if sensor_fired and label_word in ("ACT", "ASK"):
                    module_id = writer_by_label.get(label_word)
                    if module_id is None:
                        route = "writer_missing"
                        end_to_end_word = "unparsed"
                        case_errors.append(f"no writer mapped for sensor label {label_word}")
                    else:
                        writer_module_id = module_id
                        route = f"writer:{module_id}"
                        gen_started = time.perf_counter()
                        try:
                            writer_raw = generate_with_writer(
                                runtime,
                                text,
                                module_id,
                                max_new_tokens=int(args.max_new_tokens),
                                repetition_penalty=1.0,
                                use_chat_template=True,
                            )
                            generated_cases += 1
                            end_to_end_word = parse_word(writer_raw)
                        except Exception as exc:  # noqa: BLE001
                            generation_errors += 1
                            case_errors.append(
                                f"writer generation: {type(exc).__name__}: {exc}"
                            )
                            route = "writer_error"
                            writer_raw = None
                            end_to_end_word = "unparsed"
                        finally:
                            generation_ms += (time.perf_counter() - gen_started) * 1000.0
                else:
                    route = "idle_respond"
                    end_to_end_word = "respond"
                end_to_end_ok = bool(end_to_end_word == expected)

            row = {
                "id": case_id,
                "text": text,
                "expected": expected,
                "sensor_label": sensor_label,
                "sensor_fired": sensor_fired,
                "sensor_score": sensor_score,
                "sensor_confidence": sensor_confidence,
                "sensor_word": sensor_word,
                "sensor_ok": bool(sensor_ok),
                "trigger_text": trigger_text,
                "trigger_span": [int(span[0]), int(span[1])] if span is not None else None,
                "token_indices": token_indices,
                "token_indices_count": len(token_indices),
                "route": route,
                "writer_module_id": writer_module_id,
                "writer_raw": writer_raw,
                "end_to_end_word": end_to_end_word,
                "end_to_end_ok": bool(end_to_end_ok),
                "errors": case_errors,
            }
            rows.append(row)
            for message in case_errors:
                top_errors.append({"case_id": case_id, "error": message})

            raw_ascii = (writer_raw or "").encode("ascii", "backslashreplace").decode("ascii")
            print(
                f"[onb {index:02d}/{len(cases)}] {case_id} expected={expected} "
                f"sensor={sensor_label} fired={int(sensor_fired)} "
                f"score={sensor_score:.4f} conf={sensor_confidence:.4f} "
                f"trigger={trigger_text!r} idx={len(token_indices)} route={route} "
                f"e2e={end_to_end_word} ok={int(end_to_end_ok)} raw={raw_ascii!r}",
                flush=True,
            )
    finally:
        # Restore runtime routing state after every case / on any exception.
        runtime.mode = "off"
        runtime.write_latch = None
        runtime._forced_modules = set()
        runtime._force_from_pos = None

    eval_ms = round((time.perf_counter() - eval_started) * 1000.0, 3)

    if emit_status == "ok" and generation_errors > 0 and generated_cases == 0:
        emit_status = "unavailable"
        emit_reason = (
            f"writer generation raised on every routed case ({generation_errors} errors)"
        )
        for row in rows:
            if row["route"] == "writer_error":
                row["route"] = "unavailable"
                row["end_to_end_word"] = None
                row["writer_raw"] = None
                row["end_to_end_ok"] = False

    total_cases = len(rows)
    sensor_correct = sum(1 for row in rows if row["sensor_ok"])
    sensor_eval = {
        "accuracy": (sensor_correct / total_cases) if total_cases else 0.0,
        "correct": sensor_correct,
        "total": total_cases,
        "confusion": build_confusion(rows, "sensor_word"),
    }
    act_ids = [row["id"] for row in rows if row["expected"] == "act"]
    if emit_status == "ok":
        e2e_correct = sum(1 for row in rows if row["end_to_end_ok"])
        unparsed = sum(1 for row in rows if row["end_to_end_word"] not in LABELS)
        act_refusals = [
            row["id"]
            for row in rows
            if row["expected"] == "act" and row["end_to_end_word"] != "act"
        ]
        end_to_end = {
            "status": "ok",
            "reason": None,
            "accuracy": (e2e_correct / total_cases) if total_cases else 0.0,
            "correct": e2e_correct,
            "total": total_cases,
            "unparsed": unparsed,
            "act_refusal_count": len(act_refusals),
            "act_refusal_total": len(act_ids),
            "act_refusals": act_refusals,
            "generated_cases": generated_cases,
            "generation_errors": generation_errors,
            "confusion": build_confusion(rows, "end_to_end_word"),
        }
    else:
        end_to_end = {
            "status": "unavailable",
            "reason": emit_reason,
            "accuracy": None,
            "correct": None,
            "total": total_cases,
            "unparsed": None,
            "act_refusal_count": None,
            "act_refusal_total": len(act_ids),
            "act_refusals": [],
            "generated_cases": generated_cases,
            "generation_errors": generation_errors,
            "confusion": None,
        }

    total_ms = round((time.perf_counter() - total_started) * 1000.0, 3)
    expected_counts = {label: sum(1 for c in cases if c["expected"] == label) for label in LABELS}
    result = {
        "model_used": MODEL_TAG,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fixture": {
            "requested": args.cases,
            "path": str(fixture_path),
            "resolved_via": fixture_via,
            "count": len(cases),
            "expected_counts": expected_counts,
        },
        "bundle": {
            "path": str(bundle_dir),
            "manifest": summarize_manifest(manifest),
            "host_profile": profile_meta,
            "forge_report_summary": summarize_forge_report(forge_report),
        },
        "script_compass": {
            "path": str(spec_path),
            "lexicon_source": lexicon_source,
            "lexicon_size": len(triggers),
            "lexicon": list(triggers),
        },
        "model": {
            "requested": args.model,
            "resolved": model_src,
            "source": model_source,
            "local_files_only": local_only,
            "name": DEFAULT_MODEL,
            "revision": getattr(model.config, "_commit_hash", None),
            "hidden_size": int(hidden_size) if hidden_size is not None else None,
        },
        "device": device,
        "dtype": dtype_name,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "onb_version": getattr(onb, "__version__", None),
        "hf_home": os.environ.get("HF_HOME"),
        "chat_template": {
            "use_chat_template": True,
            "tokenizer_has_chat_template": bool(has_chat_template(tokenizer)),
            "forge_chat_template": (
                manifest.get("chat_template") if isinstance(manifest, Mapping) else None
            ),
        },
        "sensor": sensor_meta,
        "writers": {
            "status": emit_status,
            "reason": emit_reason,
            "mapping": {
                label: writer_by_label.get(label)
                for label in sorted(set(required_labels) | set(writer_by_label))
            },
            "artifacts": writer_reports,
            "errors": writer_errors,
        },
        "routing": {
            "policy": (
                "sensor fired with ACT/ASK -> force matching writer cartridge and greedily decode; "
                "gate closed / no trigger -> IDLE_PASSTHROUGH -> respond (no generation)"
            ),
            "max_new_tokens": int(args.max_new_tokens),
            "decoding": "greedy (do_sample=False)",
            "repetition_penalty": 1.0,
        },
        "wall_clock_ms": {
            "load_model": load_ms,
            "runtime_and_sensor_setup": setup_ms,
            "s_read_cache": cache_ms,
            "writer_load_mount": writer_ms,
            "eval_loop": eval_ms,
            "generation_total": round(generation_ms, 3),
            "total": total_ms,
        },
        "accuracy": {
            "sensor": sensor_eval["accuracy"],
            "end_to_end": end_to_end["accuracy"],
            "sensor_correct": sensor_eval["correct"],
            "end_to_end_correct": end_to_end["correct"],
            "total": total_cases,
            "act_refusal_count": end_to_end["act_refusal_count"],
            "unparsed": end_to_end["unparsed"],
        },
        "sensor_eval": sensor_eval,
        "end_to_end": end_to_end,
        "errors": top_errors,
        "rows": rows,
    }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    os.replace(tmp_path, out_path)

    print(f"saved: {out_path}", flush=True)
    sensor_line = (
        f"sensor: {sensor_eval['correct']}/{sensor_eval['total']} "
        f"({sensor_eval['accuracy']:.4f})"
    )
    if end_to_end["status"] == "ok":
        e2e_line = (
            f"end_to_end: {end_to_end['correct']}/{end_to_end['total']} "
            f"({end_to_end['accuracy']:.4f}) act_refusals={end_to_end['act_refusal_count']} "
            f"unparsed={end_to_end['unparsed']}"
        )
    else:
        e2e_line = f"end_to_end: unavailable ({end_to_end['reason']})"
    print(f"FINAL {sensor_line} | {e2e_line} | total={total_ms:.0f} ms", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
