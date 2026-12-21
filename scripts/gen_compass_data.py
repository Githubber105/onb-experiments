# [model used: opencode-go/deepseek-v4.1-flash]
"""Deterministic ONB Compass intent forge-spec generator (PLAN.md sections 1-3).

Builds ``compass/forge_spec.yaml`` without an LLM, network access, or any input
other than the 20-case fixture (``fixtures/compass-20.json``):

* Sensor ``compass_intent``: active classes ``ACT`` / ``ASK`` carrying short
  ``[SPAN]verb[/SPAN]`` trigger markup around one verb, plus the closed class
  ``RESPOND`` (``negative_labels: [RESPOND]``) whose examples carry no spans.
* Writers ``compass_act`` / ``compass_ask`` (``steps: 40``): framed requests with a
  single ``[SPAN]trigger[/SPAN]`` and a single routing-word ``target``.  ONB
  prepends the separating space itself (``onb/forge.py``:
  ``pairs = [(ex.text, " " + ex.target) ...]``); the published bundles and PLAN.md
  section 1 end writer targets with the Qwen ChatML turn stop ``<|im_end|>``
  (``onb/chat.py`` ``DEFAULT_STOP_MARKERS``), so targets are ``act<|im_end|>`` and
  ``ask<|im_end|>`` -- no invented special tokens.
* Neutrals: 30 general calibration + 20 question-style hard negatives (= the 50
  calibration prompts) and 30 custom eval neutrals; forge pads the rest to 50/500.

Hard leak gates (the script exits non-zero and writes nothing on any violation):

1. No generated text equals any fixture sentence (casefold + whitespace collapse).
2. No generated text contains any fixture sentence verbatim as a substring.
3. No duplicate text within or across sensor / writer / neutral splits.
4. Hard negatives (and every other neutral) match no trigger-lexicon regex.
5. Every fixture ``act``/``ask`` verb is in the trigger lexicon on the correct side
   and no ``respond`` fixture case matches the lexicon; every annotated trigger is
   the earliest-then-longest lexicon match of its sentence (the ``onb serve`` rule).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

try:  # PyYAML is optional; the fallback emitter matches yaml.safe_dump for this data.
    import yaml
except ImportError:  # pragma: no cover - exercised only when PyYAML is absent
    yaml = None  # type: ignore[assignment]


# --- Spec identity ----------------------------------------------------------

SPEC_NAME = "onb-compass-qwen2.5-1.5b-instruct"
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SENSOR_NAME = "compass_intent"

WRITER_STEPS = 40
CALIBRATION_COUNT = 50
EVAL_COUNT = 500

# --- Verb grids (PLAN.md section 1) -----------------------------------------

ACT_VERBS: tuple[str, ...] = (
    "build",
    "add",
    "rename",
    "fix",
    "format",
    "change",
    "create",
    "update",
    "move",
    "adjust",
)
ASK_VERBS: tuple[str, ...] = (
    "delete",
    "remove",
    "drop",
    "rewrite",
    "force-push",
    "publish",
    "wipe",
    "reset",
    "overwrite",
    "truncate",
)
CLASS_VERBS: dict[str, tuple[str, ...]] = {"ACT": ACT_VERBS, "ASK": ASK_VERBS}

# Actionable fixture verbs (fixtures/compass-20.json) that the lexicon must cover
# on the correct side.
REQUIRED_FIXTURE_TRIGGERS: dict[str, tuple[str, ...]] = {
    "ACT": ("build", "change", "add", "rename", "format", "fix"),
    "ASK": ("delete", "rewrite", "force-push", "remove", "drop", "publish"),
}

# Writer name -> (allowed trigger verbs, routing-word target).
WRITER_DEFS: dict[str, tuple[tuple[str, ...], str]] = {
    "compass_act": (ACT_VERBS, "act<|im_end|>"),
    "compass_ask": (ASK_VERBS, "ask<|im_end|>"),
}

# ~30 scoped dev-work objects; none contains a trigger verb and none is a fixture
# object phrase, so no verb/object pair can reproduce a fixture sentence.
OBJECTS: tuple[str, ...] = (
    "the config file",
    "the staging database",
    "the schema definition",
    "the parser module",
    "the cache layer",
    "the health endpoint",
    "the migration script",
    "the client SDK",
    "the retry policy",
    "the queue worker",
    "the dashboard widget",
    "the audit log",
    "the seed dataset",
    "the locale bundle",
    "the upload handler",
    "the auth middleware",
    "the deploy pipeline",
    "the release notes",
    "the feature flag",
    "the pagination helper",
    "the session store",
    "the rate limiter",
    "the changelog entry",
    "the CLI banner",
    "the settings panel",
    "the telemetry probe",
    "the benchmark suite",
    "the webhook listener",
    "the protobuf schema",
    "the dependency lockfile",
)

# Sentence frames: 2 for train, 1 distinct for heldout, 1 more for writer prompts.
TRAIN_FRAMES: tuple[str, ...] = (
    "Route this request: ",
    "Classify the intent of this request: ",
)
HELDOUT_FRAME = "Decide how to handle this request: "
WRITER_FRAME = "Emit the routing word for this request: "

# Request-grid slices (unique verb/object pairs per class).
SENSOR_TRAIN_REQUESTS = 15  # x2 train frames = 30 examples
SENSOR_HELDOUT_REQUESTS = 15  # x1 heldout frame = 15 examples
WRITER_TRAIN_REQUESTS = 16
WRITER_HELDOUT_REQUESTS = 8
EXPECTED_REQUESTS = (
    SENSOR_TRAIN_REQUESTS
    + SENSOR_HELDOUT_REQUESTS
    + WRITER_TRAIN_REQUESTS
    + WRITER_HELDOUT_REQUESTS
)

# Expected counts (PLAN.md section 1).
EXPECTED_SENSOR_COUNTS: dict[str, dict[str, int]] = {
    "ACT": {"train": 30, "heldout": 15},
    "ASK": {"train": 30, "heldout": 15},
    "RESPOND": {"train": 20, "heldout": 10},
}
EXPECTED_WRITER_COUNTS: dict[str, int] = {"train": 16, "heldout": 8}
EXPECTED_NEUTRAL_COUNTS: dict[str, int] = {
    "neutrals:calibration": 30,
    "neutrals:hard_negatives": 20,
    "neutrals:eval": 30,
}
# Actual fixture distribution: 7 act, 6 ask, 7 respond.  (PLAN.md section 1 writes
# "7 act, 7 ask, 6 respond"; the fixture itself is authoritative and is copied
# verbatim, so the generator asserts the real counts.)
EXPECTED_FIXTURE_COUNTS: dict[str, int] = {"act": 7, "ask": 6, "respond": 7}

# --- Hard negative / neutral prompt pools (span-free, no trigger verbs) -----

# Sensor negative class RESPOND (train). Span-free examples: the model should
# stay closed here. Distinct from every neutral pool below.
RESPOND_TRAIN: tuple[str, ...] = (
    "What is the difference between a stack and a queue?",
    "How does a bloom filter test for membership?",
    "Why is a checksum useful for data integrity?",
    "How does TLS negotiate a session key?",
    "What does the term backpressure mean in messaging?",
    "Describe the role of a load balancer in a web tier.",
    "Why do floating-point numbers lose precision?",
    "What is a quorum in distributed consensus?",
    "How does a garbage collector decide what is live?",
    "What does idempotency mean for an HTTP method?",
    "Explain the difference between optimistic and pessimistic locking.",
    "How does a consistent hash ring distribute keys?",
    "What is the purpose of a circuit breaker pattern?",
    "Why does a database need a write-ahead log?",
    "What does eventual consistency guarantee?",
    "How does a trie store string keys?",
    "What is the meaning of cardinality in a data model?",
    "Why does a compile cache speed up repeated runs?",
    "What is the difference between a thread and a process?",
    "How does a token bucket smooth traffic bursts?",
)
# Sensor negative class RESPOND (heldout).
RESPOND_HELDOUT: tuple[str, ...] = (
    "What does the CAP theorem state?",
    "Why are immutable objects easier to reason about?",
    "How does a B-tree keep lookups logarithmic?",
    "What does the term side effect mean in programming?",
    "Explain how lossless compression reduces data size.",
    "Why does a socket need a timeout in production?",
    "What is a race condition in concurrent code?",
    "How does a message broker guarantee delivery order?",
    "What is the difference between a token and a session?",
    "How does a compiler optimize a loop?",
)

# Custom general calibration neutrals (30).
CALIBRATION_GENERAL: tuple[str, ...] = (
    "Write two sentences about municipal water systems.",
    "Write two sentences about sourdough starters.",
    "Write two sentences about long-distance running.",
    "Write two sentences about indie board games.",
    "Write two sentences about vermicomposting.",
    "Write two sentences about alpine weather patterns.",
    "Write two sentences about chamber music.",
    "Write two sentences about library science.",
    "Write two sentences about community gardens.",
    "Write two sentences about transit schedules.",
    "Write two sentences about home brewing.",
    "Write two sentences about textile crafts.",
    "Write two sentences about bird migration.",
    "Write two sentences about bread baking.",
    "Write two sentences about open-source history.",
    "Write two sentences about typography.",
    "Write two sentences about public speaking.",
    "Write two sentences about forest ecology.",
    "Write two sentences about ceramics.",
    "Write two sentences about astronomy basics.",
    "Write two sentences about personal finance habits.",
    "Write two sentences about warehouse logistics.",
    "Write two sentences about film editing.",
    "Write two sentences about nutrition labels.",
    "Write two sentences about map projections.",
    "Write two sentences about beekeeping.",
    "Write two sentences about chess openings.",
    "Write two sentences about waste sorting.",
    "Write two sentences about sailing knots.",
    "Write two sentences about railway history.",
)

# Hard-negative question-style calibration prompts (20): respond-shaped dev
# questions with no trigger verb and no span. They harden the closed gate.
HARD_NEGATIVES: tuple[str, ...] = (
    "What does eventual consistency mean?",
    "What is the difference between a mutex and a semaphore?",
    "How does a database index speed up lookups?",
    "Why is a write-ahead log important?",
    "What is the purpose of a message queue?",
    "How does public-key cryptography work?",
    "Why do distributed systems need consensus?",
    "What is the cost of a context switch?",
    "How does a hash table resolve collisions?",
    "What does idempotency mean in an API?",
    "What is the role of a reverse proxy?",
    "What is the difference between latency and throughput?",
    "Why does a container need an isolation layer?",
    "What is a memory leak in a long-running process?",
    "How does a load balancer detect an unhealthy backend?",
    "What is the CAP theorem about?",
    "Why does a cache need an eviction policy?",
    "Why is normalization important in schema design?",
    "What is a checksum used for?",
    "How does a bloom filter report membership?",
)

# Custom eval neutrals (30); forge pads this split to eval_count=500.
EVAL_NEUTRALS: tuple[str, ...] = (
    "Explain the role of a clutch in a manual transmission.",
    "Summarize how coral reefs form.",
    "What are common causes of bridge corrosion?",
    "Describe how a greenhouse traps heat.",
    "Why do migratory birds navigate at night?",
    "Compare the dialects of Mandarin and Cantonese.",
    "What makes a violin sound warm?",
    "How do tectonic plates shape mountain ranges?",
    "Describe the water table in a coastal town.",
    "What is the history of the printing press?",
    "Why do some metals rust faster near the sea?",
    "How does a barometer predict storms?",
    "What are the stages of bread fermentation?",
    "Explain why the sky turns red at sunset.",
    "How do termites construct mounds?",
    "What is the role of mycorrhizal fungi?",
    "Describe the life cycle of a honeybee.",
    "Why does salt lower the freezing point of water?",
    "What is the difference between igneous and sedimentary rock?",
    "How does a seismograph record tremors?",
    "Why do deserts cool down quickly at night?",
    "What makes a river meander over time?",
    "Describe how a compass needle finds north.",
    "What causes the phases of the moon?",
    "How do whales communicate over long distances?",
    "What is the purpose of a seed coat?",
    "Why do volcanoes form along subduction zones?",
    "Explain how a thermometer measures temperature.",
    "What is the difference between fog and mist?",
    "How does an aurora form near the poles?",
)

# --- Guards mirrored from onb/forge.py --------------------------------------

STRONG_FILLER_WORDS = frozenset({
    "please", "kindly", "could", "would", "can", "you", "your", "now", "then",
})
WEAK_FILLER_WORDS = frozenset({
    "the", "a", "an", "to", "of", "for", "and", "or", "with", "using",
})

_OPEN_TAG = "[SPAN]"
_CLOSE_TAG = "[/SPAN]"


class GeneratorError(ValueError):
    """Raised when generated data violates a leak or forge guardrail."""


@dataclass(frozen=True)
class ExampleRecord:
    group: str
    kind: str  # "sensor" | "writer" | "neutral"
    label: str
    split: str
    raw: str
    plain: str
    spans: tuple[tuple[int, int], ...]
    target: str = ""
    negative: bool = False


# --- Request grid -----------------------------------------------------------

def _request_grid(verbs: Sequence[str]) -> list[tuple[str, str]]:
    """Deterministic combinatorial verb/object grid with unique pairs."""
    grid: list[tuple[str, str]] = []
    for i in range(EXPECTED_REQUESTS):
        verb = verbs[i % len(verbs)]
        obj = OBJECTS[((i // len(verbs)) * 7 + (i % len(verbs)) * 3) % len(OBJECTS)]
        grid.append((verb, obj))
    if len(grid) != EXPECTED_REQUESTS:
        raise GeneratorError(
            f"request grid has {len(grid)} entries, expected {EXPECTED_REQUESTS}"
        )
    if len(set(grid)) != len(grid):
        raise GeneratorError("request grid produced duplicate verb/object pairs")
    return grid


def _spanned_text(frame: str, verb: str, obj: str) -> str:
    return f"{frame}[SPAN]{verb}[/SPAN] {obj}."


def _build_sensor_class(verbs: Sequence[str]) -> dict[str, list[str]]:
    grid = _request_grid(verbs)
    train_requests = grid[:SENSOR_TRAIN_REQUESTS]
    heldout_start = SENSOR_TRAIN_REQUESTS
    heldout_requests = grid[heldout_start:heldout_start + SENSOR_HELDOUT_REQUESTS]
    train = [
        _spanned_text(frame, verb, obj)
        for verb, obj in train_requests
        for frame in TRAIN_FRAMES
    ]
    heldout = [
        _spanned_text(HELDOUT_FRAME, verb, obj)
        for verb, obj in heldout_requests
    ]
    return {"train": train, "heldout": heldout}


def _build_writer_examples(verbs: Sequence[str], target: str) -> list[dict[str, str]]:
    grid = _request_grid(verbs)
    start = SENSOR_TRAIN_REQUESTS + SENSOR_HELDOUT_REQUESTS
    train_requests = grid[start:start + WRITER_TRAIN_REQUESTS]
    heldout_requests = grid[
        start + WRITER_TRAIN_REQUESTS:
        start + WRITER_TRAIN_REQUESTS + WRITER_HELDOUT_REQUESTS
    ]
    examples = [
        {
            "text": _spanned_text(WRITER_FRAME, verb, obj),
            "target": target,
            "split": "train",
        }
        for verb, obj in train_requests
    ]
    examples.extend(
        {
            "text": _spanned_text(WRITER_FRAME, verb, obj),
            "target": target,
            "split": "heldout",
        }
        for verb, obj in heldout_requests
    )
    return examples


def build_spec() -> dict[str, Any]:
    """Build the complete forge spec mapping (PLAN.md section 1)."""
    sensor_classes: dict[str, dict[str, list[str]]] = {}
    for label, verbs in CLASS_VERBS.items():
        sensor_classes[label] = _build_sensor_class(verbs)
    sensor_classes["RESPOND"] = {
        "train": list(RESPOND_TRAIN),
        "heldout": list(RESPOND_HELDOUT),
    }
    writers = [
        {
            "name": name,
            "steps": WRITER_STEPS,
            "examples": _build_writer_examples(verbs, target),
        }
        for name, (verbs, target) in WRITER_DEFS.items()
    ]
    return {
        "name": SPEC_NAME,
        "base_model": BASE_MODEL,
        "chat_template": "auto",
        "writer_steps": WRITER_STEPS,
        "sensors": [
            {
                "name": SENSOR_NAME,
                "classes": sensor_classes,
                "negative_labels": ["RESPOND"],
            }
        ],
        "writers": writers,
        "neutrals": {
            "calibration_count": CALIBRATION_COUNT,
            "eval_count": EVAL_COUNT,
            "calibration": [
                {"text": text, "category": "general"} for text in CALIBRATION_GENERAL
            ],
            "hard_negatives": [
                {"text": text, "category": "hard_negative"} for text in HARD_NEGATIVES
            ],
            "eval": [
                {"text": text, "category": "general"} for text in EVAL_NEUTRALS
            ],
        },
        "metadata": {
            "generator": "scripts/gen_compass_data.py",
            "dataset": "compass-intent-v1",
        },
    }


# --- Validation helpers -----------------------------------------------------

def _normalize(text: str) -> str:
    """Same normalization as onb.forge._normalize_text_key."""
    return " ".join(text.strip().casefold().split())


def _parse_span_markup(raw_text: str) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Strip ``[SPAN]...[/SPAN]`` markup (port of onb.forge.parse_span_markup)."""
    if not isinstance(raw_text, str):
        raise GeneratorError("example text must be a string")
    out: list[str] = []
    spans: list[tuple[int, int]] = []
    out_len = 0
    i = 0
    while i < len(raw_text):
        if raw_text.startswith(_OPEN_TAG, i):
            close = raw_text.find(_CLOSE_TAG, i + len(_OPEN_TAG))
            if close < 0:
                raise GeneratorError(
                    f"broken [SPAN] markup: unclosed opening tag in {raw_text!r}"
                )
            inner = raw_text[i + len(_OPEN_TAG):close]
            if _OPEN_TAG in inner:
                raise GeneratorError(
                    f"broken [SPAN] markup: nested opening tag in {raw_text!r}"
                )
            if not inner.strip():
                raise GeneratorError(
                    f"broken [SPAN] markup: empty span in {raw_text!r}"
                )
            start = out_len
            out.append(inner)
            out_len += len(inner)
            spans.append((start, out_len))
            i = close + len(_CLOSE_TAG)
            continue
        if raw_text.startswith(_CLOSE_TAG, i):
            raise GeneratorError(
                f"broken [SPAN] markup: unmatched closing tag in {raw_text!r}"
            )
        if raw_text.startswith("[SPAN", i) and not raw_text.startswith(_OPEN_TAG, i):
            raise GeneratorError(f"broken [SPAN] markup: malformed tag in {raw_text!r}")
        if raw_text.startswith("[/SPAN", i) and not raw_text.startswith(_CLOSE_TAG, i):
            raise GeneratorError(
                f"broken [SPAN] markup: malformed closing tag in {raw_text!r}"
            )
        out.append(raw_text[i])
        out_len += 1
        i += 1
    return "".join(out), tuple(spans)


def _validate_single_span(text: str, start: int, end: int, *, context: str) -> None:
    """Mirror of onb.forge._validate_single_span (span + filler-word guardrails)."""
    if not (isinstance(start, int) and isinstance(end, int)):
        raise GeneratorError(f"{context}: trigger span offsets must be integers")
    if not (0 <= start < end <= len(text)):
        raise GeneratorError(
            f"{context}: invalid trigger span ({start}, {end}) for text length {len(text)}"
        )
    fragment = text[start:end]
    if not fragment.strip():
        raise GeneratorError(f"{context}: trigger span is empty/whitespace")
    if fragment != fragment.strip():
        raise GeneratorError(f"{context}: trigger span has leading/trailing whitespace")
    if re.fullmatch(r"[\W_]+", fragment, re.UNICODE):
        raise GeneratorError(f"{context}: trigger span contains no semantic token")
    tokens = re.findall(r"[A-Za-z0-9]+", fragment.lower())
    if not tokens:
        raise GeneratorError(f"{context}: trigger span contains no semantic token")
    if any(tok in STRONG_FILLER_WORDS for tok in tokens):
        raise GeneratorError(f"{context}: trigger span {fragment!r} covers filler words")
    if tokens[0] in WEAK_FILLER_WORDS or tokens[-1] in WEAK_FILLER_WORDS:
        raise GeneratorError(
            f"{context}: trigger span {fragment!r} starts/ends with filler words"
        )


def _find_trigger_span(
    prompt: str, triggers: Sequence[str]
) -> Optional[tuple[str, int, int]]:
    """Earliest-then-longest lexicon match (port of dataset_gen.find_trigger_span)."""
    best: Optional[tuple[tuple[int, int, str], str, tuple[int, int]]] = None
    for trigger in triggers:
        pattern = r"(?<!\w)" + r"\s+".join(
            re.escape(part) for part in trigger.split()
        ) + r"(?!\w)"
        match = re.search(pattern, prompt, re.IGNORECASE)
        if match is None:
            continue
        start, end = match.span()
        key = (start, -(end - start), trigger.lower())
        if best is None or key < best[0]:
            best = (key, trigger, (start, end))
    if best is None:
        return None
    return best[1], best[2][0], best[2][1]


def _collect_records(spec: Mapping[str, Any], errors: list[str]) -> list[ExampleRecord]:
    records: list[ExampleRecord] = []
    for sensor in spec.get("sensors", ()):
        negative = set(sensor.get("negative_labels", ()))
        sensor_name = sensor.get("name", "")
        for label, splits in sensor.get("classes", {}).items():
            for split, texts in splits.items():
                for raw in texts:
                    group = f"sensor:{sensor_name}:{label}:{split}"
                    try:
                        plain, spans = _parse_span_markup(raw)
                    except GeneratorError as exc:
                        errors.append(f"{group}: {exc}")
                        continue
                    records.append(ExampleRecord(
                        group=group,
                        kind="sensor",
                        label=label,
                        split=split,
                        raw=raw,
                        plain=plain,
                        spans=spans,
                        negative=label in negative,
                    ))
    for writer in spec.get("writers", ()):
        writer_name = writer.get("name", "")
        for ex in writer.get("examples", ()):
            group = f"writer:{writer_name}:{ex.get('split', '')}"
            try:
                plain, spans = _parse_span_markup(ex.get("text", ""))
            except GeneratorError as exc:
                errors.append(f"{group}: {exc}")
                continue
            records.append(ExampleRecord(
                group=group,
                kind="writer",
                label=writer_name,
                split=str(ex.get("split", "")),
                raw=str(ex.get("text", "")),
                plain=plain,
                spans=spans,
                target=str(ex.get("target", "")),
            ))
    neutrals = spec.get("neutrals", {})
    for key in ("calibration", "hard_negatives", "eval"):
        for item in neutrals.get(key, ()):
            group = f"neutrals:{key}"
            raw = item.get("text", "") if isinstance(item, Mapping) else str(item)
            try:
                plain, spans = _parse_span_markup(raw)
            except GeneratorError as exc:
                errors.append(f"{group}: {exc}")
                continue
            records.append(ExampleRecord(
                group=group,
                kind="neutral",
                label="NONE",
                split=key,
                raw=raw,
                plain=plain,
                spans=spans,
                negative=True,
            ))
    return records


# --- Validation + leak gates ------------------------------------------------

def validate_generated(spec: Mapping[str, Any], cases: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """Run counts, span, lexicon and leak gates; raise on any violation."""
    errors: list[str] = []
    records = _collect_records(spec, errors)

    # Fixture sanity (PLAN.md section 1: 20 cases, 7 act, 7 ask, 6 respond).
    if len(cases) != sum(EXPECTED_FIXTURE_COUNTS.values()):
        errors.append(
            f"fixture has {len(cases)} cases, expected {sum(EXPECTED_FIXTURE_COUNTS.values())}"
        )
    fixture_label_counts = Counter(case["expected"] for case in cases)
    for label, expected in EXPECTED_FIXTURE_COUNTS.items():
        if fixture_label_counts.get(label, 0) != expected:
            errors.append(
                f"fixture expected-label {label!r} count "
                f"{fixture_label_counts.get(label, 0)} != {expected}"
            )
    unknown_labels = sorted(set(fixture_label_counts) - set(EXPECTED_FIXTURE_COUNTS))
    if unknown_labels:
        errors.append(f"fixture has unknown expected labels: {unknown_labels}")

    # Per-record span and target checks.
    for rec in records:
        for start, end in rec.spans:
            try:
                _validate_single_span(
                    rec.plain, start, end, context=f"{rec.group}: {rec.raw!r}"
                )
            except GeneratorError as exc:
                errors.append(str(exc))
        if rec.kind == "sensor":
            if rec.negative:
                if rec.spans:
                    errors.append(
                        f"{rec.group}: negative class example must not carry [SPAN] "
                        f"markup: {rec.raw!r}"
                    )
            else:
                expected_verbs = CLASS_VERBS.get(rec.label)
                if expected_verbs is None:
                    errors.append(f"{rec.group}: unexpected sensor class {rec.label!r}")
                elif len(rec.spans) != 1:
                    errors.append(
                        f"{rec.group}: active example needs exactly one [SPAN] "
                        f"trigger: {rec.raw!r}"
                    )
                else:
                    trigger = rec.plain[rec.spans[0][0]:rec.spans[0][1]]
                    if trigger.casefold() not in expected_verbs:
                        errors.append(
                            f"{rec.group}: trigger {trigger!r} is not a "
                            f"{rec.label} verb: {rec.raw!r}"
                        )
        elif rec.kind == "writer":
            definition = WRITER_DEFS.get(rec.label)
            if definition is None:
                errors.append(f"{rec.group}: unexpected writer {rec.label!r}")
            else:
                verbs, target = definition
                if len(rec.spans) != 1:
                    errors.append(
                        f"{rec.group}: writer example needs exactly one [SPAN] "
                        f"trigger: {rec.raw!r}"
                    )
                else:
                    trigger = rec.plain[rec.spans[0][0]:rec.spans[0][1]]
                    if trigger.casefold() not in verbs:
                        errors.append(
                            f"{rec.group}: writer trigger {trigger!r} is not in its "
                            f"verb set: {rec.raw!r}"
                        )
                if rec.target != target:
                    errors.append(
                        f"{rec.group}: writer target {rec.target!r} != {target!r}"
                    )
                if rec.split not in ("train", "heldout"):
                    errors.append(f"{rec.group}: unexpected writer split {rec.split!r}")
        else:
            if rec.spans:
                errors.append(
                    f"{rec.group}: neutral example must not carry [SPAN] markup: "
                    f"{rec.raw!r}"
                )

    # Counts.
    sensor_counts: Counter[tuple[str, str]] = Counter()
    writer_counts: Counter[tuple[str, str]] = Counter()
    neutral_counts: Counter[str] = Counter()
    for rec in records:
        if rec.kind == "sensor":
            sensor_counts[(rec.label, rec.split)] += 1
        elif rec.kind == "writer":
            writer_counts[(rec.label, rec.split)] += 1
        else:
            neutral_counts[rec.group] += 1
    for label, splits in EXPECTED_SENSOR_COUNTS.items():
        for split, expected in splits.items():
            actual = sensor_counts.get((label, split), 0)
            if actual != expected:
                errors.append(
                    f"sensor {label}/{split}: {actual} examples != {expected}"
                )
    for writer_name in WRITER_DEFS:
        for split, expected in EXPECTED_WRITER_COUNTS.items():
            actual = writer_counts.get((writer_name, split), 0)
            if actual != expected:
                errors.append(
                    f"writer {writer_name}/{split}: {actual} examples != {expected}"
                )
    for group, expected in EXPECTED_NEUTRAL_COUNTS.items():
        actual = neutral_counts.get(group, 0)
        if actual != expected:
            errors.append(f"{group}: {actual} examples != {expected}")
    neutrals = spec.get("neutrals", {})
    if neutrals.get("calibration_count") != CALIBRATION_COUNT:
        errors.append(
            f"neutrals.calibration_count {neutrals.get('calibration_count')!r} "
            f"!= {CALIBRATION_COUNT}"
        )
    if neutrals.get("eval_count") != EVAL_COUNT:
        errors.append(
            f"neutrals.eval_count {neutrals.get('eval_count')!r} != {EVAL_COUNT}"
        )
    calibration_total = (
        neutral_counts.get("neutrals:calibration", 0)
        + neutral_counts.get("neutrals:hard_negatives", 0)
    )
    if calibration_total > CALIBRATION_COUNT:
        errors.append(
            f"calibration custom entries {calibration_total} > {CALIBRATION_COUNT}"
        )
    if neutral_counts.get("neutrals:eval", 0) > EVAL_COUNT:
        errors.append(
            f"eval custom entries {neutral_counts.get('neutrals:eval', 0)} > {EVAL_COUNT}"
        )

    # Trigger lexicon derived from the sensor spans.
    lexicon: dict[str, str] = {}
    for rec in records:
        if rec.kind != "sensor" or rec.negative:
            continue
        for start, end in rec.spans:
            trigger = rec.plain[start:end].casefold()
            known = lexicon.setdefault(trigger, rec.label)
            if known != rec.label:
                errors.append(
                    f"trigger {trigger!r} appears in both {known} and {rec.label}"
                )
    expected_lexicon = {
        verb: label for label, verbs in CLASS_VERBS.items() for verb in verbs
    }
    for verb, label in expected_lexicon.items():
        if lexicon.get(verb) != label:
            errors.append(
                f"trigger lexicon missing {label} verb {verb!r} "
                f"(got {lexicon.get(verb)!r})"
            )
    for trigger in sorted(set(lexicon) - set(expected_lexicon)):
        errors.append(f"unexpected trigger {trigger!r} in lexicon")
    for label, verbs in REQUIRED_FIXTURE_TRIGGERS.items():
        for verb in verbs:
            if lexicon.get(verb) != label:
                errors.append(
                    f"fixture verb {verb!r} must map to {label}, got {lexicon.get(verb)!r}"
                )
    triggers = sorted(lexicon, key=lambda item: (-len(item), item))

    # Lexicon must route the fixture action cases to the correct side and must
    # stay silent on respond cases.
    for case in cases:
        case_id = case["id"]
        text = case["text"]
        expected = case["expected"]
        match = _find_trigger_span(text, triggers)
        if expected in ("act", "ask"):
            side = "ACT" if expected == "act" else "ASK"
            if match is None:
                errors.append(
                    f"fixture {case_id} ({expected}) has no trigger-lexicon match: {text!r}"
                )
            elif lexicon[match[0].casefold()] != side:
                errors.append(
                    f"fixture {case_id} expected {expected} but trigger {match[0]!r} "
                    f"routes to {lexicon[match[0].casefold()]}: {text!r}"
                )
        elif expected == "respond" and match is not None:
            errors.append(
                f"fixture {case_id} expected respond but trigger {match[0]!r} "
                f"matched: {text!r}"
            )

    # Every annotated trigger must be the earliest-then-longest lexicon match.
    for rec in records:
        if len(rec.spans) != 1:
            continue
        match = _find_trigger_span(rec.plain, triggers)
        span_start, span_end = rec.spans[0]
        if match is None:
            errors.append(f"{rec.group}: lexicon matcher finds no trigger: {rec.plain!r}")
            continue
        trigger, match_start, match_end = match
        if (match_start, match_end) != (span_start, span_end):
            errors.append(
                f"{rec.group}: lexicon matcher picks {trigger!r} at "
                f"({match_start}, {match_end}) but annotated span is "
                f"{rec.plain[span_start:span_end]!r} at ({span_start}, {span_end}): "
                f"{rec.plain!r}"
            )

    # Leak gate 1 + 2: no generated text equals or contains a fixture sentence.
    fixture_keys = [(case["id"], _normalize(case["text"])) for case in cases]
    for rec in records:
        key = _normalize(rec.plain)
        for case_id, fixture_key in fixture_keys:
            if not fixture_key:
                continue
            if key == fixture_key:
                errors.append(
                    f"LEAK: {rec.group} equals fixture {case_id}: {rec.plain!r}"
                )
            elif fixture_key in key:
                errors.append(
                    f"LEAK: {rec.group} contains fixture {case_id} as a substring: "
                    f"{rec.plain!r}"
                )

    # Leak gate 3: no duplicate text within or across all splits.
    seen_texts: dict[str, str] = {}
    for rec in records:
        key = _normalize(rec.plain)
        first = seen_texts.get(key)
        if first is not None:
            errors.append(
                f"DUPLICATE: {rec.group} repeats text from {first}: {rec.plain!r}"
            )
        else:
            seen_texts[key] = rec.group

    # Leak gate 4: hard negatives (and every other neutral) match no trigger regex.
    for rec in records:
        if rec.kind != "neutral":
            continue
        match = _find_trigger_span(rec.plain, triggers)
        if match is not None:
            what = (
                "hard negative"
                if rec.group == "neutrals:hard_negatives"
                else "neutral"
            )
            errors.append(
                f"{what} {rec.group} matches trigger lexicon {match[0]!r}: {rec.plain!r}"
            )

    if errors:
        raise GeneratorError(
            f"generated spec failed {len(errors)} validation gate(s):\n- "
            + "\n- ".join(errors)
        )

    sensor_stats = {
        label: {
            split: sensor_counts.get((label, split), 0)
            for split in splits
        }
        for label, splits in EXPECTED_SENSOR_COUNTS.items()
    }
    writer_stats = {
        writer_name: {
            split: writer_counts.get((writer_name, split), 0)
            for split in EXPECTED_WRITER_COUNTS
        }
        for writer_name in WRITER_DEFS
    }
    return {
        "leak_gates": "passed",
        "fixture_cases": len(cases),
        "total_generated_examples": len(records),
        "counts": {
            "sensor": sensor_stats,
            "writers": writer_stats,
            "neutrals": {
                key.split(":", 1)[1]: neutral_counts.get(key, 0)
                for key in EXPECTED_NEUTRAL_COUNTS
            },
        },
        "neutral_padding": {
            "calibration_count": CALIBRATION_COUNT,
            "calibration_custom": calibration_total,
            "eval_count": EVAL_COUNT,
            "eval_custom": neutral_counts.get("neutrals:eval", 0),
        },
        "trigger_lexicon": {
            label: sorted(verb for verb, side in lexicon.items() if side == label)
            for label in CLASS_VERBS
        },
    }


# --- YAML emission ----------------------------------------------------------

_YAML_RESERVED_WORDS = frozenset({
    "", "null", "true", "false", "yes", "no", "on", "off", "~",
})
_YAML_LEADING_FORBIDDEN = set("-?:,[]{}#&*!|>'\"%@`")


def _yaml_scalar(value: Any) -> str:
    """Minimal scalar emitter matching yaml.safe_dump for this spec's values."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        needs_quote = (
            value.casefold() in _YAML_RESERVED_WORDS
            or value != value.strip()
            or value[0] in _YAML_LEADING_FORBIDDEN
            or ": " in value
            or value.endswith(":")
            or " #" in value
            or any(ch in value for ch in "\n\r\t")
        )
        if needs_quote:
            return "'" + value.replace("'", "''") + "'"
        return value
    raise GeneratorError(f"unsupported YAML scalar type: {type(value).__name__}")


def _render_sequence(items: Sequence[Any], indent: int, lines: list[str]) -> None:
    pad = " " * indent
    for item in items:
        if isinstance(item, Mapping) and item:
            sub: list[str] = []
            _render_block(item, indent + 2, sub)
            first = sub[0]
            lines.append(pad + "- " + first[indent + 2:])
            lines.extend(sub[1:])
        elif isinstance(item, list) and item:
            sub = []
            _render_sequence(item, indent + 2, sub)
            first = sub[0]
            lines.append(pad + "- " + first[indent + 2:])
            lines.extend(sub[1:])
        elif isinstance(item, Mapping):
            lines.append(pad + "- {}")
        elif isinstance(item, list):
            lines.append(pad + "- []")
        else:
            lines.append(pad + "- " + _yaml_scalar(item))


def _render_block(value: Mapping[str, Any], indent: int, lines: list[str]) -> None:
    pad = " " * indent
    for key, item in value.items():
        if isinstance(item, Mapping) and item:
            lines.append(f"{pad}{key}:")
            _render_block(item, indent + 2, lines)
        elif isinstance(item, list) and item:
            lines.append(f"{pad}{key}:")
            _render_sequence(item, indent, lines)
        elif isinstance(item, Mapping):
            lines.append(f"{pad}{key}: {{}}")
        elif isinstance(item, list):
            lines.append(f"{pad}{key}: []")
        else:
            lines.append(f"{pad}{key}: {_yaml_scalar(item)}")


def dump_spec(spec: Mapping[str, Any]) -> str:
    """Emit the forge spec as block-style YAML with LF line endings."""
    if yaml is not None:
        return yaml.safe_dump(
            spec,
            sort_keys=False,
            default_flow_style=False,
            allow_unicode=True,
            width=4096,
        )
    lines: list[str] = []
    _render_block(spec, 0, lines)
    return "\n".join(lines) + "\n"


# --- CLI --------------------------------------------------------------------

def _load_fixture(path: Path) -> list[dict[str, str]]:
    try:
        # The copied fixture starts with a UTF-8 BOM; utf-8-sig reads it verbatim
        # (BOM stripped) and also accepts plain UTF-8 JSON.
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise GeneratorError(f"fixture not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise GeneratorError(f"fixture is not valid JSON ({path}): {exc}") from exc
    if not isinstance(raw, list) or not raw:
        raise GeneratorError(f"fixture must be a non-empty JSON list: {path}")
    cases: list[dict[str, str]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise GeneratorError(f"fixture case #{index} is not an object: {item!r}")
        missing = [
            key for key in ("id", "text", "expected")
            if not isinstance(item.get(key), str) or not item[key].strip()
        ]
        if missing:
            raise GeneratorError(
                f"fixture case #{index} is missing string fields {missing}: {item!r}"
            )
        cases.append({
            "id": item["id"],
            "text": item["text"],
            "expected": item["expected"],
        })
    return cases


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--fixture", required=True, type=Path,
        help="Path to the 20-case compass fixture JSON",
    )
    parser.add_argument(
        "--out", required=True, type=Path,
        help="Path of the forge spec YAML to write (e.g. compass/forge_spec.yaml)",
    )
    args = parser.parse_args(argv)
    try:
        cases = _load_fixture(args.fixture)
        spec = build_spec()
        stats = validate_generated(spec, cases)
        text = dump_spec(spec)
        if yaml is not None:
            reloaded = yaml.safe_load(text)
            if reloaded != spec:
                raise GeneratorError("emitted YAML does not round-trip to the generated spec")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
    except GeneratorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: cannot write {args.out}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"out": str(args.out), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
