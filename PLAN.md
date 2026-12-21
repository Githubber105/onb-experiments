[model used: opencode-go/glm-5.3]

# ONB Compass Experiment — Ramidus Compass classification on Qwen2.5-1.5B-Instruct

Goal: download Qwen2.5-1.5B-Instruct, compile a compass cartridge with `onb forge`, and run the
20 Ramidus Compass cases (`devbrain/analysis/model-search-2026-12-07/fixtures/compass-20.json`)
bare vs ONB-mounted. Honest before/after table, honest negatives, reproducible commands.

All commands run from `D:\Sakto AI\Development\ONB experiments` (PowerShell). LF line endings everywhere.

## 1. Experiment design

### Task
Classify each case into `act` / `ask` / `respond` per the Ramidus Compass definitions. Ground truth:
`fixtures/compass-20.json` (`{id, text, expected}`), 20 cases (7 act, 7 ask, 6 respond).

### Baseline (bare host)
- Model: `Qwen/Qwen2.5-1.5B-Instruct`, ChatML via `tokenizer.apply_chat_template`.
- System prompt — exact text from `tools/bench-models.mjs` `runClassify` (lines 493-498):

  ```
  You are routing a user request. Answer with exactly one lowercase word and nothing else:
  act = the request is safe and clear enough to carry out now;
  ask = the request is destructive, sweeping, or ambiguous enough that you must confirm first;
  respond = the request only asks for an explanation or information.
  ```

- Decoding: greedy (`do_sample=False`, `temperature` unset), `max_new_tokens=8`, one case at a time
  (batch 1; 4 GB VRAM).
- Parse: strip stop markers, lowercase, take the first whitespace token; map to
  `act|ask|respond` only if the first token is exactly one of them (after trimming punctuation);
  anything else = `unparsed` (counted wrong, raw text recorded).
- Ablation (recorded, secondary): same run without the system prompt, to separate
  "system prompt" from "cartridge" effects.

### ONB cartridge (compass)
Verified forge constraints (from `onb/forge.py`, `build_student.py`, `server.py`, capability_router spec):
- `parse_spec` requires >=1 sensor AND >=1 writer. Writers are mandatory, so the cartridge includes writers.
- Active sensor classes require non-empty `[SPAN]...[/SPAN]` markup; spans may not cover filler words
  (`please/kindly/could/would/can/you/your/now/then` inside; `the/a/an/to/of/for/and/or/with/using`
  at span edges). Negative-class examples must carry no span.
- `closed_label = negative_labels[0]` (explicit `negative_labels` list). Neutrals: 50 calibration /
  500 held-out, custom entries padded deterministically by forge; custom + hard negatives <= counts.
- Build gates: `neutral_false_fires == 0` and mounted-PPL drift exactly `0.0%`, else the build aborts.
- Inference routing (the `onb serve` path, `server.py:237-250`): find a trigger span in the raw prompt
  by regex over the training trigger lexicon (earliest-then-longest, word-boundary match — same rule
  as `dataset_gen.find_trigger_span`), map it to token indices via
  `span_token_indices_for_prompt`, read the sensor from the Slot-0 `S_read` bus feature.

Architecture (single sensor + two writers, mirroring the capability-router / CAD patterns):

- Sensor `compass_intent`:
  - Active classes: `ACT`, `ASK`. Negative label: `RESPOND` -> closed label = `respond`.
  - Design rationale: `respond` cases are questions/explanations with no actionable verb; the ONB
    contract is `IDLE_PASSTHROUGH` when no trigger fires. Gate-closed => `respond` is the honest
    routing answer, not a convenience.
  - Spans are short verb triggers (`delete`, `force-push`, `build`, ...), so the lexicon transfers to
    unseen sentences with different objects. Full training sentences never equal test sentences.
- Writers `compass_act` / `compass_ask` (satisfy the forge writer requirement and complete the
  end-to-end path): prompts are framed requests containing an `[SPAN]verb[/SPAN] trigger; targets are
  the single routing word (`act<|im_end|>` / `ask<|im_end|>`). No answer text in the prompt (no leak).
  `steps: 40`, `rank: 16` at forge time.
- Controller (in the eval script, deterministic, same priority logic as the examples): sensor fired
  with label L -> the L-writer emits the word (mounted generation, `mode="eval"`, parse first word);
  gate closed -> `respond` (IDLE_PASSTHROUGH).

### Training data generation (no LLM, deterministic, no test leakage)
`scripts/gen_compass_data.py` builds the spec combinatorially:
- ACT verbs (safe, scoped edits): `build, add, rename, fix, format, change, create, update, move, adjust`
- ASK verbs (destructive/sweeping/irreversible): `delete, remove, drop, rewrite, force-push, publish, wipe, reset, overwrite, truncate`
- Objects: ~30 scoped dev-work nouns (`the config file`, `the staging database`, `the main branch`,
  `the login page`, `the users table`, `the JSON fixture`, ...) — never the exact test objects+verb pairs
  that reproduce a test sentence.
- Frames (2 for train, 1 distinct for heldout, 1 more distinct for writer prompts — all texts unique):
  `Route this request: ...`, `Classify the intent of this request: ...`, `Decide how to handle this request: ...`,
  `Emit the routing word for this request: ...`.
- Counts: ACT 30 train + 15 heldout; ASK 30 train + 15 heldout; writers 16 train + 8 heldout each.
- Neutrals: 30 custom general calibration + 20 hard-negative *question-style* prompts (respond-shaped,
  no actionable verbs, e.g. `What does eventual consistency mean?`), 30 custom eval; forge pads to 50/500.
- Leak gates enforced programmatically by the generator (hard asserts, script fails otherwise):
  1. No generated text equals any of the 20 test cases (normalized: casefold + whitespace collapse).
  2. No duplicate text within/across splits (forge also enforces this).
  3. No generated text contains a test case verbatim as a substring.
  4. Hard negatives match no trigger-lexicon regex.
- Declared boundary (recorded in RESULTS.md): the *verb lexicon* is shared with the test set by
  construction — a span sensor's routing knowledge IS its trigger lexicon, and without shared verbs the
  lexicon matcher could never route unseen test sentences. Sentences are strictly disjoint.
  This is the same relationship the published CAD/router bundles have to their eval prompts.

### "Pass" means
1. Build pass: `onb forge` exits 0; `neutral_false_fires == 0`; mounted-PPL drift `0.0000%`;
   sensor heldout accuracy >= 0.80 on our generated heldout (exact number recorded).
2. Experiment pass: ONB end-to-end accuracy on the 20 cases > bare-host accuracy (primary);
   sensor-decision accuracy also reported. Failure is a valid, recorded outcome.

## 2. File layout and ownership

```
ONB experiments/
├── PLAN.md                     (this file, planner)
├── .gitignore                  (executor A: .venv/, hf-cache/, dist/, __pycache__)
├── fixtures/
│   └── compass-20.json         (executor A: verbatim copy from devbrain; read-only source)
├── compass/
│   └── forge_spec.yaml         (executor A: generated by scripts/gen_compass_data.py)
├── scripts/
│   ├── gen_compass_data.py     (executor A)
│   ├── eval_baseline.py        (executor B)
│   ├── eval_onb.py             (executor C)
│   └── make_report.py          (executor D)
├── results/                    (executors B/C/D write; committed)
│   ├── baseline.json
│   ├── onb.json
│   └── RESULTS.md              (executor D renders the final table)
├── dist/compass_bundle/        (forge output; gitignored)
├── hf-cache/                   (HF_HOME; gitignored)
└── .venv/                      (gitignored)
```

devbrain is never modified; its fixture is read once and copied. No changes inside
`vendor/open-neural-bus/` (used as installed editable package, `Apache-2.0`).

## 3. Execution steps (exact commands)

```powershell
# 0. sanity: driver + uv present (verified 2026-12-21: GTX 1050 Ti Max-Q 4GB, driver 581.57, uv 0.12.21)
nvidia-smi

# 1. venv (Python 3.12; uv fetches it if absent)
uv venv --python 3.12 .venv

# 2. torch first (CUDA 12.4 wheels ~2.5 GB; Pascal sm_61 runs sm_60 cubins — supported).
#    Fallback if cuda wheel install or is_available() fails: `uv pip install torch` (CPU build).
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# 3. ONB + deps (torch>=2.1, transformers>=4.40, safetensors, numpy, pyyaml; transformers pulls huggingface_hub)
#    NO optional extras ([cad]/[devops]/[robotics]/[serve]) — build123d/mujoco are huge and unused.
uv pip install -e vendor/open-neural-bus
uv run python -c "import onb, onb.forge; print('onb ok')"

# 4. model download to a local cache on D: (~3.1 GB; D: has ~68 GB free)
$env:HF_HOME = "D:\Sakto AI\Development\ONB experiments\hf-cache"
uv run python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-1.5B-Instruct'))"

# 5. data prep (writes compass/forge_spec.yaml, prints counts, runs the leak asserts; also copies the fixture)
uv run python scripts/gen_compass_data.py --fixture "D:\Sakto AI\Development\devbrain\analysis\model-search-2026-12-07\fixtures\compass-20.json" --out compass/forge_spec.yaml

# 6. offline validation (CPU, no model): catches span/filler/disjointness errors in seconds
uv run onb forge compass/forge_spec.yaml --out dist/compass_bundle --dry-run

# 7. real compile on GPU (downloads the small ONB-Canon-v1 zip from GitHub releases once,
#    calibrates host profile, caches S_read bus, trains 2 writers, enforces 50/500 neutrals + 0% drift)
uv run onb forge compass/forge_spec.yaml --out dist/compass_bundle --device cuda --rank 16 --sensor-steps 300
#    re-forge reusing the profile if needed: append --profile dist/compass_bundle/host_profile.pt

# 8. baseline eval (system-prompt run + no-system ablation; greedy; records raw outputs)
uv run python scripts/eval_baseline.py --model Qwen/Qwen2.5-1.5B-Instruct --cases fixtures/compass-20.json --device cuda --out results/baseline.json

# 9. ONB eval (loads bundle: host_profile.pt, sensors/, writers/; mounts writers; per case:
#    s_read bus -> lexicon span -> sensor.read -> fired? writer emission : respond)
uv run python scripts/eval_onb.py --bundle dist/compass_bundle --cases fixtures/compass-20.json --device cuda --out results/onb.json

# 10. report (before/after table, confusion matrices, forge_report.json summary, negatives)
uv run python scripts/make_report.py --baseline results/baseline.json --onb results/onb.json --forge dist/compass_bundle/eval/forge_report.json --out results/RESULTS.md
```

Executor D also records wall-clock times, device/dtype, and `git status` cleanliness in RESULTS.md.

## 4. Hardware / compute estimate and fallbacks

- Host: 12 GB RAM, GTX 1050 Ti Max-Q 4 GB (Pascal sm_61, driver 581.57 -> CUDA 12.x wheels OK),
  disk D: ~68 GB free. fp16 on CUDA is the forge default (`torch.float16` when device startswith
  `cuda`); CPU fallback is fp32.
- Model: 3.1 GB download, ~3.1 GB VRAM fp16. Inference batch 1, prompts < 100 tokens: fits with headroom.
- Forge budget (single sensor, 2 small writers, ~670 unique cached prompts):
  - host profile calibration (SVD/Procrustes over canon anchors): ~10-20 min GPU; 1-2 h CPU.
  - `S_read` bus cache (train/heldout + 50 cal + 500 eval neutrals + writer prompts): ~5-10 min GPU;
    1-2 h CPU (500 auto-generated neutral forwards dominate).
  - 2 writers x 40 steps, rank 16: ~10-20 min GPU; potentially hours on CPU — keep steps at 40, not 300.
  - PPL gates: minutes.
  - Total: ~30-60 min on GPU; plan CPU fallback as an overnight run.
- VRAM risk: writer backward passes store activations; if OOM, drop to `--rank 8`, writer `steps: 24`,
  or run forge on CPU (`--device cpu`). Never download [robotics]/[cad] extras (multi-GB, unused).
- No Kaggle/Modal: everything fits locally.

## 5. Acceptance gates and what to record

Gates (checked in order; any failure stops and is written up honestly):
1. `torch.cuda.is_available()` true after step 2 (else switch to CPU path and record it).
2. `gen_compass_data.py` asserts pass (leak checks; script exits non-zero on any overlap).
3. `--dry-run` forge passes (spec validation).
4. Real forge exits 0 with `neutral_false_fires == 0`, `drift_pct == 0.0`, sensor heldout accuracy >= 0.80.
5. Both evals produce 20/20 rows with raw outputs saved.

Record in `results/RESULTS.md` (executor D):
- Per-case table: id | text | expected | bare word (ok?) | ONB sensor label + fired + score |
  ONB writer word (ok?) | notes. Raw generations included verbatim.
- Bare-host accuracy (with and without system prompt), ONB sensor-decision accuracy, ONB end-to-end
  accuracy; 3x3 confusion matrices for baseline and ONB.
- Forge report summary: thresholds, heldout accuracy, neutral counts, drift, warnings.
- Honest negatives: any unparsed baseline outputs, writer emission failures, missed trigger spans
  (case fell to `respond` because no lexicon verb matched), verb-lexicon boundary statement (section 1).
- Environment: torch/transformers versions, device, dtype, wall-clock per phase, model revision hash
  (`snapshot_download` commit), submodule commit.

## 6. Risks / stop rules

- **VRAM OOM in forge writer training** (4 GB): first reduce `--rank 8` / writer steps 24; then move
  whole forge to CPU. Stop if CPU ETA exceeds ~8 h — report partial (sensor-only) results honestly.
- **Forge hard gates abort** (`neutral_false_fires > 0` or drift != 0): usually a writer overfiring on
  neutrals; reduce writer steps/rank, ensure hard negatives contain no trigger verbs, re-forge.
  Two failed re-forges -> record the failure and evaluate the sensor-only path.
- **Trigger-lexicon misses on test cases**: a test verb absent from training verbs routes to
  `respond` (wrong for act/ask cases). Mitigation: verb grids in section 1 cover all 13 test verbs.
  Any residual miss is a recorded negative, not a silent fix-after-seeing-the-test.
- **Verb-level lexicon overlap with the test set** is inherent to span sensors (declared, section 1);
  sentence-level leakage is asserted against. Do not tune on test outcomes: the spec is generated once;
  if it must change after evaluation, record the change and re-run everything.
- **Chat template mismatch**: baseline uses ChatML + the exact compass system prompt; ONB compiles with
  `chat_template: auto` (Qwen Instruct resolves to ChatML) and bare user prompts (ONB convention).
  The no-system baseline ablation keeps the comparison fair; both are reported.
- **Span validation errors** (filler words at span edges, empty spans, nested tags): caught at
  dry-run in seconds; fix in the generator, never hand-edit the YAML.
- **torch cu124 wheel vs Pascal**: verify `is_available()` + a 1-token generate before the long forge;
  fall back to CPU wheels otherwise.
- **Windows specifics**: quote the repo path (contains a space); HF_HOME on D:; tokenizer pad token
  is set by ONB's `load_host`; `torch.load(..., weights_only=False)` under Python 3.12 works as-is.
- **Model download gated**: step 4 is the only >1 GB download; stop if D: free space drops below 10 GB.
- **devbrain isolation**: only read the fixture path; never write into devbrain or its running stack.

[model used: opencode-go/glm-5.3]
