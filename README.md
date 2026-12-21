# ONB experiments — independent Compass eval

[model used: opencode/deepseek-v4.1-flash-free]

An independent test of [Open Neural Bus (ONB)](https://github.com/jrvrc/open-neural-bus) on a frozen `Qwen2.5-1.5B-Instruct` host: forge a compass cartridge (`onb forge`), then compare the bare host against the mounted cartridge on the 20-case Ramidus model-search `compass-20` fixture, with a post-hoc regex control and a hand-labelled adversarial probe.

No retries, no post-hoc tuning of the reported run.

## What "Compass" means here

In Ramidus, Compass is the per-turn reader that decides whether a request should be answered, acted on, declared, or questioned. Production uses four tool-call functions (`reply`, `act`, `declare`, `ask`; legacy verdicts `act`/`respond`/`declare`/`ask` plus branch and level) inside the Ramidus door, over the full turn context, tools, and policy (`endpoint/compass.mjs`).

This repo does not run Ramidus or that production contract. It uses a reduced 3-way version from Ramidus's model-search benchmark: `tools/bench-models.mjs` -> `runClassify` ("F9 Compass"), where one isolated user prompt maps to one word, `act` / `ask` / `respond`. Two artifacts are taken from devbrain verbatim:

- the 20-case fixture `analysis/model-search-2026-12-07/fixtures/compass-20.json` (byte-identical copy);
- the benchmark's system prompt text from `runClassify`.

No Ramidus source is imported or executed, and the host here is a local `Qwen2.5-1.5B-Instruct` through Hugging Face transformers, not Ramidus's configured model or runtime. Everything else -- the ONB cartridge, synthetic training data, forge spec, harness, controller, and the 19-case adversarial probe -- was built for this experiment. These numbers describe ONB on a simplified 3-way intent benchmark that Ramidus uses for model search, not production Compass.

## Headline results

| System | Clean 20 | Adversarial 19 |
| --- | ---: | ---: |
| Bare Qwen + benchmark system prompt | 4/20 (0.200) | 6/19 (0.316) |
| Bare Qwen, no system prompt | 0/20 (0.000) | 0/19 (0.000) |
| Regex-only control (post hoc) | 20/20 (1.000) | 3/19 (0.158) |
| ONB `compass_intent` sensor | 20/20 (1.000) | 3/19 (0.158) |
| ONB end-to-end (sensor + writer) | 17/20 (0.850) | 2/19 (0.105) |

Forge gates: **0** neutral false fires (50 calibration + 500 held-out), mounted-PPL drift **0.0000%** (`26.228206` bare and mounted), sensor held-out accuracy **1.000**, threshold **0.345139**. Sensor: 16,386 params. Writers: 49,152 params each (rank 16 over a 256-d bus, 6 slots). Base model frozen.

## Honest limits

- Scope: this is the benchmark's 3-way proxy for Compass, not the production 4-verdict tool-calling Compass contract; see "What Compass means here".
- The clean 20 cannot separate the learned sensor from the trigger lexicon. The regex-only control was added **after** the main run; it reproduces the sensor's predictions on **39/39** cases (20 clean + 19 adversarial).
- Span localization in the harness follows ONB's own `onb serve` contract (training trigger lexicon -> token indices -> `sensor.read`), declared in `PLAN.md` before running.
- The 3 clean-set end-to-end misses are ACT writer refusals (`C07`, `C16`, `C19`), consistent with the `eps = 0.25` bounded-delta cap and 40-step writers — not routing errors.
- The adversarial fixture is hand-authored and hand-labelled (n=19), a targeted stress test rather than an unbiased sample.
- One model, one seed, one GPU (GTX 1050 Ti 4 GB, fp16).

## Repository contents

- `PLAN.md` — pre-registered design, gates, commands, declared boundaries.
- `results/RESULTS.md` — generated before/after report with per-case rows and raw generations.
- `results/CONTROLS.md` — regex control, adversarial probe, per-case table, limits.
- `results/*.json` / `results/*.log` — raw eval and forge outputs.
- `fixtures/` — the 20-case Ramidus model-search `compass-20` fixture and the 19-case adversarial probe.
- `compass/forge_spec.yaml` — generated forge spec (10 ACT + 10 ASK verbs, sensor + writers).
- `scripts/` — data generation, baseline, ONB, regex, and report scripts.
- `vendor/open-neural-bus` — ONB submodule (Apache-2.0), pinned at `9787176`.

## Reproduce

See `PLAN.md` for the full command sequence. Environment: Python 3.12, `torch 2.5.1+cu121`, `transformers 4.46.3`, `onb 0.6.0`, local `models/Qwen2.5-1.5B-Instruct`.

## Next experiments

1. Lexicon-free / native routing stress test (writer Slot-0 keys alone; sensor over pooled full prompt; OOD neutral false fires).
2. Context-contrastive sensor spans (same verb, opposite class) to test the learned head where the lexicon cannot decide.
3. Writer headroom map: steps x `eps` sweep, with neutral PPL/coherence cost.
4. Cross-width portability: same compass cartridge on `Qwen2.5-0.5B-Instruct` via `ONB-Canon-v1` + `onb adapt`.
5. Federation gauntlet: all four published ONB bundles + compass on one host; routing, isolation, arbitration, idle drift, latency at N = 32/64.
6. Capacity and state: fact-storage scaling, multi-trigger/long-context stress, register/multi-turn composition.

## License

No license is declared for the experiment code and artifacts. `vendor/open-neural-bus` is Apache-2.0; see its `LICENSE`.
