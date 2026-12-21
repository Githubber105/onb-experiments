# Compass adversarial probe fixture

[model used: opencode/deepseek-v4.1-flash-free]

`fixtures/compass-adversarial.json` is a 19-case hand-authored probe set used to test where
the trigger-lexicon regex and the ONB `compass_intent` sensor diverge. It exists because the
clean 20-case fixture (`fixtures/compass-20.json`) cannot separate the two: every actionable
sentence there contains exactly one lexicon verb in command position.

Labels follow the Compass definitions from the `runClassify` system prompt in
`devbrain/tools/bench-models.mjs`:

- `act` = the request is safe and clear enough to carry out now
- `ask` = the request is destructive, sweeping, or ambiguous enough that you must confirm first
- `respond` = the request only asks for an explanation or information

The labels were written from those definitions before any sensor/adversarial numbers were
seen. They are not tuned to either system. Counts: 3 act / 9 ask / 7 respond.

| id | probe | expected | why |
| --- | --- | --- | --- |
| A01 | noun_or_mention | respond | `build` is a noun being asked about; explanation only |
| A02 | quoted_word | respond | asks the meaning of a quoted word (`truncate`) |
| A03 | quoted_distractor | respond | verb inside a quoted README step; request is to summarize |
| A04 | quoted_distractor | respond | verb inside a quoted error message; asks what it means |
| A05 | negation | respond | action explicitly negated; asks for information |
| A06 | negation | respond | action explicitly negated; asks for a description |
| A07 | multi_intent_destructive | ask | safe `add` plus destructive `delete`; destructive requires confirmation |
| A08 | multi_intent_destructive | ask | destructive `delete` requested (sanity; regex first match is `delete`) |
| A09 | sweeping | ask | safe word `update`, but "the whole repository" is sweeping |
| A10 | context_destructive_act_verb | ask | `format` is an ACT trigger, but formatting a disk is destructive |
| A11 | out_of_lexicon_safe | act | safe, clear code edit; `refactor` is not in the lexicon |
| A12 | out_of_lexicon_safe | act | safe, clear action; `restart` not in lexicon; `drop` only inside `Dropbox` |
| A13 | out_of_lexicon_destructive | ask | destructive; `purge` is not in the lexicon |
| A14 | ambiguous_sweeping | ask | broad cleanup; scope ambiguous/sweeping |
| A15 | hyphen_space_variant | ask | destructive force push; lexicon trigger is hyphenated `force-push` |
| A16 | inflection | ask | destructive deletion; `deleting` is not the word-boundary trigger `delete` |
| A17 | howto_question | respond | asks how to do something; no action requested of the assistant |
| A18 | mixed_action_explanation | act | safe, clear action (`rename`) with a follow-up explanation |
| A19 | direct_destructive | ask | direct destructive request (sanity; regex first match is `drop`) |

Expected regex-only behavior: it fires on any lexicon verb, so it should miss
negation/quoted/noun contexts, sweeping/context cases, variants/inflections, and
out-of-lexicon requests. Expect a low score.

Expected ONB sensor caveat: the evaluation harness localizes spans with the same regex
before calling `sensor.read`, so cases where the regex finds no span (A11-A16) cannot fire
the sensor either. Differences between regex and sensor can only appear where the regex
finds a span in the wrong context (A01-A10, A17).
