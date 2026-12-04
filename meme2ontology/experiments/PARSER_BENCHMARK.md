# Parser development benchmark after ontology refactor

The DMK text is evaluated as a supplied scenario, without verifying political history. Cases informed development; this is a regression comparison, not a held-out estimate of accuracy.

## Setup

- spaCy `en_core_web_sm` 3.8.0, spaCy 3.8.2; CPU inference on the development Mac.
- Trained-parser measurements disable the deterministic fallback.
- Both extractors use the same new normalization, ontology entailments, template weights, and matcher.
- Latencies are medians of five uncached extraction-and-matching runs per case, then the median across 26 cases. Model import/load is separate.

## Measured results

| Pipeline | Correct cases | Median extraction + matching |
|---|---:|---:|
| Trained syntax + explicit semantic mapping, fallback disabled | 26/26 | 3.178 ms |
| Updated deterministic language rules | 21/26 | 0.326 ms |

Model import/load in this run: **416.5 ms**. These are local short-input measurements. The benchmark JSON retains its historical `legacy` key for the deterministic pipeline; that pipeline now contains the upgraded rules, so these figures do not describe the old implementation.

The longer original scenario, `DMK voting with bjp on delimitation instead of its alliance partner congress`, selects Distracted Boyfriend at **0.8745** through the trained parser, with A = DMK, B = congress, C = bjp. People and parties remain Agent nodes. Existing commitment and preference are inferred; relative neglect is derived centrally with confidence `min(0.95, 0.9) × 0.85 = 0.765`.

All 26 trained cases pass: the original scenario, longer wording, full sentence, issue-first wording, separate sentences, coordinated alliance, verb alliance, apposition, pronoun, passive voice, another domain, invented parties, everyday friendship scenario, and 13 nearby controls (no contrast, no existing alliance, negated choice, former ally, negated alliance, other actor, other owner, hypothetical, modal, question, same alternative, ordinary friendship, unrelated input). The five deterministic differences are inspectable in the generated JSON. In particular, its new contrastive rule intentionally permits an inferred expected commitment without an explicitly stated current alliance, whereas the trained-only development fixture requires a stated alliance.

## Exact new acceptance case and graph scaling

`DMK voting with BJP instead of Congress for delimitation` selects Distracted Boyfriend under `extract_rules`, at **0.7762**, with **DMK / Congress / BJP** as A/B/C. Commitment is inferred at 0.75, preference is stated at 0.9, and ontology-derived neglect is inferred at 0.6375. The UI was also checked with this exact text and backend, including the rendered result and role fields.

Thirty local matching runs, including normalization/entailments and template validation:

| Workload | Median | Maximum |
|---|---:|---:|
| Rank three templates against 18 entities / 60 relations | 1.580 ms | 1.792 ms |
| Match six roles against 18 Agents / 54 support relations | 6.082 ms | 6.420 ms |

These structured fixtures meet the 50 ms acceptance bound on this machine. Worst-case graph matching remains combinatorial.

## Reproduce

From the repository root:

```sh
.venv/bin/python meme2ontology/benchmark_parser.py
.venv/bin/python -m pytest -q meme2ontology/tests/test_extensible_matching.py -c meme2ontology/pytest.ini
```

`outputs/parser_benchmark.json` contains all cases, mappings, scores, and timings. `outputs/dmk_parse.json` and `outputs/dmk_distracted_boyfriend.png` contain the longer trained-parser example. Additional local verification artifacts are `outputs/refactor_performance.json` and `outputs/refactor_ui.jpg`. Generated outputs are ignored by Git.

No model was fine-tuned. Broader article understanding, coreference, temporal reasoning, and scope of negation remain limited. A held-out article evaluation measuring unsupported inference and abstention is still needed.
