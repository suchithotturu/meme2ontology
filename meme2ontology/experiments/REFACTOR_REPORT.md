# Ontology engine refactor — implementation and verification

All six requested refactoring steps are implemented. The exact failing text, `DMK voting with BJP instead of Congress for delimitation`, passes deterministic extraction and selects Distracted Boyfriend at **0.7762**, with **A → DMK, B → Congress, C → BJP**. Extraction does not manufacture a neglect edge: shared ontology inference derives it at **0.6375** from preference **0.9** and inferred commitment **0.75**. The regular browser flow was checked with this exact input and backend.

The engine now follows **template-blind extraction → canonical normalization → declarative inference → pruned graph matching → explanations/captions**. Entity types describe what entities are; template roles describe how they function in the situation. Explicit negative evidence survives inference, repair, and matching.

## Files modified or added in this refactor

Paths below are relative to the repository root. Existing work in the workspace was preserved.

| File | Change |
|---|---|
| `README.md` | Updated quick start, exact benchmark, architecture and verification links. |
| `meme2ontology/README.md` | Replaced obsolete role-type and exhaustive-search descriptions; documented APIs, provenance, inference, matching, extensibility and limits. |
| `meme2ontology/ontology/schema.json` | Widened four predicate targets, added comparison constraints, executable rules and irreflexive causal metadata; retained legacy types/version 0.2.0. |
| `meme2ontology/memes/annotations/distracted_boyfriend.json` | B and C use Entity; weights and relationships preserved. |
| `meme2ontology/src/models.py` | Added template contracts, schema-driven endpoint checks, evidence sentence indices, normalized multi-excerpt grounding and partial sanitization. |
| `meme2ontology/src/text_utils.py` — added | Shared canonicalization, smart-quote/whitespace normalization and sentence numbering. |
| `meme2ontology/src/inference.py` — added | Pure canonical merging/ID rewriting and declarative bounded fixed-point inference with confidence, provenance and negation blocking. |
| `meme2ontology/src/graph_matcher.py` | Validated template loading, shared preprocessing, incident candidate filtering, MRV backtracking, optimistic pruning, score-first assignment quality and contradiction retention. |
| `meme2ontology/src/language_rules.py` | Canonical entities, general alignment/defection, resource/attention choices, broader adverse/reassurance/reaction cues, context retention and no choice-specific neglect inference. |
| `meme2ontology/src/semantic_parser.py` | Updated the existing trained pipeline to keep real Agent/Entity nodes, centralized relative-neglect inference, added sentence provenance and retained explicit negatives through fallback. |
| `meme2ontology/src/ontology_extractor.py` | Extractor interface/registry, numbered template-blind examples, Ollama and plain-requests OpenAI-compatible adapters, one repair attempt, sanitization and preservation of valid prior negatives. |
| `meme2ontology/src/image_renderer.py` | Cleaned/capped mapped labels at about 80 characters; missing images use the existing blank fallback. |
| `meme2ontology/app.py` | Backend registry/API exposure, inferred-edge display and export, dynamic template counts/metrics/library, retained negative graph visualization, updated method explanations. |
| `meme2ontology/demo.py` | Includes normalized, expanded event graphs in demo exports and rendering. |
| `meme2ontology/tests/test_contracts.py` — added | Valid/invalid template files, evidence excerpts/indices, sanitizer nonmutation, negative retention and malformed containers. |
| `meme2ontology/tests/test_inference.py` — added | Compatible specificity, canonical ID rewriting, invalid merge loops, custom declarative rules, type guards, provenance/confidence, negation, idempotence and bounds. |
| `meme2ontology/tests/test_extensible_matching.py` — added | Exact benchmark, fourth template, positive partial vs zero completion, negative anchoring, dense 18-entity and six-role performance. |
| `meme2ontology/tests/test_extraction_pipeline.py` — added | All three templates on realistic rules/mocked LLM outputs, requested adversarial controls, all choice/defection verbs, registry, exact repair errors, stubborn/malformed repair and negative retention. |
| `meme2ontology/tests/test_app.py` | Kept original flows; added exact deterministic benchmark, optional API exposure and fourth-template display; removed obsolete fixed-score assertions with comments. |
| `meme2ontology/tests/test_io.py` | Added caption whitespace/length verification; retained PNG/export checks. |
| `meme2ontology/tests/test_language.py` | Updated entailment-derived confidence expectations and pragmatic normalcy behavior, with comments explaining changed semantics. |
| `meme2ontology/tests/test_matching.py` | Clarified stated-only disconnected/reversed-edge controls now that ontology inference intentionally adds supported edges. |
| `meme2ontology/tests/test_semantic_parser.py` | Replaced legacy reified-role assertions with physical party types and direct preference comparison checks. |
| `meme2ontology/experiments/PARSER_BENCHMARK.md` | Refreshed measurements, new role mappings, deterministic policy differences and graph scaling results. |
| `meme2ontology/experiments/REFACTOR_REPORT.md` — added | This file: complete change inventory, verification evidence and follow-up hooks. |

The workspace also contains earlier prototype/parser changes, retained in the pending working tree: `meme2ontology/.streamlit/config.toml` (Streamlit configuration), `meme2ontology/data/manual_examples.json` (manual/DMK scenarios), `meme2ontology/requirements.txt` (verified dependencies and trained model), `meme2ontology/run.sh` (loopback launcher), `meme2ontology/src/evaluation.py` (experiment metadata), `meme2ontology/benchmark_parser.py` (development benchmark runner), and `meme2ontology/data/parser_benchmark.json` (26-case fixture). This refactor did not rewrite those files.

## Acceptance coverage

- **Exact DMK case:** correct A/B/C mapping under `extract_rules`; neglect exists only after shared inference.
- **Three template families:** alignment/resource/attention choices; warned causal consequences with surprise or complaints; minimizing statements amid adverse circumstances.
- **Negative controls:** neutral collaboration, unforeseen external earthquake, candid crisis acknowledgement, explicit “did not neglect”, and existing pronoun/actor/alliance/negation controls.
- **Extraction providers:** mocked Ollama and OpenAI-compatible responses for all three templates; one repair only; exact errors fed back; valid partial graphs and prior grounded negation survive unsuccessful repair.
- **Extensibility:** a new JSON using `rejects`/`prefers` validates, loads and ranks without engine changes. A separate Streamlit integration check shows a fourth template and exposes the configured API backend.
- **Matcher correctness/performance:** positive partial evidence beats zero-score full assignment; omitted roles do not hide uniquely anchored contradiction. Dense 18-entity and six-role tests meet 50 ms locally.
- **Existing integration:** news feed concurrency/diversity/failure handling, graph evidence contracts, PNG integrity, original examples, trained parser and Streamlit user controls remain passing.

## Exact pytest output

Command from the repository root:

```sh
.venv/bin/python -m pytest -q meme2ontology/tests -c meme2ontology/pytest.ini
```

```text
........................................................................ [ 41%]
........................................................................ [ 83%]
.............................                                            [100%]
173 passed in 3.18s
```

`git diff --check` also passed. `demo.py` generated a PNG for each fictional template example; Meta and FTX were selected from the curated historical graphs while Unity continued to abstain. The trained-only development benchmark passed **26/26** with fallback disabled; updated deterministic rules matched **21/26** of those fixture expectations. Those fixtures contain an intentionally stricter trained-only expectation for contrast without an explicit existing alliance. See the benchmark document for timing and policy details.

Thirty local matching runs measured **1.580 ms median / 1.792 ms maximum** for ranking three templates against 18 entities and 60 relations, and **6.082 ms median / 6.420 ms maximum** for a six-role template against 18 Agents and 54 relations. Measurements include validation, normalization and inference. These are fixture-specific development timings, not worst-case guarantees.

Local ignored artifacts include `outputs/refactor_pytest.txt` (complete test stdout), `outputs/refactor_performance.json` (exact new mapping and matching timings), `outputs/refactor_ui.jpg` (browser proof), `outputs/parser_benchmark.json`, `outputs/dmk_parse.json`, `outputs/dmk_distracted_boyfriend.png`, `outputs/demo_results.json`, and the demo PNGs. The app was restarted at `http://127.0.0.1:8501` to load the updated Python modules.

## Remaining limitations and extension hooks

1. **Extraction coverage:** deterministic syntax/lexical rules are bounded. Ambiguous subjects, distant coreference, temporal qualifications and complicated negation can still need graph editing or a stronger model. No semantic model was trained or fine-tuned in this refactor.
2. **Pragmatic assumptions:** an inferred expected alignment is not a verified alliance, and complaint/shock is not a certain mental state. A minimizing claim amid layoffs need not be logically false. Confidence/rationale/status stay visible; stated-only matching abstains when essentials depend on interpretation.
3. **Evidence checks:** excerpts must occur in normalized input and sentence IDs must be in range. They do not prove entailment or verify news facts, and do not check that every excerpt belongs to each cited sentence index.
4. **Bounded processing:** Events allow 64 entities/60 relations; deterministic extraction caps at 18 entities, LLM prompts request 18/40, and ontology expansion stops after four rounds/60 relations. Reaching a cap can leave valid inferences unmaterialized. Matching is pruned but still combinatorial in the worst case.
5. **Optional providers:** live Ollama/paid-model inference was not exercised; request and repair contracts were mocked. An endpoint must support chat completions and JSON-object responses. News retrieval and text access retain the existing feed/paywall/availability constraints.
6. **Adding memes:** place a schema-valid annotation JSON in `memes/annotations/` and reload. Optional image/caption metadata controls rendering. New predicates or entailments go in `ontology/schema.json`; arbitrary new language paraphrases may need a template-blind extractor rule. A template file does not teach the extractor a new meaning.
7. **Adding inference/providers:** rules use shared `?variable` bindings and optional endpoint type constraints, with explicit confidence factors and rationales. `register_extractor` accepts an object implementing `extract(text) -> Event` plus `version`; `FunctionExtractor` adapts functions. See the project README for examples and environment configuration.
8. **Evaluation:** current cases informed development and are not held out. Future evaluation should independently annotate unseen articles, then measure unsupported relationships, abstention, selection accuracy and human relevance.
