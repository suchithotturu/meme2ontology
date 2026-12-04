# Development handoff

The current implementation and refactor are preserved as a working prototype. The next priority is generalizable, evidence-grounded text-to-graph extraction, evaluated independently of meme selection. The user requested discussion and evaluation rather than further phrase-specific patches; no new extraction fixes were made after that discussion.

## Run and verify

From the repository root, create `.venv`, install `meme2ontology/requirements.txt`, then run `./meme2ontology/run.sh`. The UI is at `http://127.0.0.1:8501`.

```sh
.venv/bin/python -m pytest -q meme2ontology/tests -c meme2ontology/pytest.ini
.venv/bin/python meme2ontology/demo.py
.venv/bin/python meme2ontology/benchmark_parser.py
```

The suite contains 173 passing development/regression tests. This does not establish generalization to unseen news. The trained parser's 26-case benchmark is also a development fixture, not held out.

## Implemented architecture

- Shared ontology, validated templates, compatible entity normalization, bounded declarative entailments, and pruned injective matching.
- The default backend uses pretrained spaCy syntax plus a handwritten semantic mapper, with a labeled deterministic fallback. It is not a trained ontology relation extractor.
- Optional Ollama and OpenAI-compatible extraction adapters support structured output, validation repair, source excerpts, and negative-evidence retention. Live LLM inference has not been validated in this workspace; no configured provider was detected during diagnosis. Do not assume Qwen is active merely because it was discussed.
- Retrieval queries six feeds concurrently and exposes partial failures. The app can display evidence, edit graphs, render memes, and export runs.

See `REFACTOR_REPORT.md` for the full file inventory and `../README.md` for contracts and extension hooks.

## Reproduced unresolved failures

Live search returns articles, but many receive no meme match. A local 10-article DMK search yielded only one extracted page body; the rest supplied titles/snippets. Aggregator URLs, public page extraction, and evidence availability are upstream issues. No saved examples should be substituted as live results.

The semantic layer also fails independently of retrieval. With the default trained backend and inference enabled:

| Controlled fictional input | Actual behavior |
|---|---|
| `Orion is allied with Lyra. Orion voted with Vega instead of its ally Lyra.` | Selects Distracted Boyfriend at 0.8745 with the intended entities. |
| `Orion's vote alongside Vega on the bill put it at odds with its coalition ally Lyra.` | Extracts zero relationships and incorrectly types `vote` as an Agent; no match. |
| `Alex chooses tea instead of coffee.` | Infers a commitment to coffee, derives neglect, and selects Distracted Boyfriend at 0.7762 despite absent commitment evidence. |

Relevant implementation limits:

- `src/semantic_parser.py` triggers choices on a fixed verb list; nominal event descriptions are often missed.
- Subject tracking creates Agent entities for grammatical subjects, including abstract nouns, and can exhaust its 18-entity cap on articles.
- Sentence-wide modal/question filters are coarse; one such sentence also prevents deterministic fallback for the whole document.
- `src/language_rules.py` contrast syntax presupposes commitment too broadly.
- Some ontology rules encode defeasible pragmatic interpretations as entailments. Confidence factors are hand-set, not calibrated probabilities.
- Template blindness and adding JSON templates demonstrate schema extensibility; they do not establish language-understanding generalization.

## Proposed next experiment, not yet implemented

1. Define an extraction contract separating reported events/relations from contextual interpretations, retaining evidence, negation, attribution, and time.
2. Independently annotate a small pilot corpus across domains, including nonmatches and ambiguous cases. Separate factual annotation from meme judgments. Freeze an event-grouped evaluation split; keep paraphrases of the same event together.
3. Compare current rules with learned extraction candidates such as structured Qwen output and a trained relation extractor. Measure supported relationship precision/recall, unsupported inferences, paraphrase consistency, and latency. Select from results rather than assuming a particular model solves the task.
4. Evaluate human-annotated graphs through the matcher separately from automatically extracted graphs. Compare end-to-end ontology matching with text-similarity and direct-selection baselines on identical input.
5. Integrate the strongest extractor through the registry, then optimize speed. Preserve template-blind extraction and explicitly distinguish facts, defeasible inferences, and meme analogies.

Local news diagnostic snapshots, screenshots, generated images, run logs, environment files, and virtual environments are intentionally ignored by Git. The controlled reproductions above allow continuing diagnosis without those machine-local files.
