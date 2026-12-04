# Meme2Ontology — local prototype v0.2

A small working experiment: convert a situation into a typed event graph, map that graph consistently onto three meme templates, and explain the result. Exactly **Distracted Boyfriend**, **This Is Fine**, and **Surprised Pikachu**.

The prototype is intentionally narrower than the original research specification. It prioritizes an inspectable matcher, a usable local interface, news retrieval, graph editing, and image export. It does **not** claim that general automatic news understanding is solved.

## Start now

From the workspace root:

```sh
./meme2ontology/run.sh
```

Open [the local app](http://127.0.0.1:8501). The environment and dependencies have already been created in the workspace's `.venv`. The launch script binds to loopback only. Stop it with Ctrl+C in its terminal.

For a fresh environment, from the workspace root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r meme2ontology/requirements.txt
./meme2ontology/run.sh
```

Python 3.9 or later. No API keys. No model download required. Dependencies are pinned to the versions verified here. The urllib3 pin supports this Mac's system Python / LibreSSL combination.

## Three-minute walkthrough

1. Start on **News matches**. The saved collection contains three historical news examples, linked to their sources. Their researcher-written paraphrases and hand-annotated graphs are explicitly labeled. FTX is selected initially so you immediately see a complete match, its evidence, graph, mapped labels, and meme image.
2. Choose **Meta**. With interpretations included it scores **0.795** for Distracted Boyfriend. Turn off **Include inferred relationships**: the score drops to **0.285** and no template is recommended. The source reports proposed cuts and AI expansion; interpreting those as neglect and relative preference is an inference.
3. Choose **Unity**. It scores **0.485** for Pikachu but the app abstains. Backlash does not establish expressed surprise or foreseeability. This is a deliberate negative control.
4. In **Paste a situation**, load the fictional Pikachu example and click **Extract and match**. The built-in language parser constructs the graph and obtains **1.0**, independently of the template annotations. Equivalent fictional examples work for the other two templates.
5. Click **Find live news** for any topic. The app searches Google News, Bing News, BBC, The Guardian, NPR, and Al Jazeera **concurrently**, filters recent relevant stories, and selects 5–15 articles with publisher diversity where available. All returned stories are parsed and scored against all three templates. **Search coverage and feed errors** shows which feeds responded, relevant counts, and failures. **Analyze all retrieved articles** reprocesses the whole collection with your selected backend. Inspect a story, extract its event, or edit its graph. Every relationship needs an exact evidence snippet in the displayed source text. Download a meme PNG or a complete experiment JSON.

The saved collection is never presented as live search output. Local retrieval smoke-test snapshots are excluded from version control and are not fallback search results.

## What works without a local LLM

- All three sourced template images are bundled, with attribution in their JSON annotations. You can upload a replacement image.
- Deterministic weighted graph matching, consistent role mappings, explicit preference comparison, confidence weighting, contradiction penalties, and abstention.
- Historical news demonstrations; fictional situations that exercise extraction → matching → rendering.
- Parallel multi-feed topic search, source URLs, dates, publisher diversity, deduplication with combined retrieval provenance, per-feed diagnostics, and concurrent best-effort article text.
- A validated graph editor, read-only JSON research view, graph diagrams, editable mapped captions, PNG download, and local run records.
- A built-in language parser for common relationships, disproportionate attention, resource shifts, reassurance amid adversity, explicit causal statements, and short local pronoun references. Explicit ontology clauses also work.

The fallback parser is **not** a general prose extractor. It now handles, for example, `my friend has a girlfriend but has been hanging out with his other friend too much`. That produces an Agent, existing Commitment, attention Action, and Alternative. Neglect and preference are marked **inferred**, with explanations, at confidences 0.65 and 0.75; the structural score is 0.795 with interpretations enabled. It makes no assertion of attraction or cheating. Turn off inferred relationships and the recommendation disappears. Ordinary friendship, explicit negation, a different actor, or ambiguous intervening subjects do not receive the same match.

These are transparent language rules, not trained language understanding. Unsupported claims remain unknown; arbitrary prose can still require graph editing or an existing Ollama model. Coreference is deliberately local and bounded. The rules never receive template annotations or compute matching scores. Input graphs are bounded rather than failing on long passages.

## Optional Ollama

No Ollama installation or model was available on this machine during development. If you already run it at `http://127.0.0.1:11434`, choose a model from the sidebar and click **Extract this source**. The backend uses `/api/tags` and `/api/generate`, temperature zero, and a structured JSON schema. Model inference was not integration-tested here.

The extractor sees the source, shared vocabulary, and event JSON schema. It does **not** see template names, template graph structures, captions, or match scores. A regression test checks for leakage of template metadata into the extraction prompt. Retrieved text is JSON-quoted as untrusted data. Structured output is validated for types, relation endpoints, confidence bounds, and verbatim evidence. Those checks do not prove the truth of an LLM's interpretation; review it in the UI.

Live articles are initially processed by the built-in language parser. The headline, summary, and accessible body are included. Choose an Ollama model and use either the selected-article extraction button or **Analyze all retrieved articles**. Local model calls in batch mode run sequentially to avoid overloading one inference server; feed and page retrieval run concurrently.

## Architecture

```text
app.py                        Streamlit interaction and research views
src/models.py                 Pydantic event schema, ontology hierarchy, evidence validation
src/ontology_extractor.py     Backend dispatch and optional template-blind Ollama extraction
src/language_rules.py         Evidence-backed everyday-language rules, version language-rules-0.2
src/news_retrieval.py         Six concurrent feeds, relevance/time filters, diversity, diagnostics, page text
src/graph_matcher.py          NetworkX multigraph and exhaustive role assignment
src/image_renderer.py         Role-label captions and Pillow PNG rendering
src/evaluation.py             Local JSON run records with package/model/config metadata
ontology/schema.json          Small versioned shared vocabulary
memes/annotations/*.json      Human-editable template roles, edges, weights, caption boxes
memes/templates/*.jpg         Sourced image assets
data/news_examples.json       Hand-annotated historical news, with provenance and caveats
data/manual_examples.json     Fictional offline extraction demonstrations
tests/                        Independent matcher tests and app smoke checks
outputs/                      Example PNGs and reproducible demo results
```

JSON template files can be edited directly; reload the app to use changes. Event graphs can be edited through tables or validated JSON in the app. Runtime changes remain in session state until saved as a run. Saved runs are under `outputs/runs/` and contain the source, extraction backend/model name, full event graph, full template annotations, configuration, mapping, scores, captions, feedback, and package versions.

The shared vocabulary adds `Action`, `NegativeSituation`, `NegativeOutcome`, `performs`, and `predictably_causes`. These make agency, adverse circumstances, and foreseeability explicit. `predictably_causes` entails `causes`; the clause parser materializes that entailment. General model output still needs both edges to receive both weights. Public reassurance does not imply private belief or psychological denial.

## Matching mathematics

Let template roles be \(R\), event entities be \(V\), and template edges be \(E\). Enumerate type-compatible, injective assignments \(f:R\to V\cup\{\bot\}\). `Institution → Group → Agent` is a permitted type hierarchy. \(\bot\) denotes an unassigned role.

Assignments first maximize the number of mapped roles. Within that set, maximize:

\[
S(f)=\operatorname{clip}_{[0,1]}\left[\frac{\sum_{e\in E} w_e c^+_e(f)-\lambda\sum_{e\in E}w_e c^-_e(f)}{\sum_{e\in E}w_e}\right].
\]

- \(w_e\) is the annotation's configurable edge weight.
- \(c^+_e\) is the maximum confidence among eligible positive event edges with the same direction, predicate, endpoints, and comparison entity.
- \(c^-_e\) is the maximum confidence among explicitly negated assertions of that exact edge. A normal `contradicts` predicate is an ontology edge, distinct from negating an assertion.
- Missing evidence contributes zero. Opposite directions do not match. Duplicated assertions cannot inflate a score.
- \(\lambda\) is the contradiction penalty, default 1. Inferred edges are eligible only when enabled.
- Maximum role coverage prevents dropping a known entity solely to escape a contradiction. Label wording never enters the score.

For ternary preference, the edge is `A prefers C over B`; all three endpoints must preserve the same mapping used for `A committed_to B` and `A neglects B`.

A recommendation requires both the threshold (default **0.70**) **and all essential edges**, with no explicitly contradicted essential edge. Partial scores remain visible even when the app returns **No suitable meme found**. Weights and required flags live in the JSON annotations; threshold and contradiction penalty are adjustable in the UI. This conservative essential-edge rule is a deliberate simplification for this demo.

Confidence is an annotation/extraction input, not a calibrated probability. These hand-set scores measure structural coverage, not probability of truth or humor quality. The algorithm enumerates all compatible assignments for three roles; event graphs are bounded to 18 entities and 60 relationships.

## Verify and reproduce

From the workspace root:

```sh
.venv/bin/python -m pytest -q meme2ontology/tests -c meme2ontology/pytest.ini
.venv/bin/python meme2ontology/demo.py
```

Alternatively, inside `meme2ontology`, use `../.venv/bin/python -m pytest -q`.

The test suite includes the reported everyday-language sentence, related phrasings and nearby negative controls, bounded extraction, concurrent feed retrieval with a simulated provider failure, publisher diversity, provenance, relevance/time filters, app batch-search interaction, two independent graph positives per template, a disconnected-actor negative per template, an incomplete graph per template, unrelated situations, renamed labels and IDs, reversed causation, a mismatched preference comparison, duplicate evidence, negation penalties, inference toggles, typed validation, source evidence, prompt separation, PNG integrity, and Streamlit interactions. Validation: **63 tests passed**. These synthetic cases are not evidence of generalization.

`demo.py` writes one fictional example PNG for each template, two labeled news-example PNGs, and `outputs/demo_results.json`. The Unity case generates no recommendation.

## Limits and next experiment

The biggest remaining issue is **event extraction**, not the mechanics of matching. RSS titles often lack enough relational evidence. Aggregator redirects, publisher access restrictions, paywalls, and missing text reduce coverage. Six feeds are queried independently; individual failures are visible and do not abort the remaining results. The app does not bypass those restrictions. Cross-source deduplication is approximate title similarity, not event clustering. The graph editor and source-paste mode are dependable fallbacks.

This version omits the original prompt's TF-IDF and direct-LLM baselines, three generated joke variants, large evaluation workflow, and automatic graph extraction across many events. Captions are mapped role labels that you can edit, so the renderer adds no factual allegations of its own. Model version hashes are not recorded; optional Ollama records the selected model name. Uploaded image bytes are not stored in run records.

Next, annotate a small, unseen set of news articles *without looking at templates*, then compare graph selection against keyword similarity and blinded human judgments. Measure abstention and unsupported-edge rates as well as selection accuracy. Test extraction separately from matching, and evaluate an existing local model if available.

Image sources and rights holders are recorded in each template annotation. These are copyrighted meme templates used in a private local research demo, not assets represented as openly licensed. Replace them through the upload control if you prefer your own assets.
