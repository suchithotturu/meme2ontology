# Meme2Ontology — local prototype v0.4

Convert a supplied situation into a typed event graph, derive auditable relationships from shared ontology rules, and find a consistent mapping to meme roles. Distracted Boyfriend, This Is Fine, and Surprised Pikachu are bundled. Templates are data files; extraction never reads their names, graphs, weights, or captions.

## Start

From the workspace root:

```sh
./meme2ontology/run.sh
```

Open [the local app](http://127.0.0.1:8501). For a fresh environment:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r meme2ontology/requirements.txt
./meme2ontology/run.sh
```

Python 3.9 or later. The default spaCy English parser runs locally without an API key or LLM server. Dependencies include its small pretrained model. Syntax is learned; ontology mapping is explicit semantic rules. No model has been fine-tuned for this project.

## Try the approach

1. Open **Paste a situation** and choose **Deterministic language rules** in the sidebar.
2. Enter `DMK voting with BJP instead of Congress for delimitation` and click **Extract and match**.
3. With interpretations enabled, Distracted Boyfriend scores **0.7762**: A = DMK, B = Congress, C = BJP. Extraction supplies preference (0.9) and a presupposed commitment (0.75); the ontology derives relative neglect at `min(0.9, 0.75) × 0.85 = 0.6375`.
4. Inspect the inferred relationship's evidence and rule rationale. Disable **Include inferred relationships**: the app abstains. The input's contrast presupposes an expected choice; it does not prove an actual prior alliance, private motives, or permanent realignment.
5. Try `The CEO says things are under control amid layoffs and protests`, or `The company ignored warnings and raised fees, triggering backlash then expressed shock`. The rule pipeline selects This Is Fine and Surprised Pikachu respectively.

The trained parser remains the default backend. Its richer syntax mapping can differ in confidence and coverage from the deterministic backend. A clearly labeled rules fallback handles constructions outside its mapping. The original girlfriend sentence and the longer DMK alliance scenario remain covered through the regular user flow.

**News matches** includes labeled historical demonstrations with hand-authored graphs. **Find live news** queries Google News, Bing News, BBC, The Guardian, NPR, and Al Jazeera concurrently. Returned stories are parsed against every loaded template. Coverage diagnostics show feed failures, counts, and publisher diversity. Access restrictions and sparse summaries can leave insufficient evidence. Saved examples are never substituted for live search results.

The graph editor, source paste, editable captions, PNG download, and experiment JSON remain available. Saved runs under `outputs/runs/` include source text, entities, relations, inference rationales, matching configuration, full template annotations, captions, and extractor metadata.

## Architecture and contracts

```text
ontology/schema.json          Types, predicate endpoint constraints, declarative entailments
src/text_utils.py             Canonical labels, normalized excerpts, sentence numbering
src/models.py                 Events, template models, evidence checks, partial sanitization
src/semantic_parser.py        Learned syntax plus explicit semantic mapping and rules fallback
src/language_rules.py         Template-blind deterministic language constructions
src/ontology_extractor.py     Extractor registry, Ollama/API adapters, one repair attempt
src/inference.py              Pure canonicalization and bounded forward chaining
src/graph_matcher.py          Validated templates, MRV backtracking and score bounds
src/news_retrieval.py         Concurrent feeds, filters, diversity and page retrieval
src/image_renderer.py         Mapped role labels, caption trimming and PNG rendering
src/evaluation.py             Local experiment records and environment metadata
app.py / demo.py              Interactive app and reproducible offline examples
memes/annotations/*.json      Template roles, relationships, weights and caption placement
```

Ontology version **0.2.0** retains legacy types for old graph files. New extraction uses what entities are: a party or person stays an Agent, an organization can be a Group/Institution, and an activity can be an Action. “Existing commitment” and “preferred alternative” are roles assigned by graph structure. `prefers`, `committed_to`, `neglects`, and `desires` accept Entity targets; preferences include an explicit comparison.

`MemeTemplate`, `TemplateRole`, and `TemplateEdge` validate every annotation on load. Unknown types/predicates, invalid endpoints or comparisons, nonpositive weights, and unknown caption roles fail immediately with the offending filename. A missing optional image uses a blank preview where a user can upload an image.

Relations carry status, confidence, rationale, exact evidence, and optional 1-based `evidence_sentences`. Multiple excerpts use ` ... ` between segments. Validation normalizes whitespace and smart quotes and checks each segment against the input plus sentence-index bounds. This checks grounding, not whether an excerpt logically proves the relation. `sanitize_event` preserves valid graph fragments and records rejected entities/edges in `unknowns` without mutating the raw input.

`normalize_event` merges canonical labels only when their ontology types are compatible, retaining the more specific type and rewriting IDs including comparisons. Invalid merged choice/causal loops are removed with an explanation. `expand_entailments` interprets the schema's declarative rules for at most four rounds and 60 relations:

- `predictably_causes(x,y)` implies `causes(x,y)` with factor 1.0.
- `prefers(a,c,comparison=b)` and `committed_to(a,b)` imply `neglects(a,b)` with factor 0.85.
- `claims(a,p)` and `contradicts(p,s)` imply `experiences(a,s)` when s is a NegativeSituation, with factor 0.75.

Derived edges are inferred, use the minimum premise confidence times the factor, and combine premise excerpts and sentence indices. An explicit negative blocks the corresponding positive inference. Equal or stronger existing assertions are not duplicated. Input Events are copied; repeated matching does not mutate extraction results.

## Matching

The matcher prefilters type-compatible candidates by incident predicate evidence, orders roles by candidate count (MRV), and uses injective recursive backtracking with optimistic score bounds. Roles can be unassigned. It does not enumerate a Cartesian product of all entities.

For assignment f:

```text
score(f) = clip((Σ weight × positive_confidence
                − penalty × Σ weight × negative_confidence) / Σ weight, 0, 1)
```

Each edge uses the maximum eligible positive/negative confidence for its exact direction, predicate, endpoints, and comparison. Duplicate assertions cannot inflate scores. Positive interpretations are excluded when disabled; explicit negatives remain effective. An unassigned role cannot hide a contradiction when incident evidence uniquely anchors its entity.

Assignments prioritize essential-edge completion without contradiction, then score, essential coverage, absence of essential contradiction, and role coverage. Zero-score completions never get a completion bonus over positive partial evidence. A recommendation requires **all essential edges**, **no essential contradiction**, and the threshold (default 0.70). Partial scores remain visible. These scores describe structural fit; confidence weights are hand-set and are not calibrated probabilities.

The Event contract permits up to 64 entities and 60 relations; deterministic extraction and LLM prompting use smaller working limits. Tests cover dense 18-entity events and a six-role template within 50 ms on the development machine. Worst-case matching remains combinatorial; this is not an unlimited-scale guarantee.

## Optional models and registry

For Ollama already running at `http://127.0.0.1:11434`, refresh local models and select one in the sidebar. The adapter uses `/api/tags` and `/api/generate` with temperature zero and the Event JSON schema.

For an OpenAI-compatible chat-completions endpoint, configure the environment before starting Streamlit:

```sh
export LLM_BASE_URL='http://127.0.0.1:1234/v1'
export LLM_MODEL='your-model-name'
# Set LLM_API_KEY if the endpoint requires authentication.
./meme2ontology/run.sh
```

The API option appears when a model plus base URL or key is configured. If only a key/model are set, the default base URL is `https://api.openai.com/v1`. Requests go to `/chat/completions` using JSON-object output; endpoints must support that contract. No heavy client SDK is required. Both LLM adapters see numbered source sentences, the ontology, Event schema, and three domain-diverse examples. They receive one validation repair attempt with the exact error; remaining malformed edges are sanitized. Valid grounded negative edges from the first attempt are retained if repair omits them. Transport/authentication errors are reported by the app. Provider contracts are tested with mocks; live LLM inference has not been validated here.

Custom extractors implement `extract(text) -> Event` and a `version` string, then call `register_extractor(name, extractor)`. `FunctionExtractor(callable, version)` adapts a function. Registered providers appear in the backend selector. Preserve template blindness when adding a provider.

## Add a template or inference rule

Drop a JSON file into `memes/annotations/`, then reload the app. No extractor or matcher changes are needed for graphs expressible in the existing ontology:

```json
{
  "id": "filtering_choices",
  "name": "Filtering choices",
  "roles": {"A": {"type": "Agent"}, "B": {"type": "Entity"}, "C": {"type": "Entity"}},
  "relationships": [
    {"source": "A", "relation": "rejects", "target": "B", "weight": 1, "required": true},
    {"source": "A", "relation": "prefers", "target": "C", "comparison": "B", "weight": 1, "required": true}
  ]
}
```

`Alex rejects spam. Alex prefers email over spam.` matches this fourth template. Add optional `image_path`, attribution/source metadata, descriptions, and normalized caption boxes for a rendered template. Tests validate, load, rank, and display a fourth annotation dynamically.

General entailments live in `ontology/schema.json`. Pattern strings beginning with `?` bind variables across premises. Endpoint constraints can use `source_type`, `target_type`, or `comparison_type` (a type string or list); a `types` dictionary can constrain bound entity variables. Example:

```json
{
  "id": "foreseeable_is_causal",
  "if": [{"source": "?x", "relation": "predictably_causes", "target": "?y"}],
  "then": {"source": "?x", "relation": "causes", "target": "?y"},
  "confidence_factor": 1.0,
  "rationale": "A foreseeable causal consequence is also a causal consequence."
}
```

New predicates belong in the shared ontology with endpoint constraints. The generic deterministic explicit-predicate path and LLM prompt pick up the vocabulary; understanding new natural paraphrases may still require a general language rule or a stronger extractor. Adding template JSON does not itself teach language understanding.

## Verify and limitations

From the workspace root:

```sh
.venv/bin/python -m pytest -q meme2ontology/tests -c meme2ontology/pytest.ini
.venv/bin/python meme2ontology/demo.py
.venv/bin/python meme2ontology/benchmark_parser.py
```

See [the refactor report](experiments/REFACTOR_REPORT.md) for exact pytest output, changed files, and acceptance coverage, and [the development benchmark](experiments/PARSER_BENCHMARK.md) for parser measurements. Generated artifacts stay under ignored `outputs/`.

Extraction is still the main limitation: lexical coverage, ambiguous grammar, long-range coreference, temporal scope, and negation scope can fail. Pragmatic inferences can overinterpret contrast or a reassuring claim. Inspect their rationale and compare stated-only results. News text availability and title deduplication remain imperfect. The synthetic development tests are not held-out evidence of accuracy or humor quality. A useful next experiment is a template-blind, unseen article set measuring unsupported edges and abstention as well as selection accuracy.

Image sources and rights holders are recorded in annotations. Bundled meme images are not represented as openly licensed assets.
