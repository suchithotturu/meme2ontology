# Meme2Ontology

A local prototype that maps situations and news onto meme templates through an explicit shared ontology. Three templates are bundled; more can be added as validated JSON annotations without changing extraction or matching code.

Current status: live retrieval returns articles, but automatic relationship extraction remains unreliable on real news. See the [development handoff](meme2ontology/experiments/HANDOFF.md) for the reproduced failures and the agreed research direction.

- A pretrained English dependency parser, a deterministic rules backend, optional Ollama, and optional OpenAI-compatible extraction.
- Physical entity types, situational roles in templates, and auditable ontology entailments with confidence and source excerpts.
- Pruned graph matching with consistent role assignments, contradiction penalties, and abstention.
- Concurrent news retrieval from six feeds, per-feed diagnostics, editable graphs, captions, and PNG export.

## Run

Python 3.9 or later, from the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r meme2ontology/requirements.txt
./meme2ontology/run.sh
```

Open [the local app](http://127.0.0.1:8501). The default parser runs locally without an API key or LLM server. The requirements install spaCy and its small pretrained English model. Semantic mapping remains explicit rules over learned syntax; no semantic model was fine-tuned.

In **Paste a situation**, enter `DMK voting with BJP instead of Congress for delimitation`. With **Deterministic language rules** and inferred relationships enabled, this selects Distracted Boyfriend at **0.7762**, mapping actor **DMK**, existing commitment **Congress**, and alternative **BJP**. Relative neglect is derived by the ontology, with its evidence and rationale visible. This treats the input as a supplied scenario; it does not verify political history.

## Verify

```sh
.venv/bin/python -m pytest -q meme2ontology/tests -c meme2ontology/pytest.ini
.venv/bin/python meme2ontology/demo.py
.venv/bin/python meme2ontology/benchmark_parser.py
```

See the [refactor report](meme2ontology/experiments/REFACTOR_REPORT.md) for acceptance tests and changed files, the [parser development benchmark](meme2ontology/experiments/PARSER_BENCHMARK.md) for measured timings, and [project documentation](meme2ontology/README.md) for inference, matching, configuration, and extension hooks.

Generated images, experiment records, local news snapshots, virtual environments, and environment files are excluded from Git. Template images retain their original copyrights; no open-source license for those assets is asserted.
