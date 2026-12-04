# Meme2Ontology

A local Python prototype that maps situations and news events onto three meme templates using an explicit shared ontology and a deterministic graph matcher.

- Distracted Boyfriend, This Is Fine, and Surprised Pikachu.
- Evidence-backed event graphs, confidence-weighted scores, consistent role mappings, and abstention when essential relationships are missing.
- Common-language parsing, optional Ollama extraction, and editable graphs.
- Concurrent news retrieval from six feeds with publisher diversity and per-feed diagnostics.
- Streamlit interface, editable captions, PNG export, and local experiment records.

## Run locally

Python 3.9 or later, from the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r meme2ontology/requirements.txt
./meme2ontology/run.sh
```

Open [the local app](http://127.0.0.1:8501). No API key or model download is required. The built-in parser uses limited language rules; arbitrary prose can require graph editing or an existing Ollama model. News examples include explicitly labeled hand-authored graphs and are not evidence of generalization.

## Verify

```sh
.venv/bin/python -m pytest -q meme2ontology/tests -c meme2ontology/pytest.ini
.venv/bin/python meme2ontology/demo.py
```

The demo command generates example memes and structured results locally under `meme2ontology/outputs/`. Generated outputs, local news-retrieval snapshots, virtual environments, and experiment records are excluded from version control.

See [the project documentation](meme2ontology/README.md) for the matching formula, architecture, examples, limitations, and image attribution. Template images retain their original copyrights; no open-source license for those assets is asserted.
