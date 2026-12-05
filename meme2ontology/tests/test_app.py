"""Offline Streamlit UI smoke tests for Meme2Ontology v1.0 (no Ollama required)."""
from streamlit.testing.v1 import AppTest
from src.models import (
    ArticlePipelineResult, NarrativeEdge, NarrativeEntity,
    NarrativeGraph, ROOT,
)
from src.graph_matcher import match_graph
from src.ontology_loader import load_templates


def test_v1_app_boots_with_clean_sidebar_and_no_legacy_selectors():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert app.selectbox(key="v1_model_select").value == "qwen3.5:9b"
    assert app.radio(key="v1_matching_mode").value == "Playful (Default)"
    assert app.slider(key="v1_max_chars").value == 3500
    # Ensure no legacy spaCy/rules selector remains.
    assert not any("spacy" in str(sb.options).lower() for sb in app.selectbox)


def test_v1_paste_tab_renders_matched_card_and_receipts(monkeypatch):
    from src import graph_matcher

    def fake_pipeline(article, config=None, ontology=None, templates=None, transport=None, render_output_dir=None):
        graph = NarrativeGraph(
            article_id=article.article_id,
            entities=[
                NarrativeEntity(id="e1", canonical_name="dmk", display_label="DMK", type="Agent"),
                NarrativeEntity(id="e2", canonical_name="congress", display_label="Congress", type="Agent"),
                NarrativeEntity(id="e3", canonical_name="bjp", display_label="BJP", type="Agent"),
            ],
            edges=[
                NarrativeEdge(source_id="e1", relation="aligned_with", target_id="e2", support_tier="explicit", quote="longtime coalition ally Congress", sentence_ids=[1]),
                NarrativeEdge(source_id="e1", relation="pivots_to", target_id="e3", comparison_id="e2", support_tier="explicit", quote="voted alongside BJP", sentence_ids=[1]),
            ],
        )
        winner, runner_ups, skip = match_graph(graph, load_templates(), allow_pragmatic_leaps=True)
        return ArticlePipelineResult(
            article=article, status="matched", graph=graph, winner=winner,
            runner_ups=runner_ups, overall_skip_reason=skip, latency_ms=12.0,
        )

    monkeypatch.setattr(graph_matcher, "run_article_pipeline", fake_pipeline)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    next(b for b in app.button if b.label == "Extract and match").click().run()
    assert not app.exception
    assert any("Distracted Boyfriend" in m.value for m in app.markdown)
    assert any("Strong Match" in m.value for m in app.markdown)
