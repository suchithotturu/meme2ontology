"""Offline v1.0 acceptance test suite (runs cleanly with zero network / zero Ollama)."""
from io import BytesIO
import json
from PIL import Image
import pytest
from src.models import (
    AppConfig, IndexedSentence, NarrativeEdge, NarrativeEntity,
    NarrativeGraph, NarrativeGraphExtractionPayload, NormalizedArticle,
)
from src.ontology_loader import (
    build_extraction_json_schema, load_ontology, load_templates,
    render_ontology_glossary, validate_edge_against_ontology,
)
from src.ontology_extractor import (
    build_system_prompt, check_ollama_version, extract_narrative_graph,
    verify_and_normalize_graph, verify_quote,
)
from src.graph_matcher import match_graph, match_template, run_article_pipeline
from src.news_retrieval import (
    load_article_snapshot, normalize_article, normalize_pasted_text,
    save_article_snapshot,
)
from src.renderer import captions_for, measure_layout, render


# ---------------------------------------------------------------------------
# 1. Ontology loader & dynamic JSON schema $defs enum injection
# ---------------------------------------------------------------------------

def test_ontology_schema_and_dynamic_enum_injection():
    ontology = load_ontology()
    assert set(ontology.entity_types.keys()) == {"Agent", "Action", "Situation", "Claim", "Option"}
    assert set(ontology.predicates.keys()) == {
        "aligned_with", "pivots_to", "neglects", "performs", "foreseeably_causes",
        "shocked_by", "faces", "asserts", "clashes_with", "accuses", "pressured_by",
    }
    assert ontology.predicates["pivots_to"].requires_comparison is True
    assert all(not spec.requires_comparison for name, spec in ontology.predicates.items() if name != "pivots_to")

    schema = build_extraction_json_schema(ontology)
    assert schema["required"] == ["entities", "edges"]
    assert "sentence_ids" in schema["$defs"]["NarrativeEdge"]["required"]
    assert schema["$defs"]["NarrativeEdge"]["properties"]["sentence_ids"]["minItems"] == 1
    assert schema["$defs"]["NarrativeEntity"]["properties"]["type"]["enum"] == list(ontology.entity_types.keys())
    assert schema["$defs"]["NarrativeEdge"]["properties"]["relation"]["enum"] == list(ontology.predicates.keys())

    glossary = render_ontology_glossary(ontology)
    for pred in ontology.predicates:
        assert pred in glossary
    prompt = build_system_prompt(ontology)
    for forbidden in ("Distracted Boyfriend", "Surprised Pikachu", "This Is Fine", "boyfriend", "pikachu"):
        assert forbidden.casefold() not in prompt.casefold()


def test_templates_validate_against_schema_and_reject_invalid(tmp_path):
    ontology = load_ontology()
    templates = load_templates(ontology)
    assert [t.template_id for t in templates] == ["distracted_boyfriend", "surprised_pikachu", "this_is_fine"]

    bad_tpl = templates[0].model_dump()
    bad_tpl["required_edges"][0]["relation"] = "invented_predicate"
    bad_file = tmp_path / "bad_templates.json"
    bad_file.write_text(json.dumps({"templates": [bad_tpl]}))
    with pytest.raises(ValueError, match="unknown predicate"):
        load_templates(ontology, bad_file)


# ---------------------------------------------------------------------------
# 2. Verbatim quote verification, canonicalization, 6-word cap & targeted repair
# ---------------------------------------------------------------------------

def test_sentence_anchored_grounding_validates_sentence_ids_and_nonempty_quote():
    raw = 'The CEO insisted “operations remain stable” — even as servers crashed across Europe. Analysts warned of failure.'
    # Sentence-anchored receipts allow paraphrased/stretched quotes when anchored to valid 1-based [S#] IDs.
    assert verify_quote("CEO claimed everything is smooth despite crashes", raw, [1], 2) == []
    assert verify_quote("operations remain stable ... Analysts warned of failure", raw, [1, 2], 2) == []

    bad_sentence = verify_quote("operations remain stable", raw, [5], 2)
    assert bad_sentence and "out of range" in bad_sentence[0]

    missing_ids = verify_quote("operations remain stable", raw, [], 2)
    assert missing_ids and "missing sentence_ids" in missing_ids[0]

    empty_quote = verify_quote("   ", raw, [1], 2)
    assert empty_quote and "Empty quote" in empty_quote[0]


def test_entity_canonicalization_six_word_cap_and_edge_remapping():
    ontology = load_ontology()
    article = normalize_pasted_text("The DMK allied with Congress, then DMK voted with BJP instead of Congress.")
    payload = NarrativeGraphExtractionPayload(
        entities=[
            NarrativeEntity(id="e1", canonical_name="The DMK", display_label="The Very Long Ruling Dravida Munnetra Kazhagam Party", type="Agent"),
            NarrativeEntity(id="e2", canonical_name="dmk.", display_label="DMK", type="Agent"),
            NarrativeEntity(id="e3", canonical_name="Congress", display_label="Congress", type="Agent"),
            NarrativeEntity(id="e4", canonical_name="BJP", display_label="BJP", type="Agent"),
        ],
        edges=[
            NarrativeEdge(source_id="e1", relation="aligned_with", target_id="e3", support_tier="explicit", quote="DMK allied with Congress", sentence_ids=[1]),
            NarrativeEdge(source_id="e2", relation="pivots_to", target_id="e4", comparison_id="e3", support_tier="explicit", quote="DMK voted with BJP instead of Congress", sentence_ids=[1]),
            NarrativeEdge(source_id="e2", relation="neglects", target_id="e3", support_tier="pragmatic", quote="out-of-range sentence anchor", sentence_ids=[99]),
        ],
    )
    graph, errors, raw_count, schema_errors = verify_and_normalize_graph(payload, article, ontology)
    assert raw_count == 3
    assert schema_errors == 0
    assert len(graph.entities) == 3  # e1 and e2 merged into e1
    assert all(len(e.display_label.split()) <= 6 for e in graph.entities)
    assert len(graph.edges) == 2
    assert graph.dropped_ungrounded_count == 1
    assert all(edge.source_id == "e1" for edge in graph.edges)
    assert errors and "out of range" in errors[0]


def test_targeted_repair_triggers_on_schema_error_and_preserves_negation():
    ontology = load_ontology()
    article = normalize_pasted_text("DMK allied with Congress. DMK did not break with Congress.")
    # Even with only 1/3 schema error (comparison_id on neglects), Stage 1b triggers max-1 targeted repair.
    broken = {
        "entities": [
            {"id": "e1", "canonical_name": "DMK", "display_label": "DMK", "type": "Agent", "aliases": []},
            {"id": "e2", "canonical_name": "Congress", "display_label": "Congress", "type": "Agent", "aliases": []},
        ],
        "edges": [
            {"source_id": "e1", "relation": "aligned_with", "target_id": "e2", "polarity": "positive", "support_tier": "explicit", "quote": "DMK allied with Congress", "sentence_ids": [1]},
            {"source_id": "e1", "relation": "neglects", "target_id": "e2", "comparison_id": "e1", "polarity": "negated", "support_tier": "explicit", "quote": "DMK did not break with Congress", "sentence_ids": [2]},
        ],
    }
    repaired = {
        "entities": broken["entities"],
        "edges": [
            {"source_id": "e1", "relation": "aligned_with", "target_id": "e2", "polarity": "positive", "support_tier": "explicit", "quote": "DMK allied with Congress", "sentence_ids": [1]},
            {"source_id": "e1", "relation": "neglects", "target_id": "e2", "polarity": "negated", "support_tier": "explicit", "quote": "DMK did not break with Congress", "sentence_ids": [2]},
        ],
    }
    calls = []
    replies = iter([json.dumps(broken), json.dumps(repaired)])

    def fake_transport(messages, schema, config):
        calls.append(messages)
        return next(replies)

    graph = extract_narrative_graph(article, AppConfig(max_repair_retries=1), ontology, transport=fake_transport)
    assert len(calls) == 2
    assert "REPAIR REQUIRED" in calls[1][-1]["content"]
    assert graph.dropped_ungrounded_count == 0
    assert any(e.polarity == "negated" for e in graph.edges)


def test_ollama_payload_contract_and_version_warning(monkeypatch):
    captured = {}

    class FakeResp:
        def __init__(self, payload):
            self._payload = payload
        def raise_for_status(self):
            pass
        def json(self):
            return self._payload

    def fake_post(url, json=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return FakeResp({"message": {"content": '{"entities": [], "edges": []}'}})

    monkeypatch.setattr("src.ontology_extractor.requests.post", fake_post)
    monkeypatch.setattr("src.ontology_extractor.requests.get", lambda url, timeout=2.0: FakeResp({"version": "0.35.2"}))

    ver, warning = check_ollama_version("http://localhost:11434")
    assert ver == "0.35.2" and warning and "0.40.0" in warning

    article = normalize_pasted_text("Routine committee schedule announced.")
    cfg = AppConfig(model_name="qwen3.5:9b", think=False, num_ctx=8192, temperature=0.0, request_timeout_sec=30)
    extract_narrative_graph(article, cfg)
    assert captured["url"].endswith("/api/chat")
    assert captured["json"]["think"] is False
    assert captured["json"]["options"] == {"temperature": 0.0, "num_ctx": 8192}
    assert "enum" in captured["json"]["format"]["$defs"]["NarrativeEntity"]["properties"]["type"]


# ---------------------------------------------------------------------------
# 3. Exact injective matcher: gates, modes, anchor cap, contradictions, tie-break
# ---------------------------------------------------------------------------

def _gold_db_graph(tier_aligned="explicit", tier_pivots="explicit", include_neglect=False, negated_pivot=False, attribution=None):
    edges = [
        NarrativeEdge(source_id="a", relation="aligned_with", target_id="b", support_tier=tier_aligned, attribution=attribution, quote="a aligned with b", sentence_ids=[1]),
        NarrativeEdge(source_id="a", relation="pivots_to", target_id="c", comparison_id="b", support_tier=tier_pivots, attribution=attribution, quote="a pivots to c over b", sentence_ids=[2]),
    ]
    if include_neglect:
        edges.append(NarrativeEdge(source_id="a", relation="neglects", target_id="b", support_tier="explicit", quote="a neglects b", sentence_ids=[3]))
    if negated_pivot:
        edges.append(NarrativeEdge(source_id="a", relation="pivots_to", target_id="c", comparison_id="b", polarity="negated", support_tier="explicit", quote="did not pivot", sentence_ids=[3]))
    return NarrativeGraph(
        article_id="g1",
        entities=[
            NarrativeEntity(id="a", canonical_name="dmk", display_label="DMK", type="Agent"),
            NarrativeEntity(id="b", canonical_name="congress", display_label="Congress", type="Agent"),
            NarrativeEntity(id="c", canonical_name="bjp", display_label="BJP", type="Agent"),
        ],
        edges=edges,
    )


def test_matcher_strong_playful_and_strict_modes():
    templates = load_templates()

    # Strong match (100% explicit) works in both Playful and Strict modes.
    strong_graph = _gold_db_graph("explicit", "explicit")
    winner, _, skip = match_graph(strong_graph, templates, allow_pragmatic_leaps=False)
    assert skip is None and winner.template_id == "distracted_boyfriend" and winner.match_tier == "strong"
    assert winner.explicit_ratio == 1.0

    # Playful match (1 explicit, 1 pragmatic): passes Playful, blocked in Strict.
    playful_graph = _gold_db_graph("explicit", "pragmatic")
    w_play, _, _ = match_graph(playful_graph, templates, allow_pragmatic_leaps=True)
    assert w_play is not None and w_play.match_tier == "playful" and w_play.explicit_ratio == 0.5
    w_strict, ru_strict, skip_strict = match_graph(playful_graph, templates, allow_pragmatic_leaps=False)
    assert w_strict is None and "Strict mode" in (skip_strict or "")
    assert ru_strict and ru_strict[0].template_id == "distracted_boyfriend"

    # All-pragmatic matches are eligible as Playful leaps in Playful mode (and blocked in Strict mode).
    all_pragmatic = _gold_db_graph("pragmatic", "pragmatic")
    w_all_play, _, skip_all_play = match_graph(all_pragmatic, templates, allow_pragmatic_leaps=True)
    assert skip_all_play is None and w_all_play is not None and w_all_play.match_tier == "playful"
    assert match_graph(all_pragmatic, templates, allow_pragmatic_leaps=False)[0] is None


def test_matcher_contradiction_blocks_in_all_modes_and_enforces_injectivity():
    templates = load_templates()
    contradicted = _gold_db_graph("explicit", "explicit", negated_pivot=True)
    w, ru, skip = match_graph(contradicted, templates, allow_pragmatic_leaps=True)
    assert w is None and "contradiction" in (skip or "").lower()
    assert ru and ru[0].contradictions

    # Injectivity: cannot bind the same entity to both actor and baseline.
    non_injective = NarrativeGraph(
        article_id="inj",
        entities=[
            NarrativeEntity(id="a", canonical_name="corp", display_label="Corp", type="Agent"),
            NarrativeEntity(id="c", canonical_name="ai", display_label="AI", type="Option"),
        ],
        edges=[
            NarrativeEdge(source_id="a", relation="aligned_with", target_id="a", support_tier="explicit", quote="q1", sentence_ids=[1]),
            NarrativeEdge(source_id="a", relation="pivots_to", target_id="c", comparison_id="a", support_tier="explicit", quote="q2", sentence_ids=[1]),
        ],
    )
    assert match_graph(non_injective, templates)[0] is None


def test_matcher_tie_breaking_and_runner_up_plus_near_miss():
    templates = load_templates()
    # Both distracted_boyfriend (explicit_ratio=1.0, optional boost=1) and this_is_fine (explicit_ratio=1.0, optional=0) eligible,
    # while surprised_pikachu matches 2/3 required edges (near-miss >= 50%).
    multi = NarrativeGraph(
        article_id="multi",
        entities=[
            NarrativeEntity(id="a", canonical_name="party", display_label="Ruling Party", type="Agent"),
            NarrativeEntity(id="b", canonical_name="ally", display_label="Old Ally", type="Agent"),
            NarrativeEntity(id="c", canonical_name="rival", display_label="Rival Bloc", type="Agent"),
            NarrativeEntity(id="s", canonical_name="revolt", display_label="Coalition Revolt", type="Situation"),
            NarrativeEntity(id="p", canonical_name="calm", display_label="Alliance Rock Solid", type="Claim"),
            NarrativeEntity(id="act", canonical_name="vote", display_label="Surprise Bill Vote", type="Action"),
        ],
        edges=[
            NarrativeEdge(source_id="a", relation="aligned_with", target_id="b", support_tier="explicit", quote="q1", sentence_ids=[1]),
            NarrativeEdge(source_id="a", relation="pivots_to", target_id="c", comparison_id="b", support_tier="explicit", quote="q2", sentence_ids=[2]),
            NarrativeEdge(source_id="a", relation="neglects", target_id="b", support_tier="explicit", quote="q3", sentence_ids=[3]),
            NarrativeEdge(source_id="a", relation="faces", target_id="s", support_tier="explicit", quote="q4", sentence_ids=[1]),
            NarrativeEdge(source_id="a", relation="asserts", target_id="p", support_tier="explicit", quote="q5", sentence_ids=[2]),
            NarrativeEdge(source_id="p", relation="clashes_with", target_id="s", support_tier="explicit", quote="q6", sentence_ids=[2]),
            NarrativeEdge(source_id="a", relation="performs", target_id="act", support_tier="explicit", quote="q7", sentence_ids=[1]),
            NarrativeEdge(source_id="act", relation="foreseeably_causes", target_id="s", support_tier="explicit", quote="q8", sentence_ids=[2]),
        ],
    )
    winner, runner_ups, skip = match_graph(multi, templates)
    assert skip is None
    assert winner.template_id == "distracted_boyfriend"  # wins on optional_boost_edges (1 > 0)
    ru_ids = [r.template_id for r in runner_ups]
    assert "this_is_fine" in ru_ids  # eligible runner-up
    assert "surprised_pikachu" in ru_ids  # top near-miss (2/3 required edges)
    sp = next(r for r in runner_ups if r.template_id == "surprised_pikachu")
    assert not sp.eligible and "shocked_by" in sp.diagnostic_reason


def test_single_party_attribution_tie_break():
    templates = load_templates()
    # Two eligible templates with equal explicit_ratio (1.0), optional (0), and unique_sentences (2);
    # distracted_boyfriend has single-party attribution only, while this_is_fine is narrator-reported -> this_is_fine wins!
    graph = NarrativeGraph(
        article_id="attr_tie",
        entities=[
            NarrativeEntity(id="a", canonical_name="minister", display_label="Minister", type="Agent"),
            NarrativeEntity(id="b", canonical_name="ally", display_label="Coalition", type="Agent"),
            NarrativeEntity(id="c", canonical_name="rival", display_label="Rival", type="Agent"),
            NarrativeEntity(id="s", canonical_name="crisis", display_label="Power Crisis", type="Situation"),
            NarrativeEntity(id="p", canonical_name="claim", display_label="Grid Is Fine", type="Claim"),
        ],
        edges=[
            NarrativeEdge(source_id="a", relation="aligned_with", target_id="b", support_tier="explicit", attribution="Opposition Spokesperson", quote="q1", sentence_ids=[1]),
            NarrativeEdge(source_id="a", relation="pivots_to", target_id="c", comparison_id="b", support_tier="explicit", attribution="Opposition Spokesperson", quote="q2", sentence_ids=[2]),
            NarrativeEdge(source_id="a", relation="faces", target_id="s", support_tier="explicit", attribution=None, quote="q3", sentence_ids=[1]),
            NarrativeEdge(source_id="a", relation="asserts", target_id="p", support_tier="explicit", attribution=None, quote="q4", sentence_ids=[2]),
            NarrativeEdge(source_id="p", relation="clashes_with", target_id="s", support_tier="explicit", attribution=None, quote="q5", sentence_ids=[2]),
        ],
    )
    winner, runner_ups, _ = match_graph(graph, templates)
    assert winner.template_id == "this_is_fine"
    assert runner_ups[0].template_id == "distracted_boyfriend"


# ---------------------------------------------------------------------------
# 4. Zero-code extensibility: 4th template loaded from JSON fixture
# ---------------------------------------------------------------------------

def test_zero_code_fourth_template_spiderman_pointing(tmp_path):
    ontology = load_ontology()
    spiderman = {
        "templates": [
            {
                "template_id": "spiderman_pointing",
                "name": "Spider-Man Pointing",
                "priority": 4,
                "image_path": "memes/templates/nonexistent_placeholder.png",
                "roles": {
                    "left": {"allowed_types": ["Agent"], "description": "First accuser"},
                    "right": {"allowed_types": ["Agent"], "description": "Second accuser"},
                },
                "required_edges": [
                    {"source": "left", "relation": "accuses", "target": "right"},
                    {"source": "right", "relation": "accuses", "target": "left"},
                ],
                "optional_boost_edges": [],
                "slot_mapping": {"left_spidey": "left", "right_spidey": "right"},
                "caption_boxes": {"left_spidey": [0.05, 0.7, 0.4, 0.2], "right_spidey": [0.55, 0.7, 0.4, 0.2]},
            }
        ]
    }
    tpl_path = tmp_path / "templates_ext.json"
    tpl_path.write_text(json.dumps(spiderman))
    extended_library = load_templates(ontology) + load_templates(ontology, tpl_path)

    graph = NarrativeGraph(
        article_id="mutual_blame",
        entities=[
            NarrativeEntity(id="e1", canonical_name="dmk", display_label="DMK Leaders", type="Agent"),
            NarrativeEntity(id="e2", canonical_name="congress", display_label="Congress MPs", type="Agent"),
        ],
        edges=[
            NarrativeEdge(source_id="e1", relation="accuses", target_id="e2", support_tier="explicit", quote="DMK accused Congress", sentence_ids=[1]),
            NarrativeEdge(source_id="e2", relation="accuses", target_id="e1", support_tier="explicit", quote="Congress accused DMK", sentence_ids=[1]),
        ],
    )
    winner, _, skip = match_graph(graph, extended_library)
    assert skip is None and winner.template_id == "spiderman_pointing" and winner.match_tier == "strong"
    sp_tpl = next(t for t in extended_library if t.template_id == "spiderman_pointing")
    png = render(sp_tpl, captions_for(winner, sp_tpl))
    img = Image.open(BytesIO(png))
    img.verify()
    assert img.format == "PNG"


# ---------------------------------------------------------------------------
# 5. Renderer bounding-box overflow test on all 3 templates
# ---------------------------------------------------------------------------

def test_renderer_worst_case_six_word_uppercase_never_overflows():
    worst_label = "EXTRAORDINARY CONGRESSIONAL INFRASTRUCTURE APPROPRIATIONS SUBCOMMITTEE CHAIRPERSON"
    assert len(worst_label.split()) == 6
    for tpl in load_templates():
        captions = {slot: worst_label for slot in tpl.slot_mapping}
        measurements = measure_layout(tpl, captions)
        assert set(measurements.keys()) == set(tpl.caption_boxes.keys())
        for slot, m in measurements.items():
            assert m["max_line_w"] <= m["box_w"], f"{tpl.template_id}.{slot} width overflow: {m}"
            assert m["total_h"] <= m["box_h"], f"{tpl.template_id}.{slot} height overflow: {m}"
        png = render(tpl, captions)
        image = Image.open(BytesIO(png))
        image.verify()
        assert image.format == "PNG"


# ---------------------------------------------------------------------------
# 6. Stage 0 normalization, fallback summary, sentence truncation & snapshots
# ---------------------------------------------------------------------------

def test_stage0_normalization_truncation_fallback_and_snapshot_roundtrip(tmp_path):
    long_body = " ".join(f"Sentence number {i} discusses major regional policy developments in full detail." for i in range(1, 60))
    norm = normalize_article({"title": "Headline One", "text": long_body, "summary": "Short summary", "url": "https://example.com/1"}, max_input_chars=400)
    assert norm.truncated is True
    assert len(norm.raw_text) <= 400
    assert norm.used_fallback_summary is False
    assert norm.sentences[0].index == 1 and norm.sentences[0].text == "Headline One"

    paywalled = normalize_article({"title": "Paywalled Story", "text": "", "summary": "CEO insisted growth is strong despite layoffs.", "url": "https://example.com/2"}, max_input_chars=3500)
    assert paywalled.used_fallback_summary is True
    assert "CEO insisted growth is strong" in paywalled.raw_text
    assert len(paywalled.sentences) == 2

    snap = save_article_snapshot([norm, paywalled], tmp_path / "snap.json")
    loaded = load_article_snapshot(snap)
    assert [a.article_id for a in loaded] == [norm.article_id, paywalled.article_id]
