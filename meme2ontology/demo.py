"""Offline v1.0 smoke demo: validates ontology/templates, runs exact matching, and renders 3 PNGs."""
import json
from src.models import NarrativeEdge, NarrativeEntity, NarrativeGraph, ROOT
from src.ontology_loader import load_ontology, load_templates
from src.graph_matcher import match_graph
from src.renderer import captions_for, render


def _sample_graphs():
    return [
        NarrativeGraph(
            article_id="demo_dmk",
            entities=[
                NarrativeEntity(id="e1", canonical_name="dmk", display_label="DMK", type="Agent"),
                NarrativeEntity(id="e2", canonical_name="congress", display_label="Congress Ally", type="Agent"),
                NarrativeEntity(id="e3", canonical_name="bjp", display_label="BJP Bill", type="Option"),
            ],
            edges=[
                NarrativeEdge(source_id="e1", relation="aligned_with", target_id="e2", support_tier="explicit", quote="longtime coalition ally Congress", sentence_ids=[1]),
                NarrativeEdge(source_id="e1", relation="pivots_to", target_id="e3", comparison_id="e2", support_tier="explicit", quote="voted with BJP instead of Congress", sentence_ids=[1]),
            ],
        ),
        NarrativeGraph(
            article_id="demo_pikachu",
            entities=[
                NarrativeEntity(id="e1", canonical_name="streaming giant", display_label="Streaming Giant", type="Agent"),
                NarrativeEntity(id="e2", canonical_name="fee hike", display_label="Doubling Subscription Fees", type="Action"),
                NarrativeEntity(id="e3", canonical_name="churn", display_label="Mass Subscriber Cancellations", type="Situation"),
            ],
            edges=[
                NarrativeEdge(source_id="e1", relation="performs", target_id="e2", support_tier="explicit", quote="doubled subscription fees", sentence_ids=[1]),
                NarrativeEdge(source_id="e2", relation="foreseeably_causes", target_id="e3", support_tier="explicit", quote="despite analyst warnings of churn", sentence_ids=[1]),
                NarrativeEdge(source_id="e1", relation="shocked_by", target_id="e3", support_tier="pragmatic", quote="scrambled after cancellations surged", sentence_ids=[2]),
            ],
        ),
        NarrativeGraph(
            article_id="demo_fine",
            entities=[
                NarrativeEntity(id="e1", canonical_name="ceo", display_label="Tech CEO", type="Agent"),
                NarrativeEntity(id="e2", canonical_name="outage", display_label="Global Server Meltdown", type="Situation"),
                NarrativeEntity(id="e3", canonical_name="reassurance", display_label="Operations Are Smooth", type="Claim"),
            ],
            edges=[
                NarrativeEdge(source_id="e1", relation="faces", target_id="e2", support_tier="explicit", quote="global outage entered its third day", sentence_ids=[1]),
                NarrativeEdge(source_id="e1", relation="asserts", target_id="e3", support_tier="explicit", quote="insisted operations remain smooth", sentence_ids=[1]),
                NarrativeEdge(source_id="e3", relation="clashes_with", target_id="e2", support_tier="pragmatic", quote="smooth while servers burned offline", sentence_ids=[1]),
            ],
        ),
    ]


def main():
    ontology = load_ontology()
    library = load_templates(ontology)
    by_id = {t.template_id: t for t in library}
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    summary = []

    for graph in _sample_graphs():
        winner, runner_ups, skip_reason = match_graph(graph, library, allow_pragmatic_leaps=True)
        assert winner is not None, f"Expected match for {graph.article_id}: {skip_reason}"
        tpl = by_id[winner.template_id]
        png = render(tpl, captions_for(winner, tpl))
        out_path = output / f"{graph.article_id}_{tpl.template_id}.png"
        out_path.write_bytes(png)
        print(f"{graph.article_id} -> {winner.template_name} ({winner.match_tier}) -> {out_path.name}")
        summary.append({
            "article_id": graph.article_id,
            "winner": winner.model_dump(),
            "runner_ups": [r.model_dump() for r in runner_ups],
        })

    (output / "demo_v1_results.json").write_text(json.dumps({"ontology_version": ontology.version, "results": summary}, indent=2))
    print(f"Rendered {len(summary)} PNGs to {output}")


if __name__ == "__main__":
    main()
