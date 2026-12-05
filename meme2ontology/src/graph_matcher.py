"""Stage 2: Exact injective template matcher with hard gates and deterministic ranking."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Tuple
from .models import (
    AppConfig, ArticlePipelineResult, BoundEdgeEvidence, NarrativeEdge,
    NarrativeEntity, NarrativeGraph, NormalizedArticle, OntologySchema,
    TemplateCandidate, TemplateDefinition, TemplateEdgeConstraint,
)
from .ontology_loader import load_ontology, load_templates
from .text_utils import normalized_text

EdgeKey = Tuple[str, str, str, Optional[str]]


def _dedupe_edges(graph: NarrativeGraph) -> Tuple[Dict[EdgeKey, NarrativeEdge], Dict[EdgeKey, NarrativeEdge]]:
    """Deduplicate by (relation, source_id, target_id, comparison_id).

    Positive edges: explicit beats pragmatic. Negated edges: always retained.
    """
    positives: Dict[EdgeKey, NarrativeEdge] = {}
    negatives: Dict[EdgeKey, NarrativeEdge] = {}

    for edge in graph.edges:
        key: EdgeKey = (edge.relation, edge.source_id, edge.target_id, edge.comparison_id)
        if edge.polarity == "negated":
            prev = negatives.get(key)
            if prev is None or (edge.support_tier == "explicit" and prev.support_tier != "explicit"):
                negatives[key] = edge
        else:
            prev = positives.get(key)
            if prev is None:
                positives[key] = edge
            elif edge.support_tier == "explicit" and prev.support_tier != "explicit":
                positives[key] = edge
            elif edge.support_tier == prev.support_tier and len(set(edge.sentence_ids)) > len(set(prev.sentence_ids)):
                positives[key] = edge
    return positives, negatives


def _single_party_only_attribution(matched: List[BoundEdgeEvidence]) -> bool:
    if not matched:
        return False
    attributions = [normalized_text(item.edge.attribution or "") for item in matched]
    if any(not a for a in attributions):
        return False
    return len(set(attributions)) == 1


def _rank_key(candidate: TemplateCandidate, priority: int) -> Tuple[float, int, int, int, int]:
    return (
        candidate.explicit_ratio,
        len(candidate.matched_optional),
        candidate.unique_sentences,
        int(not _single_party_only_attribution(candidate.matched_required)),
        -priority,
    )


def _evaluate_assignment(
    mapping: Dict[str, Optional[str]],
    entities_by_id: Dict[str, NarrativeEntity],
    template: TemplateDefinition,
    positives: Dict[EdgeKey, NarrativeEdge],
    negatives: Dict[EdgeKey, NarrativeEdge],
    allow_pragmatic_leaps: bool,
) -> TemplateCandidate:
    matched_required: List[BoundEdgeEvidence] = []
    missing_required: List[TemplateEdgeConstraint] = []
    contradictions: List[BoundEdgeEvidence] = []
    matched_optional: List[BoundEdgeEvidence] = []

    for constraint in template.required_edges:
        src = mapping.get(constraint.source)
        tgt = mapping.get(constraint.target)
        cmp_id = mapping.get(constraint.comparison) if constraint.comparison else None
        if not src or not tgt or (constraint.comparison and not cmp_id):
            missing_required.append(constraint)
            continue
        key: EdgeKey = (constraint.relation, src, tgt, cmp_id)
        neg = negatives.get(key)
        pos = positives.get(key)
        if neg is not None:
            contradictions.append(BoundEdgeEvidence(constraint=constraint, edge=neg))
        if pos is not None:
            matched_required.append(BoundEdgeEvidence(constraint=constraint, edge=pos))
        else:
            missing_required.append(constraint)

    for constraint in template.optional_boost_edges:
        src = mapping.get(constraint.source)
        tgt = mapping.get(constraint.target)
        cmp_id = mapping.get(constraint.comparison) if constraint.comparison else None
        if not src or not tgt or (constraint.comparison and not cmp_id):
            continue
        key = (constraint.relation, src, tgt, cmp_id)
        pos = positives.get(key)
        if pos is not None and key not in negatives:
            if allow_pragmatic_leaps or pos.support_tier == "explicit":
                matched_optional.append(BoundEdgeEvidence(constraint=constraint, edge=pos))

    total_req = len(template.required_edges)
    explicit_req = sum(1 for item in matched_required if item.edge.support_tier == "explicit")
    explicit_ratio = round(explicit_req / total_req, 4) if total_req else 0.0
    unique_sentences = len({
        sid
        for item in matched_required + matched_optional
        for sid in item.edge.sentence_ids
    })

    # Eligibility Gates: required edges present, zero contradictions, and Strict/Playful mode.
    all_required_present = len(missing_required) == 0 and len(matched_required) == total_req
    no_contradictions = len(contradictions) == 0
    passes_mode = allow_pragmatic_leaps or (explicit_req == total_req)

    eligible = all_required_present and no_contradictions and passes_mode

    if eligible:
        match_tier = "strong" if explicit_ratio == 1.0 else "playful"
        diagnostic_reason = (
            "All required edges explicitly grounded."
            if match_tier == "strong"
            else f"Playful leap: {explicit_req}/{total_req} required edges explicit."
        )
    else:
        match_tier = "none"
        if contradictions:
            blocked_rels = ", ".join(c.constraint.relation for c in contradictions)
            diagnostic_reason = f"Blocked by explicit contradiction on required edge(s): {blocked_rels}."
        elif not all_required_present:
            missing_rels = ", ".join(c.relation for c in missing_required)
            diagnostic_reason = f"Missing required edge(s): {missing_rels}."
        else:
            diagnostic_reason = "Blocked in Strict mode: one or more required edges are pragmatic rather than explicit."

    bindings = {
        role: entities_by_id[eid]
        for role, eid in mapping.items()
        if eid is not None and eid in entities_by_id
    }
    return TemplateCandidate(
        template_id=template.template_id,
        template_name=template.name,
        eligible=eligible,
        match_tier=match_tier,
        role_bindings=bindings,
        matched_required=matched_required,
        matched_optional=matched_optional,
        missing_required=missing_required,
        contradictions=contradictions,
        explicit_ratio=explicit_ratio,
        unique_sentences=unique_sentences,
        diagnostic_reason=diagnostic_reason,
    )


def _near_miss_key(candidate: TemplateCandidate, priority: int) -> Tuple[int, int, float, int, int]:
    return (
        int(bool(candidate.contradictions)),
        len(candidate.matched_required),
        candidate.explicit_ratio,
        candidate.unique_sentences,
        -priority,
    )


def match_template(
    graph: NarrativeGraph,
    template: TemplateDefinition,
    allow_pragmatic_leaps: bool = True,
) -> TemplateCandidate:
    """Find the best exact injective role assignment for a single template."""
    entities_by_id = {e.id: e for e in graph.entities}
    positives, negatives = _dedupe_edges(graph)
    all_edges = list(positives.values()) + list(negatives.values())

    # Pre-filter role candidates to entities participating in a template-relevant edge.
    incident: Dict[str, set[str]] = defaultdict(set)
    for constraint in template.required_edges:
        for edge in all_edges:
            if edge.relation != constraint.relation:
                continue
            if bool(edge.comparison_id) != bool(constraint.comparison):
                continue
            src = entities_by_id.get(edge.source_id)
            tgt = entities_by_id.get(edge.target_id)
            if not src or not tgt:
                continue
            if src.type in template.roles[constraint.source].allowed_types and tgt.type in template.roles[constraint.target].allowed_types:
                if constraint.comparison:
                    cmp_ent = entities_by_id.get(edge.comparison_id or "")
                    if not cmp_ent or cmp_ent.type not in template.roles[constraint.comparison].allowed_types:
                        continue
                    incident[constraint.comparison].add(cmp_ent.id)
                incident[constraint.source].add(src.id)
                incident[constraint.target].add(tgt.id)

    role_names = list(template.roles.keys())
    candidates_by_role: Dict[str, List[Optional[str]]] = {}
    for role in role_names:
        role_inc = sorted(incident.get(role, set()))
        candidates_by_role[role] = role_inc if role_inc else [None]

    # Order smallest candidate pool first for fast exact enumeration.
    ordered_roles = sorted(role_names, key=lambda r: (len(candidates_by_role[r]), role_names.index(r)))

    best_eligible: Optional[TemplateCandidate] = None
    best_eligible_key = None
    best_ineligible: Optional[TemplateCandidate] = None
    best_ineligible_key = None

    current: Dict[str, Optional[str]] = {}
    used: set[str] = set()

    def backtrack(depth: int) -> None:
        nonlocal best_eligible, best_eligible_key, best_ineligible, best_ineligible_key
        if depth == len(ordered_roles):
            candidate = _evaluate_assignment(
                current, entities_by_id, template, positives, negatives, allow_pragmatic_leaps
            )
            if candidate.eligible:
                key = _rank_key(candidate, template.priority)
                if best_eligible_key is None or key > best_eligible_key:
                    best_eligible = candidate
                    best_eligible_key = key
            else:
                nkey = _near_miss_key(candidate, template.priority)
                if best_ineligible_key is None or nkey > best_ineligible_key:
                    best_ineligible = candidate
                    best_ineligible_key = nkey
            return

        role = ordered_roles[depth]
        options = candidates_by_role[role]
        # Allow unbound (None) for near-miss partial diagnostics when no eligible match exists yet.
        choices = options + ([None] if (None not in options and best_eligible is None) else [])
        for entity_id in choices:
            if entity_id is not None and entity_id in used:
                continue
            current[role] = entity_id
            if entity_id is not None:
                used.add(entity_id)
            backtrack(depth + 1)
            if entity_id is not None:
                used.remove(entity_id)
            del current[role]

    backtrack(0)
    if best_eligible is not None:
        return best_eligible
    if best_ineligible is not None:
        return best_ineligible
    return _evaluate_assignment(
        {role: None for role in role_names}, entities_by_id, template, positives, negatives, allow_pragmatic_leaps
    )


def match_graph(
    graph: NarrativeGraph,
    templates: Optional[List[TemplateDefinition]] = None,
    allow_pragmatic_leaps: bool = True,
) -> Tuple[Optional[TemplateCandidate], List[TemplateCandidate], Optional[str]]:
    """Match a verified NarrativeGraph against all templates.

    Returns (winner, runner_ups, overall_skip_reason).
    """
    library = templates if templates is not None else load_templates()
    priority_by_id = {t.template_id: t.priority for t in library}
    req_count_by_id = {t.template_id: len(t.required_edges) for t in library}

    evaluated = [match_template(graph, template, allow_pragmatic_leaps=allow_pragmatic_leaps) for template in library]
    eligible = [c for c in evaluated if c.eligible]
    eligible.sort(key=lambda c: _rank_key(c, priority_by_id[c.template_id]), reverse=True)

    # Identify up to 1 top near-miss (>= 50% required edges matched or blocked by contradiction).
    ineligible = [c for c in evaluated if not c.eligible]
    qualifying_near_misses = [
        c for c in ineligible
        if c.contradictions or (req_count_by_id[c.template_id] > 0 and len(c.matched_required) >= req_count_by_id[c.template_id] / 2)
    ]
    qualifying_near_misses.sort(key=lambda c: _near_miss_key(c, priority_by_id[c.template_id]), reverse=True)
    top_near_miss = qualifying_near_misses[:1]

    if eligible:
        winner = eligible[0]
        runner_ups = eligible[1:] + top_near_miss
        return winner, runner_ups, None

    runner_ups = top_near_miss
    if not graph.edges:
        skip_reason = "Skipped: no grounded narrative relations extracted from this article."
    elif top_near_miss:
        nm = top_near_miss[0]
        skip_reason = f"Skipped: closest template ({nm.template_name}) — {nm.diagnostic_reason}"
    else:
        skip_reason = "Skipped: extracted narrative graph did not satisfy any template's required structure."
    return None, runner_ups, skip_reason


def run_article_pipeline(
    article: NormalizedArticle,
    config: Optional[AppConfig] = None,
    ontology: Optional[OntologySchema] = None,
    templates: Optional[List[TemplateDefinition]] = None,
    transport=None,
    render_output_dir: Optional[Path] = None,
) -> ArticlePipelineResult:
    """Execute Stage 1 (extraction) -> Stage 2 (matching) -> optional Stage 3 (PNG render)."""
    from .ontology_extractor import extract_narrative_graph
    from .renderer import captions_for, render

    cfg = config or AppConfig()
    ont = ontology or load_ontology()
    library = templates if templates is not None else load_templates(ont)
    started = perf_counter()

    try:
        graph = extract_narrative_graph(article, config=cfg, ontology=ont, transport=transport)
    except Exception as exc:
        elapsed = round((perf_counter() - started) * 1000, 2)
        return ArticlePipelineResult(
            article=article,
            status="extraction_error",
            error_message=str(exc),
            overall_skip_reason=f"Extraction error: {exc}",
            latency_ms=elapsed,
        )

    winner, runner_ups, skip_reason = match_graph(
        graph, templates=library, allow_pragmatic_leaps=cfg.allow_pragmatic_leaps
    )
    rendered_path: Optional[str] = None
    if winner is not None and render_output_dir is not None:
        template = next(t for t in library if t.template_id == winner.template_id)
        png_bytes = render(template, captions_for(winner, template))
        render_output_dir.mkdir(parents=True, exist_ok=True)
        out_file = render_output_dir / f"{article.article_id}_{template.template_id}.png"
        out_file.write_bytes(png_bytes)
        rendered_path = str(out_file)

    elapsed = round((perf_counter() - started) * 1000, 2)
    return ArticlePipelineResult(
        article=article,
        status="matched" if winner is not None else "skipped",
        graph=graph,
        winner=winner,
        runner_ups=runner_ups,
        overall_skip_reason=skip_reason,
        rendered_png_path=rendered_path,
        latency_ms=elapsed,
    )
