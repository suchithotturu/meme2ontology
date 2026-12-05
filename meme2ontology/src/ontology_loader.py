"""Dynamic ontology and template loader backed solely by ontology/schema.json."""
import json
from pathlib import Path
from typing import Dict, List, Optional
from .models import (
    ROOT, NarrativeEdge, NarrativeEntity, NarrativeGraphExtractionPayload,
    OntologySchema, TemplateDefinition,
)


def load_ontology(path: Optional[Path] = None) -> OntologySchema:
    return OntologySchema.model_validate_json((path or ROOT / "ontology/schema.json").read_text())


def _validate_template(template: TemplateDefinition, ontology: OntologySchema) -> None:
    for role, spec in template.roles.items():
        bad = [t for t in spec.allowed_types if t not in ontology.entity_types]
        if bad:
            raise ValueError(f"Template {template.template_id} role {role} has unknown types: {bad}")
    for edge in template.required_edges + template.optional_boost_edges:
        pred = ontology.predicates.get(edge.relation)
        if not pred:
            raise ValueError(f"Template {template.template_id} uses unknown predicate: {edge.relation}")
        for endpoint, allowed in ((edge.source, pred.source_types), (edge.target, pred.target_types)):
            if endpoint not in template.roles or not set(template.roles[endpoint].allowed_types) <= set(allowed):
                raise ValueError(f"Template {template.template_id} edge {edge.relation} has incompatible role {endpoint}")
        if pred.requires_comparison and (not edge.comparison or edge.comparison not in template.roles or not set(template.roles[edge.comparison].allowed_types) <= set(pred.comparison_types)):
            raise ValueError(f"Template {template.template_id} edge {edge.relation} has invalid comparison {edge.comparison}")
        if not pred.requires_comparison and edge.comparison is not None:
            raise ValueError(f"Template {template.template_id} edge {edge.relation} forbids comparison")
    for slot, role in template.slot_mapping.items():
        if role not in template.roles:
            raise ValueError(f"Template {template.template_id} slot {slot} maps to unknown role {role}")


def load_templates(ontology: Optional[OntologySchema] = None, path: Optional[Path] = None) -> List[TemplateDefinition]:
    ontology = ontology or load_ontology()
    raw = json.loads((path or ROOT / "ontology/templates.json").read_text())
    items = raw["templates"] if isinstance(raw, dict) else raw
    templates = [TemplateDefinition.model_validate(item) for item in items]
    for template in templates:
        _validate_template(template, ontology)
    return templates


def build_extraction_json_schema(ontology: OntologySchema) -> dict:
    schema = NarrativeGraphExtractionPayload.model_json_schema()
    schema["$defs"]["NarrativeEntity"]["properties"]["type"]["enum"] = list(ontology.entity_types.keys())
    schema["$defs"]["NarrativeEdge"]["properties"]["relation"]["enum"] = list(ontology.predicates.keys())
    return schema


def render_ontology_glossary(ontology: OntologySchema) -> str:
    types = "\n".join(f"- {name}: {desc}" for name, desc in ontology.entity_types.items())
    preds = "\n".join(
        f"- {name}: source_id ({', '.join(p.source_types)}) -> target_id ({', '.join(p.target_types)}) "
        + (f"[comparison_id: REQUIRED ({', '.join(p.comparison_types)})]" if p.requires_comparison else "[comparison_id: must be null]")
        + f" — {p.description}"
        for name, p in ontology.predicates.items()
    )
    return f"ENTITY TYPES:\n{types}\n\nPREDICATES (strictly follow source_id -> target_id direction and types):\n{preds}"


def validate_edge_against_ontology(edge: NarrativeEdge, entities_by_id: Dict[str, NarrativeEntity], ontology: OntologySchema) -> List[str]:
    errors: List[str] = []
    pred = ontology.predicates.get(edge.relation)
    if not pred:
        return [f"Unknown predicate '{edge.relation}'"]
    src, tgt = entities_by_id.get(edge.source_id), entities_by_id.get(edge.target_id)
    if src is None:
        errors.append(f"Unknown source_id '{edge.source_id}'")
    elif src.type not in pred.source_types:
        errors.append(f"Invalid source type '{src.type}' for '{edge.relation}' (allowed: {pred.source_types})")
    if tgt is None:
        errors.append(f"Unknown target_id '{edge.target_id}'")
    elif tgt.type not in pred.target_types:
        errors.append(f"Invalid target type '{tgt.type}' for '{edge.relation}' (allowed: {pred.target_types})")
    if edge.source_id == edge.target_id:
        errors.append(f"Self-loop not allowed on '{edge.relation}' ({edge.source_id})")
    if pred.requires_comparison:
        cmp_ent = entities_by_id.get(edge.comparison_id or "")
        if not edge.comparison_id or cmp_ent is None:
            errors.append(f"Predicate '{edge.relation}' requires a valid comparison_id")
        elif cmp_ent.type not in pred.comparison_types:
            errors.append(f"Invalid comparison type '{cmp_ent.type}' for '{edge.relation}'")
        if edge.comparison_id == edge.target_id:
            errors.append(f"comparison_id must differ from target_id on '{edge.relation}'")
    elif edge.comparison_id is not None:
        errors.append(f"Predicate '{edge.relation}' does not allow comparison_id")
    return errors
