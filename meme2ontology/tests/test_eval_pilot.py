"""Frozen 20-case pilot benchmark verification across domains and negative controls."""
import json
import pytest
from src.models import ROOT, validate_evidence
from src.inference import expand_entailments, normalize_event
from src.graph_matcher import rank, templates
from src.ontology_extractor import extract_rules

PILOT = json.loads((ROOT / 'data/eval_pilot.json').read_text())
LIBRARY = templates()


def test_pilot_dataset_has_expected_coverage():
    cases = PILOT['cases']
    assert 16 <= len(cases) <= 25
    counts = {}
    for case in cases:
        key = case['expected_template'] or 'none'
        counts[key] = counts.get(key, 0) + 1
    assert counts['distracted_boyfriend'] >= 4
    assert counts['surprised_pikachu'] >= 4
    assert counts['this_is_fine'] >= 4
    assert counts['none'] >= 4


@pytest.mark.parametrize('case', PILOT['cases'], ids=lambda case: case['id'])
def test_eval_pilot_case(case):
    text = case['text']
    event = validate_evidence(extract_rules(text), text)
    _, selected = rank(event, LIBRARY)
    actual_id = selected['template_id'] if selected else None
    assert actual_id == case['expected_template'], event.model_dump_json(indent=2)
    if case.get('require_inferred_neglect'):
        assert not any(r.relation == 'neglects' for r in event.relations)
        expanded = expand_entailments(normalize_event(event))
        assert any(r.relation == 'neglects' and r.status == 'inferred' for r in expanded.relations)
    if case.get('expected_roles'):
        labels = {e.id: e.label for e in event.entities}
        for role, expected_label in case['expected_roles'].items():
            assert labels[selected['mapping'][role]].casefold() == expected_label.casefold()
    if case.get('must_block_entailed_neglect'):
        expanded = expand_entailments(normalize_event(event))
        assert any(r.relation == 'neglects' and r.negated for r in expanded.relations)
        assert not any(r.relation == 'neglects' and not r.negated for r in expanded.relations)
