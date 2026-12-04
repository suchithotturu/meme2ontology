"""Everyday language regressions, including nearby cases that must not match."""
import pytest
from src.ontology_extractor import extract_rules
from src.models import validate_evidence
from src.inference import expand_entailments
from src.graph_matcher import rank,templates

LIBRARY = templates()
USER_TEXT = 'my friend has a girlfriend but has been hanging out with his other friend too much'


def selection(text, inferred=True):
    event = validate_evidence(extract_rules(text),text)
    return event, rank(event,LIBRARY,allow_inferred=inferred)[1]


def test_reported_sentence_and_interpretation_toggle():
    event, selected = selection(USER_TEXT)
    assert selected['template_id']=='distracted_boyfriend'
    # Relative neglect now comes from the ontology's 0.85 confidence rule.
    assert selected['score']==.7913
    assert selection(USER_TEXT,inferred=False)[1] is None
    assert {r.relation for r in expand_entailments(event).relations if r.status=='inferred'}=={'neglects','prefers'}
    labels = {e.id:e.label for e in event.entities}
    assert labels[selected['mapping']['A']]=='my friend'
    assert 'girlfriend' in labels[selected['mapping']['B']]
    assert 'other friend' in labels[selected['mapping']['C']]


@pytest.mark.parametrize('text',[
    'My sister has a boyfriend but she is spending too much time with her coworkers.',
    'Alex is dating Jamie. He has been hanging out with his gaming friends too much.',
    'Nina has a partner but is spending too much time on video games.',
    'The team promised to maintain the app but is spending too much time on demos.',
    'Meta shifts investment from virtual worlds to AI.',
    'The studio is redirecting resources from bug fixes to a new game.',
    'The company says everything is fine while its offices are on fire.',
    'The company ignored warnings and disabled backups, causing data loss. It was surprised by data loss.',
])
def test_related_everyday_forms_produce_complete_supported_match(text):
    event, selected = selection(text)
    assert selected is not None, event.model_dump_json(indent=2)


@pytest.mark.parametrize('text',[
    'My friend has a girlfriend but he is hanging out with another friend.',
    'My friend has a girlfriend but his brother is hanging out with friends too much.',
    'My friend has a girlfriend but has not been hanging out with his other friend too much.',
    'My friend has a girlfriend but he is spending time with his girlfriend.',
    'My friend does not have a girlfriend but has been hanging out with his other friend too much.',
    'If my friend has a girlfriend but has been hanging out with his other friend too much.',
    'Alex has a partner. Bob arrived. He is hanging out with friends too much.',
    'The company deleted backups, causing data loss. It was surprised by data loss.',
    'The company ignored warnings and disabled backups, causing data loss. It was not surprised by data loss.',
])
def test_nearby_nonmatches_do_not_invent_missing_edges(text):
    event, selected = selection(text)
    assert selected is None, event.model_dump_json(indent=2)


def test_long_input_stays_bounded_instead_of_crashing():
    # Entity cap was lifted from 18 to MAX_ENTITIES (60) for multi-paragraph news articles;
    # disable distillation here to exercise the hard graph-size ceiling directly.
    from src.models import MAX_ENTITIES
    text = '\n'.join('Person '+str(i)+' is committed to goal '+str(i)+'.' for i in range(45))
    event = extract_rules(text, distill=False)
    assert len(event.entities)<=MAX_ENTITIES
    assert any('limit' in item for item in event.unknowns)


def test_minimizing_claim_is_an_auditable_interpretation():
    # Refactor explicitly permits pragmatic normalcy claims such as under control.
    # It remains an interpretation, and is excluded in stated-only matching.
    text='The company says the fire is under control while its office is on fire.'
    assert selection(text)[1]['template_id']=='this_is_fine'
    assert selection(text,inferred=False)[1] is None
