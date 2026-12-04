import json
import pytest
from src.models import ROOT,validate_evidence
from src.semantic_parser import extract_trained,parse_details,analyze
from src.ontology_extractor import extract_event,TRAINED_BACKEND
from src.graph_matcher import rank,templates

FIXTURE=json.loads((ROOT/'data/parser_benchmark.json').read_text())
LIBRARY=templates()


@pytest.mark.parametrize('case',FIXTURE['cases'],ids=lambda case:case['id'])
def test_trained_parser_benchmark_without_legacy_adapter(case):
    event=validate_evidence(extract_trained(case['text'],False),case['text'])
    _,selected=rank(event,LIBRARY)
    assert (selected['template_id'] if selected else None)==case['expected_template']
    if selected:
        labels={e.id:e.label for e in event.entities}
        for field,role in [('actor','A'),('existing','B'),('alternative','C')]:
            assert case[field].casefold() in labels[selected['mapping'][role]].casefold()


def test_literal_parties_are_distinct_from_their_abstract_roles():
    case=next(case for case in FIXTURE['cases'] if case['id']=='full_sentence')
    event=extract_trained(case['text'],False)
    nodes={(e.label,e.type) for e in event.entities}
    assert ('Congress','Agent') in nodes
    assert ('BJP','Agent') in nodes
    # Roles no longer manufacture Commitment/Alternative entity instances.
    assert not any(kind in {'Commitment','Alternative'} for _,kind in nodes)
    preference=next(r for r in event.relations if r.relation=='prefers')
    labels={e.id:e.label for e in event.entities}
    assert labels[preference.target]=='BJP' and labels[preference.comparison]=='Congress'
    assert {r.relation for r in event.relations if r.status=='stated'} >= {'allied_with','votes_with','chooses_over'}
    assert all(r.status=='inferred' for r in event.relations if r.relation in {'prefers','neglects'})


def test_facts_only_do_not_silently_include_interpretations():
    event=extract_trained(FIXTURE['cases'][0]['text'],False)
    assert rank(event,LIBRARY,allow_inferred=False)[1] is None


def test_benchmark_does_not_use_legacy_phrase_rules(monkeypatch):
    from src import language_rules
    def forbidden(*args,**kwargs):raise AssertionError('Legacy extractor was called')
    monkeypatch.setattr(language_rules,'extract_language',forbidden)
    analyze.cache_clear()
    event=extract_event(FIXTURE['cases'][0]['text'],TRAINED_BACKEND)
    assert rank(event,LIBRARY)[1]['template_id']=='distracted_boyfriend'
    debug=parse_details(FIXTURE['cases'][0]['text'])
    assert debug['legacy_adapter_used'] is False
    assert debug['model']=='en_core_web_sm'
    assert any(token['lemma']=='vote' and token['dependency'] in {'acl','ROOT'} for token in debug['tokens'])


def test_cached_graphs_are_not_shared_mutable_objects():
    text=FIXTURE['cases'][0]['text']
    first=extract_trained(text,False)
    first.relations.clear()
    assert extract_trained(text,False).relations


def test_no_template_names_or_specific_parties_in_semantic_mapping_source():
    source=(ROOT/'src/semantic_parser.py').read_text()
    for name in ['Distracted Boyfriend','Surprised Pikachu','This Is Fine','DMK','BJP','Congress']:
        assert name not in source


def test_modal_claims_cannot_reenter_through_legacy_adapter():
    for text in ['Meta might shift investment from virtual worlds to AI.','Did Alex prefer gaming over studying?']:
        assert rank(extract_trained(text),LIBRARY)[1] is None


@pytest.mark.parametrize('index,expected',[(0,'distracted_boyfriend'),(1,'this_is_fine'),(2,'surprised_pikachu')])
def test_original_explicit_examples_remain_supported(index,expected):
    text=json.loads((ROOT/'data/manual_examples.json').read_text())[index]['text']
    _,selected=rank(extract_event(text),LIBRARY)
    assert selected['template_id']==expected
    assert parse_details(text)['legacy_adapter_used'] is True
