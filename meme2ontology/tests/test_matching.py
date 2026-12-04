"""Hand-built graphs validate structure independently of extraction or an LLM."""
from copy import deepcopy
import json
import pytest
from src.models import Event, ROOT, validate_evidence
from src.graph_matcher import match, rank, templates
from src.ontology_extractor import extract_rules, extraction_prompt


LIBRARY = templates()
BY_ID = {t['id']:t for t in LIBRARY}


def make_graph(kind, names=('Alex', 'Obligation', 'Temptation')):
    if kind == 'distracted_boyfriend':
        types = ['Agent','Commitment','Alternative']
        relations = [('a','committed_to','b'),('a','neglects','b'),('a','prefers','c')]
    elif kind == 'this_is_fine':
        types = ['Agent','NegativeSituation','Proposition']
        relations = [('a','experiences','b'),('a','claims','c'),('c','contradicts','b')]
    else:
        types = ['Agent','Action','NegativeOutcome']
        relations = [('a','performs','b'),('b','causes','c'),('a','surprised_by','c'),('b','predictably_causes','c')]
    nodes = [dict(id=k,label=n,type=t) for k,n,t in zip('abc',names,types)]
    edges = [dict(source=a,relation=r,target=b,evidence='test evidence', **({'comparison':'b'} if r=='prefers' else {})) for a,r,b in relations]
    return Event(summary='Hand-authored synthetic graph',entities=nodes,relations=edges)


@pytest.mark.parametrize('template', list(BY_ID))
@pytest.mark.parametrize('names', [('Alex','Obligation','Temptation'),('Organization Z','Event 18','Another object')])
def test_clear_positives(template,names):
    event = make_graph(template,names)
    result,selected = rank(event,LIBRARY)
    assert selected['template_id'] == template
    assert selected['score'] == 1.0


@pytest.mark.parametrize('template', list(BY_ID))
def test_incomplete_graph_abstains(template):
    event = make_graph(template)
    event.relations.pop()
    result, selected = rank(event,LIBRARY,threshold=0)
    assert selected is None
    assert 0 < next(r['score'] for r in result if r['template_id']==template) < 1


@pytest.mark.parametrize('template', list(BY_ID))
def test_same_words_different_structure(template):
    event = make_graph(template)
    # A second actor, rather than the first actor, is responsible for one edge.
    data=event.model_dump()
    data['entities'].append(dict(id='other',label='Different actor',type='Agent'))
    data['relations'][0]['source']='other'
    event=Event.model_validate(data)
    # Directed matching cannot independently combine the actors. The new claim
    # entailment can separately justify experiences for its public speaker.
    assert rank(event,LIBRARY,threshold=0,allow_inferred=False)[1] is None


@pytest.mark.parametrize('template', list(BY_ID))
def test_renaming_ids_and_labels_preserves_score(template):
    original=make_graph(template)
    data=original.model_dump()
    for entity in data['entities']:
        entity['id']='renamed_'+entity['id'];entity['label']='Entirely unrelated '+entity['label']
    for r in data['relations']:
        r['source']='renamed_'+r['source'];r['target']='renamed_'+r['target']
        if r['comparison']:r['comparison']='renamed_'+r['comparison']
    assert match(original,BY_ID[template])['score']==match(Event.model_validate(data),BY_ID[template])['score']


def test_reversed_cause_lowers_score():
    event=make_graph('surprised_pikachu')
    # Isolate direction matching: enabling entailments intentionally restores
    # causes from the still-supported predictably_causes assertion.
    original=match(event,BY_ID['surprised_pikachu'],allow_inferred=False)['score']
    event.relations[1].source,event.relations[1].target='c','b'
    assert match(event,BY_ID['surprised_pikachu'],allow_inferred=False)['score'] < original
    assert rank(event,LIBRARY,allow_inferred=False)[1] is None


def test_preference_comparison_is_essential():
    event=make_graph('distracted_boyfriend')
    data=event.model_dump()
    data['entities'].append(dict(id='d',label='Another commitment',type='Commitment'))
    data['relations'][2]['comparison']='d'
    assert rank(Event.model_validate(data),LIBRARY)[1] is None


def test_missing_and_contradictory_are_distinct():
    event=make_graph('this_is_fine')
    event.relations.pop()
    missing=match(event,BY_ID['this_is_fine'])
    event.relations.append(make_graph('this_is_fine').relations[-1].model_copy(update={'negated':True}))
    contradictory=match(event,BY_ID['this_is_fine'])
    assert contradictory['score'] < missing['score']
    assert any(d['state']=='contradictory' for d in contradictory['details'])


def test_inference_toggle_and_confidence():
    event=make_graph('distracted_boyfriend')
    event.relations[-1].status='inferred';event.relations[-1].confidence=.5
    assert match(event,BY_ID['distracted_boyfriend'])['score']==.8
    assert rank(event,LIBRARY,allow_inferred=False)[1] is None


def test_duplicates_do_not_inflate_scores():
    event=make_graph('this_is_fine')
    event.relations *= 4
    assert match(event,BY_ID['this_is_fine'])['score']==1


def test_conflicting_assertions_show_negative_evidence_and_block_selection():
    event=make_graph('this_is_fine')
    event.relations.append(event.relations[-1].model_copy(update={'negated':True,'confidence':.5}))
    result=match(event,BY_ID['this_is_fine'])
    assert result['score']==.8
    conflict=next(d for d in result['details'] if d['state']=='contradictory')
    assert conflict['evidence']['negated']
    assert conflict['positive_evidence'] and conflict['negative_evidence']
    assert rank(event,LIBRARY)[1] is None


@pytest.mark.parametrize('text', ['The museum opened a gallery.', 'Alex read the news.', 'A puppy played in the garden.'])
def test_unrelated_prose_abstains(text):
    assert rank(extract_rules(text),LIBRARY,threshold=0)[1] is None


def test_positive_outcome_is_not_pikachu():
    event=make_graph('surprised_pikachu')
    data=event.model_dump();data['entities'][2]['type']='Outcome'
    assert rank(Event.model_validate(data),LIBRARY)[1] is None


def test_unknown_relation_rejected():
    data=make_graph('this_is_fine').model_dump();data['relations'][0]['relation']='secretly_hates'
    with pytest.raises(ValueError): Event.model_validate(data)


def test_unsupported_evidence_rejected():
    with pytest.raises(ValueError):validate_evidence(make_graph('this_is_fine'),'Different source')


def test_duplicate_ids_rejected():
    data=make_graph('this_is_fine').model_dump();data['entities'][1]['id']='a'
    with pytest.raises(ValueError):Event.model_validate(data)


def test_extractor_never_sees_templates():
    prompt=extraction_prompt('an article')
    for name in ['Distracted Boyfriend','This Is Fine','Surprised Pikachu','caption_boxes','"relationships":']:
        assert name not in prompt


def test_saved_news_has_validated_evidence_and_expected_outcomes():
    articles=json.loads((ROOT/'data/news_examples.json').read_text())
    for article,expected in zip(articles,['distracted_boyfriend','this_is_fine',None]):
        event=validate_evidence(Event.model_validate(article['event']),article['text'])
        _, selected=rank(event,LIBRARY)
        assert (selected['template_id'] if selected else None)==expected


def test_manual_examples_end_to_end():
    for article,expected in zip(json.loads((ROOT/'data/manual_examples.json').read_text()),['distracted_boyfriend','this_is_fine','surprised_pikachu',None]):
        event=extract_rules(article['text']);_,selected=rank(event,LIBRARY)
        assert (selected['template_id'] if selected else None)==expected
