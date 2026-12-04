import json
from copy import deepcopy
import pytest
from src.models import ROOT,Event,MemeTemplate,validate_evidence,sanitize_event
from src.graph_matcher import templates
from src.text_utils import split_sentences


def graph():
    return {'summary':'A source','entities':[{'id':'a','label':'The team','type':'Agent'},{'id':'b','label':'maintenance','type':'Object'}],
            'relations':[{'source':'a','relation':'neglects','target':'b','negated':True,'evidence':'The team did not neglect maintenance.','evidence_sentences':[1]}]}


def test_all_checked_in_templates_validate():
    assert len(templates())==3
    for value in templates():assert MemeTemplate.model_validate(value)


@pytest.mark.parametrize('mutation',[
    lambda t:t['roles']['A'].update(type='Agennt'),
    lambda t:t['relationships'][0].update(relation='committted_to'),
    lambda t:t['relationships'][0].update(target='unknown'),
    lambda t:t['roles']['A'].update(type='Outcome'),
    lambda t:t['relationships'][2].update(comparison=None),
    lambda t:t['relationships'][2].update(comparison='C'),
    lambda t:t['relationships'][0].update(comparison='C'),
    lambda t:t['relationships'][0].update(weight=0),
])
def test_template_typos_fail_fast(mutation):
    value=templates()[0];mutation(value)
    with pytest.raises(ValueError):MemeTemplate.model_validate(value)


def test_template_file_name_in_validation_error(tmp_path):
    (tmp_path/'broken.json').write_text('{"id":"bad"}')
    with pytest.raises(ValueError,match='broken.json'):templates(tmp_path)


def test_evidence_segments_and_smart_quotes():
    raw=graph();raw['relations'][0]['evidence']='The team said “no”. ... Maintenance was done.'
    raw['relations'][0]['evidence_sentences']=[1,2]
    source='The team said "no".\n Maintenance   was done.'
    assert validate_evidence(Event.model_validate(raw),source,split_sentences(source))


@pytest.mark.parametrize('indices',[[0],[-1],[2]])
def test_out_of_range_evidence_indices(indices):
    raw=graph();raw['relations'][0]['evidence_sentences']=indices
    with pytest.raises(ValueError,match='sentence range'):
        validate_evidence(Event.model_validate(raw),'The team did not neglect maintenance.')


def test_sanitize_retains_valid_negation_and_does_not_mutate_input():
    raw=graph()
    raw['entities'].append({'id':'bad','label':'','type':'Typo'})
    raw['relations'] += [dict(raw['relations'][0],relation='unknown'),dict(raw['relations'][0],source='absent'),dict(raw['relations'][0],evidence='invented quote')]
    before=deepcopy(raw)
    result=sanitize_event(raw,'The team did not neglect maintenance.')
    assert raw==before
    assert len(result.relations)==1 and result.relations[0].negated
    assert len(result.unknowns)==4
    assert validate_evidence(result,'The team did not neglect maintenance.')


def test_sanitize_bad_root_is_recoverable():
    result=sanitize_event([], 'Source text')
    assert not result.relations and result.unknowns


def test_sanitize_bad_containers_reports_each_issue():
    result=sanitize_event({'entities':{},'relations':'invalid'},'Source text')
    assert not result.entities and not result.relations
    assert len(result.unknowns)==2
