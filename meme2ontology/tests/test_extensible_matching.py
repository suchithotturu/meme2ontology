from time import perf_counter
import pytest
from src.models import Event,MemeTemplate
from src.graph_matcher import templates,rank,match
from src.ontology_extractor import extract_rules


def test_exact_requested_rule_extraction_and_role_mapping():
    text='DMK voting with BJP instead of Congress for delimitation'
    event=extract_rules(text)
    assert not any(r.relation=='neglects' for r in event.relations)
    _,selected=rank(event,templates())
    assert selected['template_id']=='distracted_boyfriend'
    names={e.id:e.label for e in event.entities}
    assert {role:names[node] for role,node in selected['mapping'].items()}=={'A':'DMK','B':'Congress','C':'BJP'}
    neglect=next(d for d in selected['details'] if d['relation']=='neglects')
    assert neglect['evidence']['status']=='inferred' and 'preference_deprioritizes_commitment' in neglect['evidence']['rationale']


def test_fourth_template_uses_existing_predicates_without_extractor_changes(tmp_path):
    data={'id':'filtering_choices','name':'Filtering choices','roles':{'A':{'type':'Agent'},'B':{'type':'Entity'},'C':{'type':'Entity'}},
          'relationships':[{'source':'A','relation':'rejects','target':'B'},
                           {'source':'A','relation':'prefers','target':'C','comparison':'B'}]}
    model=MemeTemplate.model_validate(data)
    event=extract_rules('Alex rejects spam. Alex prefers email over spam.')
    _,selected=rank(event,templates()+[model])
    assert selected['template_id']=='filtering_choices' and selected['score']==1
    (tmp_path/'fourth.json').write_text(model.model_dump_json())
    assert templates(tmp_path)[0]['id']=='filtering_choices'


def test_partial_evidence_beats_zero_score_completion():
    event=Event(summary='partial versus negative',entities=[{'id':i,'label':i,'type':kind} for i,kind in [('a','Agent'),('bad','Agent'),('b','Entity'),('c','Entity')]],relations=[
        {'source':'a','relation':'committed_to','target':'b','evidence':'source'},
        {'source':'a','relation':'neglects','target':'b','evidence':'source'},
        {'source':'bad','relation':'committed_to','target':'b','negated':True,'evidence':'source'},
        {'source':'bad','relation':'prefers','target':'c','comparison':'b','negated':True,'evidence':'source'}])
    result=match(event,next(t for t in templates() if t['id']=='distracted_boyfriend'))
    assert result['score']==.6 and result['mapping']['A']=='a'


def test_dropping_a_role_cannot_hide_anchored_contradiction():
    event=extract_rules('Alex is committed to studying. Alex prefers gaming over studying. Alex does not neglect studying.')
    result=match(event,next(t for t in templates() if t['id']=='distracted_boyfriend'))
    assert any(d['state']=='contradictory' and d['relation']=='neglects' for d in result['details'])
    assert rank(event,templates())[1] is None


def dense_event():
    entities=[{'id':str(i),'label':'Node '+str(i),'type':'Agent' if i<6 else 'Object'} for i in range(18)]
    relations=[]
    for i in range(6):
        for p,target,comparison in [('committed_to',str(6+i),None),('neglects',str(6+i),None),('prefers',str(12+i),str(6+i))]:
            relations.append(dict(source=str(i),relation=p,target=target,comparison=comparison,evidence='source'))
    for i in range(42):relations.append(dict(source=str(i%6),relation='rejects',target=str((i*7+3)%18),evidence='source',confidence=.7))
    return Event(summary='Dense 18-entity event',entities=entities,relations=relations)


def test_dense_eighteen_entity_graph_under_fifty_ms():
    event=dense_event();library=templates()
    started=perf_counter();_,selected=rank(event,library);elapsed=perf_counter()-started
    assert selected['template_id']=='distracted_boyfriend'
    assert elapsed<.05,f'{elapsed*1000:.2f} ms'


def test_six_role_template_with_dense_graph():
    template=MemeTemplate.model_validate({'id':'six','name':'Six roles','roles':{key:{'type':'Agent'} for key in 'ABCDEF'},
        'relationships':[{'source':a,'relation':'supports','target':b} for a,b in zip('ABCDE','BCDEF')]})
    event=Event(summary='dense chain',entities=[{'id':str(i),'label':str(i),'type':'Agent'} for i in range(18)],relations=[
        dict(source=str(i),relation='supports',target=str((i+j)%18),confidence=.9,evidence='source') for i in range(18) for j in [1,2,3]][:60])
    started=perf_counter();result=match(event,template)
    assert result['required_found']==5 and result['score']==.9
    assert perf_counter()-started<.05


def test_omitting_the_only_rejected_alternative_cannot_erase_negation():
    event=extract_rules('Alex is committed to studying. Alex neglects studying. Alex does not prefer games over studying.')
    result=match(event,next(t for t in templates() if t['id']=='distracted_boyfriend'))
    assert any(d['relation']=='prefers' and d['state']=='contradictory' for d in result['details'])
    assert rank(event,templates())[1] is None


def test_dense_sixty_entity_graph_under_fifty_ms():
    entities=[{'id':str(i),'label':'Node '+str(i),'type':'Agent' if i<20 else 'Object'} for i in range(60)]
    relations=[
        dict(source='0',relation='committed_to',target='20',evidence='source'),
        dict(source='0',relation='neglects',target='20',evidence='source'),
        dict(source='0',relation='prefers',target='40',comparison='20',evidence='source'),
    ]
    for i in range(117):
        relations.append(dict(source=str(i%20),relation='supports',target=str(20+(i%40)),confidence=.7,evidence='source'))
    event=Event(summary='Dense 60-entity news graph',entities=entities,relations=relations)
    library=templates()
    started=perf_counter();_,selected=rank(event,library);elapsed=perf_counter()-started
    assert selected and selected['template_id']=='distracted_boyfriend'
    assert elapsed<.05,f'{elapsed*1000:.2f} ms'


def test_fourth_template_performs_and_negatively_affects():
    data={
        'id':'self_sabotage',
        'name':'Self Sabotage',
        'roles':{'A':{'type':'Agent'},'B':{'type':'Action'},'C':{'type':'Goal'}},
        'relationships':[
            {'source':'A','relation':'performs','target':'B','weight':2,'required':True},
            {'source':'B','relation':'negatively_affects','target':'C','weight':3,'required':True},
        ],
    }
    model=MemeTemplate.model_validate(data)
    event=Event(
        summary='Self sabotage',
        entities=[{'id':'a','label':'The board','type':'Group'},{'id':'b','label':'cutting R&D','type':'Action'},{'id':'c','label':'long-term growth','type':'Goal'}],
        relations=[
            {'source':'a','relation':'performs','target':'b','evidence':'source'},
            {'source':'b','relation':'negatively_affects','target':'c','evidence':'source'},
        ],
    )
    _,selected=rank(event,templates()+[model])
    assert selected and selected['template_id']=='self_sabotage' and selected['score']==1.0
