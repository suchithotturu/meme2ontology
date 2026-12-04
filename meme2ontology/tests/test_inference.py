from copy import deepcopy
import pytest
from src.models import Event,ONTOLOGY,validate_evidence
from src.inference import normalize_event,expand_entailments


def event(nodes,edges):
    return Event(summary='Source',entities=[{'id':i,'label':label,'type':kind} for i,label,kind in nodes],
        relations=[dict(source=a,relation=p,target=b,evidence='A prefers C. A is committed to B.',**extra) for a,p,b,extra in edges])


def preference_graph():
    return event([('a','A','Agent'),('b','B','Object'),('c','C','Agent')],[
        ('a','prefers','c',{'comparison':'b','confidence':.9,'evidence_sentences':[1]}),
        ('a','committed_to','b',{'confidence':.75,'evidence_sentences':[2]})])


def test_normalization_merges_compatible_types_and_rewrites_comparison():
    e=event([('a','A','Agent'),('b','The Council.','Entity'),('c','council','Group'),('d','a council!','Institution')],[
        ('a','prefers','a',{'comparison':'d'}),('a','committed_to','c',{})])
    before=e.model_dump();result=normalize_event(e)
    assert e.model_dump()==before
    assert len(result.entities)==2
    assert result.entities[1].id=='b' and result.entities[1].type=='Institution'
    assert result.relations[0].comparison=='b'
    assert result.relations[1].target=='b'


def test_incompatible_same_labels_are_not_conflated():
    e=event([('a','same','Agent'),('b','same','Action')],[])
    assert len(normalize_event(e).entities)==2


def test_invalid_choice_or_causal_loop_after_merge_is_dropped_with_reason():
    e=event([('a','A','Agent'),('b','same','Entity'),('c','the same.','Object')],[('a','prefers','b',{'comparison':'c'})])
    result=normalize_event(e)
    assert not result.relations and 'normalization' in result.unknowns[0]
    e=event([('x','outage','Event'),('y','the outage','Event')],[('x','causes','y',{})])
    assert not normalize_event(e).relations


def test_preference_entailment_confidence_and_provenance():
    e=preference_graph();before=e.model_dump()
    e.relations[0].evidence='A prefers C.';e.relations[1].evidence='A is committed to B.'
    result=expand_entailments(e)
    inferred=next(r for r in result.relations if r.relation=='neglects')
    assert inferred.confidence==.6375 and inferred.status=='inferred'
    assert inferred.evidence_sentences==[1,2]
    assert inferred.evidence=='A prefers C. ... A is committed to B.'
    assert validate_evidence(result,'A prefers C. A is committed to B.')
    assert len(e.relations)==2


def test_explicit_negative_prevents_inferred_positive():
    e=preference_graph()
    e.relations.append(e.relations[1].model_copy(update={'relation':'neglects','negated':True,'confidence':.2}))
    result=expand_entailments(e)
    assert not any(r.relation=='neglects' and not r.negated for r in result.relations)
    assert any(r.negated for r in result.relations)


def test_no_weaker_duplicate_or_double_expansion():
    e=preference_graph()
    e.relations.append(e.relations[1].model_copy(update={'relation':'neglects','confidence':.9}))
    assert len(expand_entailments(e).relations)==3
    assert expand_entailments(expand_entailments(e)).model_dump()==expand_entailments(e).model_dump()


@pytest.mark.parametrize('kind,expected',[('NegativeSituation',True),('Event',False)])
def test_claim_entailment_respects_type_constraint(kind,expected):
    e=event([('a','A','Agent'),('p','normal','Proposition'),('s','circumstances',kind)],[('a','claims','p',{}),('p','contradicts','s',{'confidence':.8})])
    result=expand_entailments(e)
    matches=[r for r in result.relations if r.relation=='experiences']
    assert bool(matches)==expected
    if matches:assert matches[0].confidence==.6


def test_fixed_point_uses_custom_rules_with_four_round_bound():
    schema=deepcopy(ONTOLOGY);schema['entailment_rules']=[]
    predicates=['desires','rejects','committed_to','neglects','expects','supports']
    for i,(first,second) in enumerate(zip(predicates,predicates[1:])):
        schema['entailment_rules'].append({'id':str(i),'if':[{'source':'?x','relation':first,'target':'?y'}],
            'then':{'source':'?x','relation':second,'target':'?y'},'confidence_factor':1.,'rationale':'custom rule'})
    e=event([('a','A','Agent'),('b','B','Entity')],[('a','desires','b',{})])
    result=expand_entailments(e,schema)
    assert len(result.relations)==5
    assert not any(r.relation=='supports' for r in result.relations)


def test_relation_limit_bound_retains_existing_assertions():
    # Relation cap was raised from 60 to MAX_RELATIONS (150) to support long scraped news articles.
    from src.models import MAX_RELATIONS
    e=preference_graph();e.relations=[e.relations[0]]*(MAX_RELATIONS-2)+[e.relations[1]]
    assert len(expand_entailments(e).relations)==MAX_RELATIONS
