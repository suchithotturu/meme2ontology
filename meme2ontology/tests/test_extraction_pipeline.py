import json
from copy import deepcopy
import pytest
from src.models import Event,validate_evidence
from src.graph_matcher import rank,templates
from src.ontology_extractor import extract_rules,extract_ollama,extract_openai_compat,extraction_prompt,register_extractor,FunctionExtractor,extract_event,EXTRACTORS


CASES=[
 ('DMK voting with BJP instead of Congress for delimitation','distracted_boyfriend'),
 ('The studio shifts budget from maintenance to AI hype.','distracted_boyfriend'),
 ('Alex is committed to studying but is spending too much time on games.','distracted_boyfriend'),
 ('The company ignored warnings and raised fees, triggering backlash then expressed shock.','surprised_pikachu'),
 ('After being warned, the team disabled backups, causing an outage. The team complained after the outage.','surprised_pikachu'),
 ('The CEO says things are under control amid layoffs and protests.','this_is_fine'),
 ('The executive said operations are manageable despite an outage.','this_is_fine'),
 ('The director insisted business as usual amid protests and a strike.','this_is_fine'),
]


@pytest.mark.parametrize('text,expected',CASES)
def test_realistic_rule_paraphrases(text,expected):
    event=validate_evidence(extract_rules(text),text)
    _,selected=rank(event,templates())
    assert selected and selected['template_id']==expected,event.model_dump_json(indent=2)
    assert all(r.evidence_sentences for r in event.relations)


@pytest.mark.parametrize('text',[
 'DMK met with BJP to discuss delimitation',
 'An earthquake knocked out power and the mayor expressed shock',
 'The CEO admitted the outage is severe and apologized',
 'The team is committed to maintenance. The team prefers AI over maintenance. The team did not neglect maintenance.',
])
def test_required_adversarial_controls(text):
    assert rank(extract_rules(text),templates())[1] is None


def test_single_entity_per_label_and_type_upgrade():
    event=extract_rules('Alex prefers Morgan over Taylor. Morgan rejects spam.')
    morgan=[e for e in event.entities if e.label=='Morgan']
    assert len(morgan)==1 and morgan[0].type=='Agent'


@pytest.mark.parametrize('phrase',[
    'votes with Beta instead of Gamma', 'sides with Beta rather than Gamma',
    'aligns with Beta over Gamma', 'backs Beta instead of Gamma',
    'goes for Beta rather than Gamma', 'chooses Beta over Gamma',
    'picks Beta instead of Gamma', 'defected from Gamma to Beta',
    'split from Gamma to join Beta', 'broke from Gamma to support Beta',
    'broke with Gamma to back Beta', 'abandoned Gamma for Beta', 'ditched Gamma for Beta',
])
def test_general_alignment_and_defection_constructions(phrase):
    event=extract_rules('Alpha '+phrase+' on zoning.')
    _,selected=rank(event,templates())
    labels={node.id:node.label for node in event.entities}
    assert selected and {role:labels[node] for role,node in selected['mapping'].items()}=={'A':'Alpha','B':'Gamma','C':'Beta'}
    assert not any(edge.relation=='neglects' for edge in event.relations)


def test_contextual_clause_does_not_wipe_actor():
    event=extract_rules('Alex has a partner. Meanwhile. He is hanging out with friends too much.')
    assert rank(event,templates())[1]['template_id']=='distracted_boyfriend'


def test_says_does_not_disable_contrast_clause_splitting():
    event=extract_rules('The team says nothing but the studio votes with artists instead of managers.')
    assert rank(event,templates())[1]['template_id']=='distracted_boyfriend'


def mocked_graphs():
    def node(i,label,kind):return {'id':i,'label':label,'type':kind}
    def edge(a,p,b,quote,indices,**kw):return dict(source=a,relation=p,target=b,evidence=quote,evidence_sentences=indices,**kw)
    return [
      ('Council chose developers instead of residents.','distracted_boyfriend',{'summary':'Choice','entities':[node('a','Council','Group'),node('b','residents','Group'),node('c','developers','Group')],
       'relations':[edge('a','prefers','c','chose developers instead of residents',[1],comparison='b',confidence=.9),edge('a','committed_to','b','instead of residents',[1],confidence=.75,status='inferred',rationale='Presupposed expected alignment.')]}),
      ('The operator disabled backups despite warnings. Data loss was foreseeable. The operator expressed shock.','surprised_pikachu',{'summary':'Own action and reaction','entities':[node('a','operator','Agent'),node('b','disabled backups','Action'),node('c','Data loss','NegativeOutcome')],
       'relations':[edge('a','performs','b','The operator disabled backups',[1]),edge('b','predictably_causes','c','disabled backups despite warnings ... Data loss was foreseeable',[1,2],confidence=.9,status='inferred',rationale='Explicit warning and foreseeability.'),edge('a','surprised_by','c','The operator expressed shock',[3],confidence=.8,status='inferred',rationale='Indirect reaction cue.')]}),
      ('The executive said things are under control. An outage and protests continue.','this_is_fine',{'summary':'Minimization amid adverse circumstances','entities':[node('a','executive','Agent'),node('p','things are under control','Proposition'),node('s','outage and protests','NegativeSituation')],
       'relations':[edge('a','claims','p','said things are under control',[1]),edge('p','contradicts','s','things are under control ... An outage and protests continue',[1,2],confidence=.8,status='inferred',rationale='Pragmatic tension, not a claim of lying.')]}),
    ]


class Response:
    def __init__(self,payload):self.payload=payload
    def raise_for_status(self):pass
    def json(self):return self.payload


@pytest.mark.parametrize('text,expected,raw',mocked_graphs())
@pytest.mark.parametrize('backend',['ollama','openai'])
def test_mocked_llm_graphs_for_all_templates(monkeypatch,text,expected,raw,backend):
    calls=[]
    def post(url,**kw):
        calls.append((url,kw))
        return Response({'response':json.dumps(raw)} if backend=='ollama' else {'choices':[{'message':{'content':json.dumps(raw)}}]})
    monkeypatch.setattr('src.ontology_extractor.requests.post',post)
    monkeypatch.setenv('LLM_BASE_URL','https://llm.example/v1');monkeypatch.setenv('LLM_MODEL','test-model');monkeypatch.setenv('LLM_API_KEY','test-key')
    event=extract_ollama(text,'test-model') if backend=='ollama' else extract_openai_compat(text)
    assert validate_evidence(event,text)
    assert rank(event,templates())[1]['template_id']==expected
    assert len(calls)==1
    if backend=='openai':
        assert calls[0][0]=='https://llm.example/v1/chat/completions'
        assert calls[0][1]['headers']['Authorization']=='Bearer test-key'


def test_one_repair_pass_receives_exact_validation_error(monkeypatch):
    text,_,raw=mocked_graphs()[0]
    broken=deepcopy(raw);broken['relations'].append(dict(raw['relations'][0],relation='unsupported'))
    replies=iter([broken,raw]);prompts=[]
    def post(url,**kw):
        prompts.append(kw['json']['prompt']);return Response({'response':json.dumps(next(replies))})
    monkeypatch.setattr('src.ontology_extractor.requests.post',post)
    event=extract_ollama(text,'test-model')
    assert len(prompts)==2 and 'Unknown relation: unsupported' in prompts[1]
    assert len(event.relations)==2


def test_stubborn_invalid_edge_does_not_destroy_valid_negative(monkeypatch):
    text='The team did not neglect maintenance.'
    raw={'summary':'Negation','entities':[{'id':'a','label':'team','type':'Agent'},{'id':'b','label':'maintenance','type':'Object'}],
         'relations':[{'source':'a','relation':'neglects','target':'b','negated':True,'evidence':text,'evidence_sentences':[1]},
                      {'source':'a','relation':'typo','target':'missing','evidence':text}]}
    calls=[]
    def post(url,**kw):calls.append(url);return Response({'response':json.dumps(raw)})
    monkeypatch.setattr('src.ontology_extractor.requests.post',post)
    event=extract_ollama(text,'test-model')
    assert len(calls)==2
    assert len(event.relations)==1 and event.relations[0].negated
    assert any('Dropped relation' in issue for issue in event.unknowns)


def test_invalid_repair_json_keeps_original_valid_fragments(monkeypatch):
    text,_,raw=mocked_graphs()[0]
    broken=deepcopy(raw);broken['relations'].append({'bad':'edge'})
    replies=iter([json.dumps(broken),'invalid json'])
    monkeypatch.setattr('src.ontology_extractor.requests.post',lambda *a,**kw:Response({'response':next(replies)}))
    event=extract_ollama(text,'test-model')
    assert len(event.relations)==2 and event.unknowns


def test_sentences_numbered_and_prompt_has_three_template_blind_examples():
    prompt=extraction_prompt('First sentence. Second sentence.')
    data=json.loads(prompt.rsplit('\nSOURCE_DATA:\n',1)[1])
    assert data=='[S1] First sentence.\n[S2] Second sentence.'
    for phrase in ['Distracted Boyfriend','This Is Fine','Surprised Pikachu','caption_boxes']:assert phrase not in prompt
    assert prompt.count('"output":')==3


def test_custom_registry_extractor(monkeypatch):
    text,_,raw=mocked_graphs()[0]
    monkeypatch.setitem(EXTRACTORS,'test-provider',FunctionExtractor(lambda text:Event.model_validate(raw),'test-v1'))
    assert extract_event(text,'test-provider').relations


def test_valid_negative_survives_a_repair_that_omits_it(monkeypatch):
    text='Alex prefers games over studying. Alex did not neglect studying.'
    original={'summary':'Source','entities':[{'id':'a','label':'Alex','type':'Agent'},{'id':'b','label':'studying','type':'Object'},{'id':'c','label':'games','type':'Object'}],
        'relations':[{'source':'a','relation':'neglects','target':'b','negated':True,'evidence':'Alex did not neglect studying.','evidence_sentences':[2]},
                     {'source':'a','relation':'typo','target':'c','evidence':'Alex prefers games over studying.'}]}
    repaired={'summary':'Choice','entities':original['entities'],'relations':[{'source':'a','relation':'prefers','target':'c','comparison':'b','evidence':'Alex prefers games over studying.','evidence_sentences':[1]}]}
    responses=iter([original,repaired])
    monkeypatch.setattr('src.ontology_extractor.requests.post',lambda *a,**kw:Response({'response':json.dumps(next(responses))}))
    result=extract_ollama(text,'test-model')
    assert any(edge.negated and edge.relation=='neglects' for edge in result.relations)
    assert any(edge.relation=='prefers' for edge in result.relations)


def test_long_article_stage1_distillation_rules_and_original_sentence_indices():
    filler=[f'Background paragraph {i} noted routine parliamentary scheduling and regional commentary without a dispute.' for i in range(1,10)]
    article=' '.join(filler[:4]+['DMK voting with BJP instead of Congress for delimitation.']+filler[4:])
    assert len(article)>1000
    event=validate_evidence(extract_rules(article),article)
    _,selected=rank(event,templates())
    assert selected and selected['template_id']=='distracted_boyfriend'
    # Evidence sentence index points to the exact 1-based sentence (S5) in the full original article.
    pref=next(r for r in event.relations if r.relation=='prefers')
    assert pref.evidence_sentences==[5]


def test_long_article_two_stage_llm_distillation_and_grounding(monkeypatch):
    sentences=[f'Routine background update number {i} covering municipal schedules and turnout figures in detail.' for i in range(1,9)]
    sentences[4]='The council sided with developers instead of residents on zoning.'
    long_article=' '.join(sentences)
    assert len(long_article)>700 and len(sentences)>6
    stage1_reply={'focal_claims':[{'claim':'The council sided with developers instead of residents on zoning.','evidence_sentences':[5],'polarity':'asserted','attribution':'narrator'}]}
    stage2_reply={
        'summary':'The council chose developers over residents on zoning.',
        'entities':[{'id':'a','label':'The council','type':'Group'},{'id':'b','label':'residents','type':'Group'},{'id':'c','label':'developers','type':'Group'}],
        'relations':[
            {'source':'a','relation':'prefers','target':'c','comparison':'b','evidence':'The council sided with developers instead of residents on zoning.','evidence_sentences':[5],'confidence':.9,'status':'stated'},
            {'source':'a','relation':'committed_to','target':'b','evidence':'instead of residents','evidence_sentences':[5],'confidence':.75,'status':'inferred','rationale':'Contrastive phrasing presupposes expected alignment.'},
        ],
        'unknowns':[],
    }
    prompts=[]
    replies=iter([stage1_reply,stage2_reply])
    def post(url,**kw):
        prompts.append(kw['json']['prompt'])
        return Response({'response':json.dumps(next(replies))})
    monkeypatch.setattr('src.ontology_extractor.requests.post',post)
    event=extract_ollama(long_article,'test-model')
    assert len(prompts)==2
    assert 'FOCAL_EVENT_DISTILLATION' in prompts[1]
    for prompt in prompts:
        for forbidden in ['Distracted Boyfriend','Surprised Pikachu','This Is Fine']:
            assert forbidden not in prompt
    assert validate_evidence(event,long_article)
    assert rank(event,templates())[1]['template_id']=='distracted_boyfriend'
