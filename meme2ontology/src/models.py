"""Ontology-bound data contracts, template validation and tolerant extraction repair."""
import json
from pathlib import Path
from typing import Dict, List, Optional, Literal, Tuple
from pydantic import BaseModel, Field, model_validator, ConfigDict
from .text_utils import normalized_text, split_sentences

ROOT=Path(__file__).resolve().parents[1]
ONTOLOGY=json.loads((ROOT/'ontology/schema.json').read_text())
MAX_ENTITIES=60
MAX_RELATIONS=150


def compatible(actual,expected):
    seen=set()
    while actual and actual not in seen:
        if actual==expected:return True
        seen.add(actual);actual=ONTOLOGY['types'].get(actual)
    return False


def specific_type(first,second):
    """Keep the more specific compatible type; incompatible types remain distinct."""
    if compatible(second,first):return second
    if compatible(first,second):return first
    return None


class Entity(BaseModel):
    model_config=ConfigDict(extra='forbid')
    id:str=Field(min_length=1,max_length=80)
    label:str=Field(min_length=1,max_length=250)
    type:str

    @model_validator(mode='after')
    def valid_type(self):
        if self.type not in ONTOLOGY['types']:raise ValueError('Unknown entity type: '+self.type)
        if not self.label.strip():raise ValueError('Entity label cannot be blank')
        return self


class Relation(BaseModel):
    model_config=ConfigDict(extra='forbid')
    source:str
    relation:str
    target:str
    comparison:Optional[str]=None
    confidence:float=Field(default=1.,ge=0,le=1)
    status:Literal['stated','inferred']='stated'
    negated:bool=False
    evidence:str=Field(min_length=1,max_length=24000)
    evidence_sentences:List[int]=Field(default_factory=list)
    rationale:str=''


def validate_relation(relation,entities):
    spec=ONTOLOGY['relations'].get(relation.relation)
    if not spec:raise ValueError('Unknown relation: '+relation.relation)
    for field in ('source','target'):
        entity=entities.get(getattr(relation,field))
        if entity is None:raise ValueError('Relation endpoints must reference entity IDs: '+field)
        if not any(compatible(entity.type,kind) for kind in spec[field]):
            raise ValueError('Invalid '+field+' type for '+relation.relation)
    if spec.get('requires_comparison') and relation.comparison is None:
        raise ValueError(relation.relation+' requires an explicit comparison entity')
    if relation.comparison is not None:
        if 'comparison' not in spec:raise ValueError(relation.relation+' does not accept a comparison')
        entity=entities.get(relation.comparison)
        if entity is None:raise ValueError('Comparison must reference an entity ID')
        if not any(compatible(entity.type,t) for t in spec['comparison']):raise ValueError('Invalid comparison type')
        if relation.comparison==relation.target:raise ValueError('Choice target and comparison must differ')


class Event(BaseModel):
    model_config=ConfigDict(extra='forbid')
    summary:str=Field(max_length=1200)
    entities:List[Entity]=Field(max_length=MAX_ENTITIES)
    relations:List[Relation]=Field(max_length=MAX_RELATIONS)
    unknowns:List[str]=Field(default_factory=list,max_length=30)

    @model_validator(mode='after')
    def valid_graph(self):
        nodes={e.id:e for e in self.entities}
        if len(nodes)!=len(self.entities):raise ValueError('Entity IDs must be unique')
        for relation in self.relations:validate_relation(relation,nodes)
        return self


def validate_evidence(event,text,sentences=None):
    sentences=split_sentences(text) if sentences is None else sentences
    normalized=normalized_text(text)
    for relation in event.relations:
        parts=[normalized_text(p) for p in relation.evidence.split(' ... ') if p.strip()]
        if not parts or any(part not in normalized for part in parts):
            raise ValueError('Evidence is not in source: '+relation.evidence[:100])
        if any(index<1 or index>len(sentences) for index in relation.evidence_sentences):
            raise ValueError('evidence_sentences index outside source sentence range')
    return event


def sanitize_event(raw_dict,text,sentences=None):
    """Recover valid graph fragments without changing the caller's dictionary."""
    raw=raw_dict if isinstance(raw_dict,dict) else {}
    unknowns=[str(v) for v in raw.get('unknowns',[]) if isinstance(v,str)] if isinstance(raw.get('unknowns',[]),list) else []
    for field in ('entities','relations'):
        if not isinstance(raw.get(field,[]),list):unknowns.append('Dropped malformed '+field+' container: expected a list')
    nodes={}
    for value in raw.get('entities',[]) if isinstance(raw.get('entities',[]),list) else []:
        try:
            entity=Entity.model_validate(value)
            if entity.id in nodes:raise ValueError('duplicate entity ID '+entity.id)
            if len(nodes)>=MAX_ENTITIES:raise ValueError('entity limit reached')
            nodes[entity.id]=entity
        except (ValueError,TypeError) as exc:unknowns.append('Dropped entity: '+str(exc)[:350])
    relations=[]
    for value in raw.get('relations',[]) if isinstance(raw.get('relations',[]),list) else []:
        try:
            relation=Relation.model_validate(value)
            validate_relation(relation,nodes)
            check=Event(summary='',entities=list(nodes.values()),relations=[relation])
            validate_evidence(check,text,sentences)
            if len(relations)>=MAX_RELATIONS:raise ValueError('relation limit reached')
            relations.append(relation)
        except (ValueError,TypeError) as exc:unknowns.append('Dropped relation: '+str(exc)[:350])
    if not isinstance(raw_dict,dict):unknowns.append('Extraction root was not a JSON object')
    if len(unknowns)>30:unknowns=unknowns[:29]+[str(len(unknowns)-29)+' further validation issues omitted']
    return Event(summary=str(raw.get('summary',text[:1200]))[:1200],entities=list(nodes.values()),relations=relations,unknowns=unknowns)


class TemplateRole(BaseModel):
    model_config=ConfigDict(extra='forbid')
    type:str
    description:str=''

    @model_validator(mode='after')
    def valid_type(self):
        if self.type not in ONTOLOGY['types']:raise ValueError('Unknown role type: '+self.type)
        return self


class TemplateEdge(BaseModel):
    model_config=ConfigDict(extra='forbid')
    source:str
    relation:str
    target:str
    comparison:Optional[str]=None
    weight:float=Field(default=1.,gt=0)
    required:bool=True


class MemeTemplate(BaseModel):
    model_config=ConfigDict(extra='forbid')
    id:str=Field(min_length=1)
    name:str=Field(min_length=1)
    roles:Dict[str,TemplateRole]=Field(min_length=1)
    relationships:List[TemplateEdge]=Field(min_length=1)
    image_path:str=''
    image_source:str=''
    attribution:str=''
    literal_description:str=''
    abstract_description:str=''
    mechanism:str=''
    caption_boxes:Dict[str,Tuple[float,float,float,float]]=Field(default_factory=dict)
    example_applications:List[str]=Field(default_factory=list)

    @model_validator(mode='after')
    def valid_template(self):
        nodes={key:Entity(id=key,label=key,type=role.type) for key,role in self.roles.items()}
        for edge in self.relationships:
            relation=Relation(source=edge.source,relation=edge.relation,target=edge.target,comparison=edge.comparison,evidence='template validation')
            validate_relation(relation,nodes)
        for role in self.caption_boxes:
            if role not in self.roles:raise ValueError('Caption box references unknown role: '+role)
        return self
