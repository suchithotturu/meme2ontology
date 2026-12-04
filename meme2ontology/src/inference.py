"""Pure, template-blind graph normalization and declarative forward chaining."""
from collections import defaultdict
from .models import ONTOLOGY, MAX_RELATIONS, Event, Relation, compatible, specific_type, validate_relation
from .text_utils import canonical_label, normalized_text


def normalize_event(event:Event)->Event:
    result=event.model_copy(deep=True)
    groups=defaultdict(list)
    canonical=[]
    aliases={}
    for entity in result.entities:
        key=canonical_label(entity.label)
        survivor=next((old for old in groups[key] if specific_type(old.type,entity.type) is not None),None)
        if survivor is None:
            groups[key].append(entity);canonical.append(entity);aliases[entity.id]=entity.id
        else:
            survivor.type=specific_type(survivor.type,entity.type)
            aliases[entity.id]=survivor.id
    nodes={e.id:e for e in canonical}
    edges=[]
    issues=list(result.unknowns)
    for original in result.relations:
        relation=original.model_copy(deep=True)
        relation.source=aliases[relation.source];relation.target=aliases[relation.target]
        if relation.comparison is not None:relation.comparison=aliases[relation.comparison]
        try:
            if original.source!=original.target and relation.source==relation.target and ONTOLOGY['relations'][relation.relation].get('irreflexive'):
                raise ValueError('merging introduced an irreflexive self-loop')
            validate_relation(relation,nodes)
            edges.append(relation)
        except ValueError as exc:issues.append('Dropped relation after normalization: '+str(exc))
    return Event(summary=result.summary,entities=canonical,relations=edges,unknowns=issues[:30])


def _key(edge):
    return edge.source,edge.relation,edge.target,edge.comparison


def _bind(pattern,edge,binding,nodes):
    if edge.negated!=pattern.get('negated',False):return None
    result=dict(binding)
    for field in ('source','relation','target','comparison'):
        if field not in pattern:continue
        term=pattern[field];actual=getattr(edge,field)
        if isinstance(term,str) and term.startswith('?'):
            if term in result and result[term]!=actual:return None
            result[term]=actual
        elif actual!=term:return None
    for field in ('source','target','comparison'):
        kinds=pattern.get(field+'_type')
        if kinds:
            entity=nodes.get(getattr(edge,field))
            kinds=[kinds] if isinstance(kinds,str) else kinds
            if entity is None or not any(compatible(entity.type,kind) for kind in kinds):return None
    for variable,kinds in pattern.get('types',{}).items():
        entity=nodes.get(result.get(variable))
        kinds=[kinds] if isinstance(kinds,str) else kinds
        if entity is None or not any(compatible(entity.type,kind) for kind in kinds):return None
    return result


def _ground(pattern,binding):
    result={}
    for key in ('source','relation','target','comparison'):
        if key not in pattern:continue
        term=pattern[key]
        result[key]=binding[term] if isinstance(term,str) and term.startswith('?') else term
    return result


def _provenance(premises):
    snippets=[]
    indices=set()
    for edge in premises:
        indices.update(edge.evidence_sentences)
        for snippet in edge.evidence.split(' ... '):
            snippet=snippet.strip()
            if not snippet:continue
            normalized=normalized_text(snippet)
            if any(normalized in normalized_text(old) for old in snippets):continue
            snippets=[old for old in snippets if normalized_text(old) not in normalized]
            snippets.append(snippet)
    return ' ... '.join(snippets),sorted(indices)


def expand_entailments(event:Event,schema=ONTOLOGY)->Event:
    result=event.model_copy(deep=True)
    nodes={e.id:e for e in result.entities}
    rules=schema.get('entailment_rules',[])
    for _ in range(4):
        by_predicate=defaultdict(list)
        for edge in result.relations:by_predicate[edge.relation].append(edge)
        negatives={_key(edge) for edge in result.relations if edge.negated}
        best={}
        for edge in result.relations:
            key=(_key(edge),edge.negated)
            best[key]=max(best.get(key,-1),edge.confidence)
        added=[]
        for rule in rules:
            patterns=rule['if']
            if not patterns:raise ValueError('Entailment rule needs at least one premise: '+rule['id'])
            factor=float(rule['confidence_factor'])
            if not 0<=factor<=1:raise ValueError('Invalid confidence_factor for '+rule['id'])
            states=[({},[])]
            for pattern in patterns:
                next_states=[]
                predicate=pattern.get('relation')
                candidates=by_predicate.get(predicate,[]) if predicate and not predicate.startswith('?') else result.relations
                for binding,premises in states:
                    for edge in candidates:
                        bound=_bind(pattern,edge,binding,nodes)
                        if bound is not None:next_states.append((bound,premises+[edge]))
                states=next_states
                if not states:break
            for binding,premises in states:
                data=_ground(rule['then'],binding)
                confidence=round(min(edge.confidence for edge in premises)*factor,4)
                key=(data['source'],data['relation'],data['target'],data.get('comparison'))
                negated=bool(rule['then'].get('negated',False))
                if (not negated and key in negatives) or best.get((key,negated),-1)>=confidence:continue
                if len(result.relations)+len(added)>=MAX_RELATIONS:break
                evidence,indices=_provenance(premises)
                derived=Relation(**data,confidence=confidence,status='inferred',negated=negated,
                    evidence=evidence,evidence_sentences=indices,rationale='['+rule['id']+'] '+rule['rationale'])
                validate_relation(derived,nodes)
                added.append(derived);best[(key,negated)]=confidence
                if negated:negatives.add(key)
        if not added:break
        result.relations.extend(added)
        if len(result.relations)>=MAX_RELATIONS:break
    return result
