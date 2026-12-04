"""Validated templates and deterministic, pruned injective graph assignment."""
import json
from collections import defaultdict
import networkx as nx
from .models import ROOT, MemeTemplate, compatible
from .inference import normalize_event, expand_entailments


def templates(directory=None):
    library=[];seen=set()
    for path in sorted((directory or ROOT/'memes/annotations').glob('*.json')):
        try:template=MemeTemplate.model_validate_json(path.read_text())
        except ValueError as exc:raise ValueError('Invalid template '+str(path)+': '+str(exc)) from exc
        if template.id in seen:raise ValueError('Duplicate template ID: '+template.id)
        seen.add(template.id);library.append(template.model_dump())
    return library


def build_graph(event):
    graph=nx.MultiDiGraph()
    for entity in event.entities:graph.add_node(entity.id,label=entity.label,type=entity.type)
    for relation in event.relations:graph.add_edge(relation.source,relation.target,**relation.model_dump())
    return graph


def _prepare(event,allow_inferred):
    event=normalize_event(event)
    return expand_entailments(event) if allow_inferred else event


def _template(value):
    return value.model_dump() if isinstance(value,MemeTemplate) else MemeTemplate.model_validate(value).model_dump()


def _match(event,template,allow_inferred,penalty):
    roles=template['roles'];keys=list(roles);edges=template['relationships']
    nodes={entity.id:entity for entity in event.entities}
    required_total=sum(edge['required'] for edge in edges)
    denominator=sum(edge['weight'] for edge in edges)
    lookup={}
    for relation in event.relations:
        # Explicit negation is retained even when interpretations are disabled.
        if not allow_inferred and relation.status!='stated' and not relation.negated:continue
        key=(relation.relation,relation.source,relation.target,relation.comparison)
        pair=lookup.setdefault(key,[None,None]);side=int(relation.negated)
        if pair[side] is None or relation.confidence>pair[side].confidence:pair[side]=relation
    records=[];incident=defaultdict(set);support=defaultdict(float)
    for edge in edges:
        edge_records=[]
        for (predicate,source,target,comparison),pair in lookup.items():
            if predicate!=edge['relation'] or bool(comparison)!=bool(edge['comparison']):continue
            binding={};valid=True
            for role,value in [(edge['source'],source),(edge['target'],target)]+([(edge['comparison'],comparison)] if edge['comparison'] else []):
                if role in binding and binding[role]!=value:valid=False;break
                if not compatible(nodes[value].type,roles[role]['type']):valid=False;break
                binding[role]=value
            if not valid or len(set(binding.values()))!=len(binding):continue
            positive,negative=pair
            edge_records.append((binding,positive,negative))
            for role,value in binding.items():
                incident[role].add(value)
                support[(role,value)]+=edge['weight']*((positive.confidence if positive else 0)-penalty*(negative.confidence if negative else 0))
        records.append(edge_records)
    candidates={}
    for role,spec in roles.items():
        compatible_ids=[node.id for node in event.entities if compatible(node.type,spec['type'])]
        candidates[role]=sorted(incident[role] or compatible_ids,key=lambda value:(-support[(role,value)],value))
    order=sorted(keys,key=lambda role:(len(candidates[role]),keys.index(role)))
    edge_roles=[{edge['source'],edge['target']}|({edge['comparison']} if edge['comparison'] else set()) for edge in edges]
    best=None;mapping={};used=set()

    def record_fits(binding,assignment,occupied):
        return all((assignment[role]==value if role in assignment else value not in occupied) for role,value in binding.items())

    def tuple_evidence(edge,assignment):
        source=assignment.get(edge['source']);target=assignment.get(edge['target'])
        comparison=assignment.get(edge['comparison']) if edge['comparison'] else None
        if source is None or target is None or (edge['comparison'] and comparison is None):return None,None
        return lookup.get((edge['relation'],source,target,comparison),(None,None))

    def negative_scope():
        # An omitted role cannot conceal an explicit negative edge when incident
        # evidence uniquely identifies that role's entity. This adds no
        # positive rewards and does not force unrelated type-compatible fillers.
        effective=dict(mapping)
        for role in keys:
            if effective[role] is not None:continue
            constraints=[]
            for rs,rows in zip(edge_roles,records):
                if role not in rs or any(effective.get(other) is None for other in rs-{role}):continue
                values={binding[role] for binding,positive,_ in rows if positive and positive.confidence>0
                        and binding[role] not in used
                        and all(effective[other]==binding[other] for other in rs-{role})}
                if not values:
                    # A uniquely identified explicitly rejected alternative is
                    # evidence too; omitting it must not erase that negation.
                    values={binding[role] for binding,_,negative in rows if negative
                            and binding[role] not in used
                            and all(effective[other]==binding[other] for other in rs-{role})}
                if values:constraints.append(values)
            if constraints:
                values=set.intersection(*constraints)
                if len(values)==1:effective[role]=next(iter(values))
        return effective

    def evaluate():
        effective=negative_scope()
        reward=loss=0.;required_found=0;details=[]
        for edge in edges:
            positive,_=tuple_evidence(edge,mapping)
            _,negative=tuple_evidence(edge,effective)
            if positive and positive.confidence>0:
                reward+=edge['weight']*positive.confidence
                required_found+=int(edge['required'])
            if negative:loss+=penalty*edge['weight']*negative.confidence
            state='contradictory' if negative else ('matched' if positive and positive.confidence>0 else 'missing')
            detail={**edge,'state':state,'evidence':(negative or positive).model_dump() if negative or positive else None,
                    'positive_evidence':positive.model_dump() if positive else None,'negative_evidence':negative.model_dump() if negative else None}
            if negative and effective!=mapping:detail['contradiction_mapping']={r:effective[r] for r in keys if mapping[r]!=effective[r]}
            details.append(detail)
        score=round(max(0.,min(1.,(reward-loss)/denominator)),4)
        has_req_contradiction=any(d['state']=='contradictory' and d['required'] for d in details)
        # Zero-score completions never get a bonus over genuine partial evidence.
        all_required_ok=int(required_found==required_total and not has_req_contradiction and score>0)
        quality=(all_required_ok,score,required_found,-int(has_req_contradiction),sum(value is not None for value in mapping.values()))
        return quality,{'template_id':template['id'],'name':template['name'],'score':score,
            'mapping':{role:mapping[role] for role in keys},'details':details,'required_found':required_found,'required_total':required_total}

    def upper_bound():
        reward=loss=0.;possible=0;contradiction=False
        for edge,rs,rows in zip(edges,edge_roles,records):
            if rs<=mapping.keys():
                positive,negative=tuple_evidence(edge,mapping)
                confidence=positive.confidence if positive else 0
                if negative:
                    loss+=penalty*edge['weight']*negative.confidence
                    contradiction=contradiction or edge['required']
            else:
                confidence=max((positive.confidence for binding,positive,_ in rows if positive and record_fits(binding,mapping,used)),default=0)
            reward+=edge['weight']*confidence
            possible+=int(edge['required'] and confidence>0)
        score=round(max(0.,min(1.,(reward-loss)/denominator)),4)
        return (int(possible==required_total and not contradiction and score>0),score,possible,-int(contradiction),len(keys))

    def search(depth):
        nonlocal best
        if best is not None and upper_bound()<=best[0]:return
        if depth==len(order):
            result=evaluate()
            if best is None or result[0]>best[0]:best=result
            return
        role=order[depth]
        for value in candidates[role]+[None]:
            if value is not None and value in used:continue
            mapping[role]=value
            if value is not None:used.add(value)
            search(depth+1)
            if value is not None:used.remove(value)
            del mapping[role]
            if best and best[0]==(1,1.,required_total,0,len(keys)):break
    search(0)
    return best[1]


def match(event,template,allow_inferred=True,penalty=1.):
    return _match(_prepare(event,allow_inferred),_template(template),allow_inferred,penalty)


def rank(event,library,threshold=.70,allow_inferred=True,penalty=1.):
    event=_prepare(event,allow_inferred)
    results=sorted([_match(event,_template(template),allow_inferred,penalty) for template in library],key=lambda item:item['score'],reverse=True)
    eligible=[result for result in results if result['score']>0 and result['score']>=threshold
              and result['required_found']==result['required_total']
              and not any(d['state']=='contradictory' and d['required'] for d in result['details'])]
    return results,eligible[0] if eligible else None
