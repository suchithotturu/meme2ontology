"""Deterministic, injective role assignment with consistent edge mappings."""
import itertools
import json
import networkx as nx
from .models import ROOT, compatible


def templates():
    return [json.loads(p.read_text()) for p in sorted((ROOT / 'memes/annotations').glob('*.json'))]


def build_graph(event):
    graph = nx.MultiDiGraph()
    for e in event.entities:
        graph.add_node(e.id, label=e.label, type=e.type)
    for r in event.relations:
        graph.add_edge(r.source, r.target, **r.model_dump())
    return graph


def match(event, template, allow_inferred=True, penalty=1.0):
    roles = template['roles']
    keys = list(roles)
    # Unassigned roles permit partial matches when compatible entities are absent.
    # Maximize assignment coverage BEFORE score so dropping a role cannot dodge
    # explicit contradictory evidence.
    choices = [[e.id for e in event.entities if compatible(e.type, roles[k]['type'])] + [None] for k in keys]
    edges = template['relationships']
    denominator = sum(e['weight'] for e in edges)
    graph = build_graph(event)
    best = None
    for values in itertools.product(*choices):
        assigned = [v for v in values if v is not None]
        if len(set(assigned)) != len(assigned):
            continue
        mapping = dict(zip(keys, values))
        details, reward, loss, required_found = [], 0.0, 0.0, 0
        for edge in edges:
            a, b = mapping[edge['source']], mapping[edge['target']]
            c = mapping.get(edge.get('comparison'))
            candidates = []
            if a is not None and b is not None and (not edge.get('comparison') or c is not None):
                for r in graph.get_edge_data(a, b, default={}).values():
                    if r['relation'] == edge['relation'] and r['comparison'] == c:
                        if allow_inferred or r['status'] == 'stated':
                            candidates.append(r)
            positive = max((r for r in candidates if not r['negated']), key=lambda r: r['confidence'], default=None)
            negative = max((r for r in candidates if r['negated']), key=lambda r: r['confidence'], default=None)
            # Both positive and explicit negative evidence are retained; neither erases the other.
            if positive:
                reward += edge['weight'] * positive['confidence']
                if edge.get('required', True):
                    required_found += 1
            if negative:
                loss += penalty * edge['weight'] * negative['confidence']
            state = 'contradictory' if negative else ('matched' if positive else 'missing')
            details.append({**edge, 'state': state, 'evidence': negative or positive,
                            'positive_evidence': positive, 'negative_evidence': negative})
        score = max(0.0, min(1.0, (reward - loss) / denominator))
        quality = (len(assigned), score, required_found)
        if best is None or quality > best[0]:
            best = (quality, {'template_id': template['id'], 'name': template['name'],
                             'score': round(score, 4), 'mapping': mapping,
                             'details': details, 'required_found': required_found,
                             'required_total': sum(e.get('required', True) for e in edges)})
    return best[1]


def rank(event, library, threshold=.70, allow_inferred=True, penalty=1.0):
    results = sorted([match(event, t, allow_inferred, penalty) for t in library], key=lambda x: x['score'], reverse=True)
    # Essential relations are a gate in addition to the scalar score.
    eligible = [r for r in results if r['score'] >= threshold and r['required_found'] == r['required_total']
                and not any(d['state'] == 'contradictory' and d.get('required', True) for d in r['details'])]
    return results, (eligible[0] if eligible else None)
