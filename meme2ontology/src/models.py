"""Shared schema and type validation. This module has no template knowledge."""
import json
from pathlib import Path
from typing import List, Optional, Literal
from pydantic import BaseModel, Field, model_validator, ConfigDict

ROOT = Path(__file__).resolve().parents[1]
ONTOLOGY = json.loads((ROOT / 'ontology/schema.json').read_text())


def compatible(actual, expected):
    while actual:
        if actual == expected:
            return True
        actual = ONTOLOGY['types'].get(actual)
    return False


class Entity(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str = Field(min_length=1, max_length=80)
    label: str = Field(min_length=1, max_length=250)
    type: str


class Relation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source: str
    relation: str
    target: str
    comparison: Optional[str] = None
    confidence: float = Field(default=1.0, ge=0, le=1)
    status: Literal['stated', 'inferred'] = 'stated'
    negated: bool = False
    evidence: str = Field(min_length=1, max_length=1500)
    rationale: str = ''


class Event(BaseModel):
    model_config = ConfigDict(extra='forbid')
    summary: str = Field(max_length=1200)
    entities: List[Entity] = Field(max_length=18)
    relations: List[Relation] = Field(max_length=60)
    unknowns: List[str] = Field(default_factory=list, max_length=30)

    @model_validator(mode='after')
    def validate_graph(self):
        entities = {e.id: e for e in self.entities}
        if len(entities) != len(self.entities):
            raise ValueError('Entity IDs must be unique')
        for entity in self.entities:
            if entity.type not in ONTOLOGY['types']:
                raise ValueError('Unknown entity type: ' + entity.type)
        for r in self.relations:
            if r.source not in entities or r.target not in entities:
                raise ValueError('Relation endpoints must reference entity IDs')
            spec = ONTOLOGY['relations'].get(r.relation)
            if not spec:
                raise ValueError('Unknown relation: ' + r.relation)
            if not any(compatible(entities[r.source].type, t) for t in spec['source']):
                raise ValueError('Invalid source type for ' + r.relation)
            if not any(compatible(entities[r.target].type, t) for t in spec['target']):
                raise ValueError('Invalid target type for ' + r.relation)
            if r.relation == 'prefers':
                if r.comparison not in entities:
                    raise ValueError('prefers requires an explicit comparison entity')
                if r.comparison == r.target:
                    raise ValueError('Preference target and comparison must differ')
            elif r.comparison is not None:
                raise ValueError('Only prefers accepts a comparison')
        return self


def validate_evidence(event, text):
    """All excerpts must occur in the submitted source, including inferred edges."""
    normalized = ' '.join(text.split()).casefold()
    for r in event.relations:
        if ' '.join(r.evidence.split()).casefold() not in normalized:
            raise ValueError('Evidence is not in source: ' + r.evidence[:100])
    return event
