"""Pydantic v2 data contracts for Meme2Ontology v1.0.

Entity types and predicate names are plain strings validated dynamically
against ontology/schema.json (the single source of truth).
"""
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PRESETS = ["qwen3.5:9b", "gemma4:12b", "gemma4:26b", "qwen3.5:4b"]


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    llm_provider: Literal["ollama", "openai_compat"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    model_name: str = "qwen3.5:9b"
    num_ctx: int = 8192
    temperature: float = 0.0
    think: bool = False
    request_timeout_sec: int = 30
    max_repair_retries: int = 1
    batch_limit: int = 10
    max_input_chars: int = 3500
    scrape_timeout_sec: int = 6
    allow_pragmatic_leaps: bool = True
    custom_rules_prompt: Optional[str] = None


class IndexedSentence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int = Field(ge=1)
    text: str


class NormalizedArticle(BaseModel):
    model_config = ConfigDict(extra="forbid")
    article_id: str
    source_type: Literal["rss", "pasted"]
    title: str
    publisher: str = ""
    url: str = ""
    published_at: str = ""
    raw_text: str
    used_fallback_summary: bool = False
    truncated: bool = False
    sentences: List[IndexedSentence] = Field(default_factory=list)


class NarrativeEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=64)
    canonical_name: str = Field(min_length=1, max_length=200)
    display_label: str = Field(min_length=1, max_length=120)
    type: str = Field(min_length=1)
    aliases: List[str] = Field(default_factory=list)


class NarrativeEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str = Field(min_length=1)
    relation: str = Field(min_length=1)
    target_id: str = Field(min_length=1)
    comparison_id: Optional[str] = None
    polarity: Literal["positive", "negated"] = "positive"
    support_tier: Literal["explicit", "pragmatic"] = "explicit"
    attribution: Optional[str] = None
    quote: str = Field(min_length=1)
    sentence_ids: List[int] = Field(min_length=1)


class NarrativeGraphExtractionPayload(BaseModel):
    """Structured LLM extraction payload (article_id is attached post-extraction)."""
    model_config = ConfigDict(extra="forbid")
    entities: List[NarrativeEntity] = Field(max_length=25)
    edges: List[NarrativeEdge] = Field(max_length=40)


class NarrativeGraph(BaseModel):
    model_config = ConfigDict(extra="forbid")
    article_id: str
    entities: List[NarrativeEntity] = Field(default_factory=list, max_length=25)
    edges: List[NarrativeEdge] = Field(default_factory=list, max_length=40)
    dropped_ungrounded_count: int = 0


class PredicateSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str
    source_types: List[str] = Field(min_length=1)
    target_types: List[str] = Field(min_length=1)
    requires_comparison: bool = False
    comparison_types: List[str] = Field(default_factory=list)


class OntologySchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str
    entity_types: Dict[str, str] = Field(min_length=1)
    predicates: Dict[str, PredicateSpec] = Field(min_length=1)


class TemplateRole(BaseModel):
    model_config = ConfigDict(extra="forbid")
    allowed_types: List[str] = Field(min_length=1)
    description: str = ""


class TemplateEdgeConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str
    relation: str
    target: str
    comparison: Optional[str] = None


class TemplateDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    template_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    priority: int = 1
    image_path: str = ""
    image_source: str = ""
    attribution: str = ""
    abstract_description: str = ""
    roles: Dict[str, TemplateRole] = Field(min_length=1)
    required_edges: List[TemplateEdgeConstraint] = Field(min_length=1)
    optional_boost_edges: List[TemplateEdgeConstraint] = Field(default_factory=list)
    slot_mapping: Dict[str, str] = Field(default_factory=dict)
    caption_boxes: Dict[str, Tuple[float, float, float, float]] = Field(default_factory=dict)


class BoundEdgeEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    constraint: TemplateEdgeConstraint
    edge: NarrativeEdge


class TemplateCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    template_id: str
    template_name: str
    eligible: bool
    match_tier: Literal["strong", "playful", "none"]
    role_bindings: Dict[str, NarrativeEntity] = Field(default_factory=dict)
    matched_required: List[BoundEdgeEvidence] = Field(default_factory=list)
    matched_optional: List[BoundEdgeEvidence] = Field(default_factory=list)
    missing_required: List[TemplateEdgeConstraint] = Field(default_factory=list)
    contradictions: List[BoundEdgeEvidence] = Field(default_factory=list)
    explicit_ratio: float = 0.0
    unique_sentences: int = 0
    diagnostic_reason: str = ""


class ArticlePipelineResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    article: NormalizedArticle
    status: Literal["matched", "skipped", "extraction_error"]
    graph: Optional[NarrativeGraph] = None
    winner: Optional[TemplateCandidate] = None
    runner_ups: List[TemplateCandidate] = Field(default_factory=list)
    overall_skip_reason: Optional[str] = None
    error_message: Optional[str] = None
    rendered_png_path: Optional[str] = None
    latency_ms: float = 0.0
