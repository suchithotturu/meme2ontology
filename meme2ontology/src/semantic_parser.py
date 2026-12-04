"""Trained syntax -> literal observations -> separately justified abstractions.

The extractor has no template imports, party-name lists, or meme selection logic.
spaCy supplies tokenization, lemmas, dependencies, noun phrases and entities.
Small semantic rules map those annotations into the shared ontology.
"""
from functools import lru_cache
from time import perf_counter
import re
from .models import MAX_ENTITIES, MAX_RELATIONS, Entity, Relation, Event, specific_type, sanitize_event
from .text_utils import canonical_label, split_sentences, evidence_indices
from .inference import normalize_event

MODEL = 'en_core_web_sm'
PARSER_VERSION = 'spacy-en_core_web_sm-3.8.0+ontology-0.5'
SUBJECTS = {'nsubj','nsubjpass','csubj'}
OBJECTS = {'dobj','obj','attr','oprd'}
AFFILIATIONS = {'ally','partner','alliance','coalition'}
RELATIONSHIPS = {'girlfriend','boyfriend','wife','husband','spouse','partner'}
CHOICE_VERBS = {'vote','side','align','back','support','choose','pick','prefer','favor','favour','prioritize','prioritise'}
PRONOUNS = {'he','she','they','it','his','her','their','its','him','them'}


@lru_cache(maxsize=1)
def pipeline():
    import spacy
    return spacy.load(MODEL)


def parser_status():
    from importlib.util import find_spec
    return bool(find_spec('spacy') and find_spec(MODEL))


class SemanticExtractor:
    def __init__(self, doc):
        self.doc = doc
        self.entities = {}
        self.edges = []
        self.observations = []
        self.derivations = []
        self.unknowns = []
        self.last_subject = None
        self.subject_context = {}
        self.chunks = {chunk.root.i:chunk for chunk in doc.noun_chunks}
        self.alliances = {}
        self.commitments = {}
        self.roles = {}
        self.seen = set()

    def node(self,label,kind='Agent'):
        label = label.strip(' \"“”,;')[:250]
        if not label:
            return None
        key = canonical_label(label)
        if key in self.entities:
            upgraded=specific_type(self.entities[key].type,kind)
            if upgraded:self.entities[key].type=upgraded
            return self.entities[key].id
        if key not in self.entities:
            if len(self.entities)>=MAX_ENTITIES:
                if 'Graph size limit reached; try a shorter passage.' not in self.unknowns:
                    self.unknowns.append('Graph size limit reached; try a shorter passage.')
                return None
            self.entities[key]=Entity(id='e'+str(len(self.entities)+1),label=label,type=kind)
        return self.entities[key].id

    def label(self,entity):
        return next((e.label for e in self.entities.values() if e.id==entity),'')

    def phrase(self,token,referent=True):
        appos = [c for c in token.children if c.dep_=='appos' and c.pos_ in ('NOUN','PROPN')]
        if referent and appos and token.lemma_.lower() in AFFILIATIONS | RELATIONSHIPS:
            return self.phrase(appos[-1],False)
        span = self.chunks.get(token.i)
        members = list(span) if span is not None else [c for c in token.subtree if c.dep_ in ('compound','amod','det','poss') or c.i==token.i]
        members = [t for t in members if (t.i==token.i or t.dep_ not in ('poss','case')) and not t.is_punct]
        # 'my friend' and 'his other friend' must remain distinct descriptions.
        if token.lemma_.lower()=='friend':
            members = list(span) if span is not None else members
        if referent and any(t.lemma_.lower() in AFFILIATIONS for t in members):
            named = [t for t in members if t.pos_=='PROPN']
            if named:
                members=named
        value=' '.join(t.text for t in sorted(members,key=lambda t:t.i))
        return value.strip(' \"“”,')

    def subject(self,verb):
        direct = [c for c in verb.children if c.dep_ in SUBJECTS]
        if direct:
            token=direct[0]
            if token.lower_ in PRONOUNS:
                return self.subject_context.get(verb.sent.start,self.last_subject)
            return self.node(self.phrase(token))
        if verb.dep_ in ('conj','xcomp','ccomp','acomp') and verb.head!=verb:
            return self.subject(verb.head)
        if verb.dep_ in ('acl','relcl') and verb.head.pos_ in ('NOUN','PROPN'):
            return self.node(self.phrase(verb.head))
        return None

    def add(self,a,predicate,b,evidence,confidence=1.,inferred=False,rationale='',comparison=None,negated=False,literal=False):
        if not a or not b or len(self.edges)>=MAX_RELATIONS or (predicate in ('prefers','chooses_over') and not comparison):
            return
        if predicate in ('prefers','chooses_over') and b==comparison:
            return
        key=(a,predicate,b,comparison,negated)
        if key in self.seen:
            return
        self.seen.add(key)
        self.edges.append(Relation(source=a,relation=predicate,target=b,evidence=evidence[:1500],evidence_sentences=evidence_indices(evidence,split_sentences(self.doc.text)),confidence=confidence,
            status='inferred' if inferred else 'stated',rationale=rationale,comparison=comparison,negated=negated))
        row={'subject':self.label(a),'relation':predicate,'object':self.label(b),'evidence':evidence[:1500],
             'status':'inferred' if inferred else 'stated','negated':negated}
        if comparison:
            row['over']=self.label(comparison)
        if literal:
            self.observations.append(row)
        elif inferred:
            self.derivations.append({**row,'reason':rationale,'confidence':confidence})

    def negated(self,verb):
        scopes = [verb]
        if verb.head!=verb and verb.dep_ in ('xcomp','ccomp','conj'):
            scopes.append(verb.head)
        return any(c.dep_=='neg' or c.lower_ in ('never',"n't") for node in scopes for c in node.children)

    def uncertain(self,verb):
        return any(t.lower_ in {'if','whether','might','could','would','rumor','rumour','allegedly','suppose','imagine'} for t in verb.sent)

    def prep_objects(self,verb,names):
        result=[]
        for child in verb.children:
            if child.lower_ in names and child.dep_ in ('prep','agent','dative'):
                result.extend(c for c in child.children if c.dep_ in ('pobj','obj'))
        return result

    def contrast(self,verb):
        # The small model sometimes attaches 'instead of' to the issue noun.
        # Find contrast tokens within this predicate's sentence and resolve their
        # next noun phrase using the trained chunk and apposition annotations.
        tokens=list(verb.sent)
        markers=[]
        for i,t in enumerate(tokens[:-1]):
            if t.i<=verb.i:
                continue
            if (t.lower_,tokens[i+1].lower_) in {('instead','of'),('rather','than')}:
                markers.append(tokens[i+1])
            elif t.lower_=='over' and verb.lemma_.lower() in {'choose','pick','prefer','favor','favour'}:
                markers.append(t)
        if not markers:
            return None,None
        marker=markers[0]
        # Do not capture the contrast from a separate finite action/actor.
        intervening=[t for t in verb.sent if verb.i<t.i<marker.i and t.pos_=='VERB' and t.dep_ in ('conj','ccomp','advcl') and any(c.dep_ in SUBJECTS for c in t.children)]
        if intervening:
            return None,None
        chunks=[span for span in self.chunks.values() if marker.i<span.start<verb.sent.end]
        if not chunks:
            return None,None
        span=min(chunks,key=lambda c:c.start)
        return span.root,marker

    def affiliation(self,actor,partner,evidence,kind='alliance',former=False):
        if not actor or not partner or actor==partner:
            return
        predicate='formerly_allied_with' if former else ('in_relationship_with' if kind=='relationship' else 'allied_with')
        self.add(actor,predicate,partner,evidence,literal=True)
        if former:
            self.unknowns.append('A former alliance is mentioned; it is not treated as a current commitment.')
            return
        role=partner
        self.add(actor,'committed_to',role,evidence,.95,True,'The stated ongoing '+kind+' is represented as an existing commitment; the person or party remains a separate Agent.')
        self.commitments[(actor,partner)]=role
        self.roles.setdefault(actor,set()).add(role)
        self.alliances.setdefault(actor,set()).add(partner)
        if kind=='alliance':
            reverse=actor
            self.add(partner,'committed_to',reverse,evidence,.95,True,'An explicitly stated alliance is symmetric; each partner has an existing alignment with the other.')
            self.commitments[(partner,actor)]=reverse
            self.roles.setdefault(partner,set()).add(reverse)
            self.alliances.setdefault(partner,set()).add(actor)

    def inspect_affiliations(self,sentence):
        for token in sentence:
            lemma=token.lemma_.lower()
            if lemma not in AFFILIATIONS and lemma not in RELATIONSHIPS:
                continue
            if token.dep_ in ('attr','oprd'):
                if self.negated(token.head):
                    self.unknowns.append('The partnership is negated; no current commitment is established.')
                    continue
                subject=self.subject(token.head)
                possessors=[c for c in token.children if c.dep_=='poss' and c.pos_!='PRON']
                prep=self.prep_objects(token,{'of','with'})
                counterpart=possessors or prep
                conjunctions=[c for c in token.head.children if c.dep_ in SUBJECTS]
                if not counterpart and conjunctions:
                    partners=[c for c in conjunctions[0].children if c.dep_=='conj' and c.pos_ in ('NOUN','PROPN')]
                    if partners:
                        counterpart=partners
                if counterpart:
                    other=self.node(self.phrase(counterpart[0]))
                    local=list(self.chunks.get(token.i, [token]))
                    personal=lemma in RELATIONSHIPS and not any(t.lemma_.lower() in {'alliance','coalition','business'} for t in local)
                    self.affiliation(other,subject,sentence.text,'relationship' if personal else 'alliance',any(t.lower_ in ('former','formerly','ex') for t in local))
            if token.dep_=='appos' and token.head.pos_ in ('NOUN','PROPN'):
                named=[c for c in token.children if c.dep_=='compound' and c.pos_=='PROPN']
                if named:
                    self.affiliation(self.node(self.phrase(token.head)),self.node(self.phrase(named[0])),sentence.text,
                                     former=any(t.lower_ in ('former','formerly','ex') for t in token.subtree))
            if token.pos_=='VERB' and lemma in {'ally','partner'} and not self.negated(token):
                counterpart=self.prep_objects(token,{'with','to'})
                if counterpart:
                    self.affiliation(self.subject(token),self.node(self.phrase(counterpart[0])),sentence.text)
            if token.dep_=='dobj' and token.head.lemma_=='have' and lemma in RELATIONSHIPS and not self.negated(token.head):
                actor=self.subject(token.head)
                self.affiliation(actor,self.node(self.phrase(token)),sentence.text,'relationship')

    def project_choice(self,actor,new,old,evidence,verb):
        if actor==new or new==old or (actor,old) not in self.commitments:
            return
        commitment=self.commitments[(actor,old)]
        self.add(actor,'prefers',new,evidence,.9,True,'An explicit instead-of / rather-than choice establishes issue-specific behavioral priority, not a private motive or permanent realignment.',comparison=commitment)

    def inspect_choices(self,sentence):
        for verb in sentence:
            if verb.pos_!='VERB' or verb.lemma_.lower() not in CHOICE_VERBS:
                continue
            passive=[c for c in verb.children if c.dep_=='nsubjpass']
            agents=self.prep_objects(verb,{'by'})
            actor=self.node(self.phrase(agents[0])) if passive and agents else self.subject(verb)
            if not actor or self.uncertain(verb):
                continue
            direct=passive if passive and agents else self.prep_objects(verb,{'with','alongside'})
            if not direct:
                direct=[c for c in verb.children if c.dep_ in ('dobj','obj')]
            if not direct:
                continue
            target=direct[0]
            new=self.node(self.phrase(target))
            negative=self.negated(verb)
            self.add(actor,'votes_with' if verb.lemma_=='vote' else 'supports',new,sentence.text,negated=negative,literal=True)
            old_token,marker=self.contrast(verb)
            if old_token is None:
                self.unknowns.append('An action is described, but no displaced alternative is explicit. Agreement on one issue alone does not establish neglect.')
                continue
            old=self.node(self.phrase(old_token))
            local=list(self.chunks.get(old_token.i,[old_token]))+list(old_token.children)
            described_as_partner=any(t.lemma_.lower() in AFFILIATIONS for t in local)
            former=any(t.lower_ in ('former','formerly','ex') for t in local)
            possessors=[t for t in local if t.dep_=='poss']
            owner=actor
            named_possessors=[t for t in possessors if t.pos_!='PRON']
            if named_possessors:
                owner=self.node(self.phrase(named_possessors[0]))
            if described_as_partner:
                self.affiliation(owner,old,sentence.text,former=former)
            self.add(actor,'chooses_over',new,sentence.text,comparison=old,negated=negative,literal=True)
            if negative:
                self.unknowns.append('The choice is negated; no positive preference or neglect is derived.')
            elif (actor,old) in self.commitments:
                self.project_choice(actor,new,old,sentence.text,verb)
            else:
                self.unknowns.append('The text contrasts alternatives but does not establish that the displaced party is this actor’s current ally or partner.')

    def inspect_commitments(self,sentence):
        for verb in sentence:
            if verb.lemma_ not in {'promise','pledge','commit'} or verb.pos_!='VERB' or self.negated(verb):
                continue
            actor=self.subject(verb)
            objects=self.prep_objects(verb,{'to'})
            complement=next((c for c in verb.children if c.dep_=='xcomp'),None)
            if objects:
                goal=self.phrase(objects[0])
            elif complement is not None:
                members=[t for t in complement.subtree if t.dep_ not in ('aux','punct')]
                goal=' '.join(t.text for t in members)
            else:
                continue
            role=self.node(goal,'Goal')
            self.add(actor,'committed_to',role,sentence.text,literal=True)
            if actor and role:
                self.roles.setdefault(actor,set()).add(role)

    def inspect_attention(self,sentence):
        for verb in sentence:
            if verb.pos_!='VERB' or verb.lemma_ not in {'hang','spend'} or self.negated(verb) or self.uncertain(verb):
                continue
            actor=self.subject(verb)
            with_objects=self.prep_objects(verb,{'with','on'})
            if not actor or not with_objects:
                continue
            personal=with_objects[0].head.lower_=='with'
            target=self.node(self.phrase(with_objects[0]),'Agent' if personal else 'Goal')
            self.add(actor,'spends_time_with' if personal else 'spends_time_on',target,sentence.text,literal=True)
            excess=any(t.lower_=='too' for t in verb.subtree) and any(t.lemma_ in {'much','long','often'} for t in verb.subtree)
            partners=self.alliances.get(actor,set())
            roles=self.roles.get(actor,set())
            if not excess or target in partners or len(roles)!=1:
                self.unknowns.append('Time spent with another person does not alone establish neglect or relative preference.')
                continue
            commitment=next(iter(roles))
            alternative=target
            self.add(actor,'prefers',alternative,sentence.text,.75,True,'Observed attention suggests a relative priority. Attraction and cheating are not inferred.',comparison=commitment)

    def extract(self):
        for sentence in self.doc.sents:
            if len(sentence.text)>1500:
                self.unknowns.append('Long sentence omitted; split the passage for more complete extraction.')
                self.last_subject=None
                continue
            # Pronoun inheritance spans adjacent sentences only and only when the
            # preceding sentence provided an unambiguous main subject.
            self.subject_context[sentence.start]=self.last_subject
            if sentence.text.rstrip().endswith('?'):
                self.unknowns.append('A question is not treated as an asserted event.')
                self.last_subject=None
                continue
            if any(t.lower_ in {'if','whether','might','could','would','imagine','suppose'} for t in sentence):
                self.unknowns.append('Hypothetical or modal statement left unresolved.')
                self.last_subject=None
                continue
            self.inspect_affiliations(sentence)
            self.inspect_commitments(sentence)
            self.inspect_choices(sentence)
            self.inspect_attention(sentence)
            root=sentence.root
            main=self.subject(root)
            self.last_subject=main
        return sanitize_event({'summary':self.doc.text[:1200],'entities':[node.model_dump() for node in self.entities.values()],
            'relations':[edge.model_dump() for edge in self.edges],'unknowns':list(dict.fromkeys(self.unknowns))[:30]},self.doc.text)


@lru_cache(maxsize=128)
def analyze(text, allow_legacy=True):
    started=perf_counter()
    nlp=pipeline()
    load_ms=(perf_counter()-started)*1000
    started=perf_counter()
    doc=nlp(text[:24000])
    extractor=SemanticExtractor(doc)
    event=extractor.extract()
    adapter=False
    # Preserve explicitly supported old input forms, clearly reporting this route.
    # It is never used to turn an alliance choice into a result.
    unsafe_fallback=any(s.text.rstrip().endswith('?') or any(t.lower_ in {'if','whether','might','could','would','imagine','suppose'} for t in s) for s in doc.sents)
    if allow_legacy and not unsafe_fallback and not any(r.relation in ('prefers','contradicts','surprised_by') for r in event.relations):
        from .language_rules import extract_language
        legacy=extract_language(text)
        if any(r.relation in ('prefers','contradicts','surprised_by') for r in legacy.relations):
            # Preserve explicit negatives found by the trained path when the
            # deterministic adapter supplements its positive interpretation.
            negatives=[edge for edge in event.relations if edge.negated]
            if negatives:
                aliases={entity.id:'syntax_'+entity.id for entity in event.entities}
                extra=[entity.model_copy(update={'id':aliases[entity.id]}) for entity in event.entities]
                preserved=[edge.model_copy(update={'source':aliases[edge.source],'target':aliases[edge.target],
                    'comparison':aliases[edge.comparison] if edge.comparison else None}) for edge in negatives]
                legacy=Event(summary=legacy.summary,entities=legacy.entities+extra,
                    relations=(preserved+[edge for edge in legacy.relations if edge.negated]+[edge for edge in legacy.relations if not edge.negated])[:MAX_RELATIONS],unknowns=legacy.unknowns)
            event=normalize_event(legacy)
            adapter=True
    elapsed=(perf_counter()-started)*1000
    debug={'engine':PARSER_VERSION,'model':MODEL,'model_version':nlp.meta['version'],'load_ms':round(load_ms,3),
           'processing_ms':round(elapsed,3),'legacy_adapter_used':adapter,
           'observations':extractor.observations,'derivations':extractor.derivations,
           'tokens':[{'word':t.text,'lemma':t.lemma_,'part_of_speech':t.pos_,'dependency':t.dep_,'head':t.head.text,'index':t.i,'head_index':t.head.i} for t in doc]}
    # Cache serializable data; callers get fresh Pydantic objects, not shared mutable graphs.
    return event.model_dump_json(),debug


def extract_trained(text,allow_legacy=True):
    return Event.model_validate_json(analyze(text[:24000],allow_legacy)[0])


def parse_details(text):
    from copy import deepcopy
    return deepcopy(analyze(text[:24000])[1])
