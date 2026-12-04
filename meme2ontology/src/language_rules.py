"""Template-blind deterministic extraction; entailments live in the ontology."""
import re
from .models import ONTOLOGY, MAX_ENTITIES, MAX_RELATIONS, Entity, Relation, specific_type, sanitize_event
from .text_utils import canonical_label, split_sentences, evidence_indices

PARSER_VERSION='language-rules-0.5'
ADVERSE=re.compile(r'\b(outages?|crisis|shortfall|loss|failure|backlash|damage|flood(?:ing)?|fire|burning|danger|bankruptcy|negative|adverse|injur(?:y|ies)|collapse|lost|fired|crash(?:ed)?|broken|layoffs?|protests?|recession|scandal|outcry|deficit|breach|walkout|fallout|plunge|lawsuit|strike|blackout|meltdown|turmoil|shortage|downturn)\b',re.I)
PRONOUNS={'he','she','they','him','her','it','the company','the team'}
AUXILIARIES=re.compile(r'\b(?:(?:has|have|had)\s+(?:been\s+)?|(?:is|are|was|were|keeps?|started|began|been)\s+)$',re.I)
NORMALCY=re.compile(r'\b(?:under control|manageable|on track|business as usual|nothing to worry about|not a crisis|stable|normal|fine|okay|ok)\b',re.I)
FORESEEABLE=re.compile(r'\b(?:ignored (?:the |repeated )?warnings|despite (?:the |repeated )?warnings|after being warned|predictably|inevitably|as (?:experts )?warned)\b',re.I)
REACTION=re.compile(r'\b(?:expressed surprise|expressed shock|stunned|shocked|outraged|scrambled|complained(?: after)?)\b',re.I)
CONTRAST_CUE=re.compile(r'\b(?:instead of|rather than|defected from|split from|broke (?:from|with)|abandoned|ditched|prefers?|shifts?|shifted|shifting|redirects?|redirecting|diverts?|diverting|pivots?|pivoting)\b',re.I)
CAUSAL_CUE=re.compile(r'\b(?:causing|triggering|leading to|resulting in|predictably|despite (?:the |repeated )?warnings|after being warned|ignored (?:the |repeated )?warnings)\b',re.I)
CLAIM_CUE=re.compile(r'\b(?:says|said|insists|insisted|claims|claimed)\b',re.I)
NEGATION_CUE=re.compile(r'\b(?:not|never|did not|does not|didn\x27t|doesn\x27t|no evidence)\b',re.I)
DISTILL_SENTENCE_THRESHOLD=6
DISTILL_CHAR_THRESHOLD=1200


def needs_distillation(text,sentences=None):
    sentences=split_sentences(text[:24000]) if sentences is None else sentences
    return len(sentences)>DISTILL_SENTENCE_THRESHOLD or len(text)>DISTILL_CHAR_THRESHOLD


def distill_focal_events(text,max_sentences=10):
    """Template-blind Stage 1 condensation for long articles, keeping original [S#] indices."""
    sentences=split_sentences(text[:24000])
    if not sentences:
        return {'distilled':False,'total_sentences':0,'selected_indices':[],'focal_sentences':[],'summary_text':''}
    if not needs_distillation(text,sentences):
        focal=[{'index':i,'text':s,'cues':['short_input']} for i,s in enumerate(sentences,1)]
        return {'distilled':False,'total_sentences':len(sentences),'selected_indices':list(range(1,len(sentences)+1)),
                'focal_sentences':focal,'summary_text':'\n'.join('[S'+str(f['index'])+'] '+f['text'] for f in focal)}
    scored=[]
    for idx,sentence in enumerate(sentences,1):
        cues=[]
        score=0
        if idx<=2:
            cues.append('lead');score+=3 if idx==1 else 2
        if CONTRAST_CUE.search(sentence):cues.append('contrast');score+=4
        if CAUSAL_CUE.search(sentence) or FORESEEABLE.search(sentence):cues.append('causal');score+=4
        if REACTION.search(sentence):cues.append('reaction');score+=3
        if CLAIM_CUE.search(sentence) and (NORMALCY.search(sentence) or ADVERSE.search(sentence)):cues.append('claim_tension');score+=4
        elif ADVERSE.search(sentence):cues.append('adverse');score+=2
        if NEGATION_CUE.search(sentence) and score>0:cues.append('negation');score+=1
        if re.search(r'\b(?:committed|promised|pledged|neglects?|rejects?|prefers?|allied|partner)\b',sentence,re.I):cues.append('relation');score+=3
        scored.append((score,idx,sentence,cues))
    # Keep lead sentences plus highest-salience conflict/factual sentences, preserving document order.
    salient=[row for row in scored if row[0]>0]
    salient.sort(key=lambda row:(-row[0],row[1]))
    chosen=sorted(salient[:max_sentences],key=lambda row:row[1])
    if not chosen:
        chosen=scored[:min(max_sentences,len(scored))]
    focal=[{'index':idx,'text':s,'cues':cues or ['lead']} for _,idx,s,cues in chosen]
    return {'distilled':True,'total_sentences':len(sentences),'selected_indices':[f['index'] for f in focal],
            'focal_sentences':focal,'summary_text':'\n'.join('[S'+str(f['index'])+'] '+f['text'] for f in focal)}


def canonical(label):return canonical_label(label)


class LanguageExtractor:
    def __init__(self):
        self.entities={};self.relations=[];self.unknowns=[]
        self.last_actor=None;self.commitments={};self.action_owners={};self.outcomes={}
        self.truncated=False;self.sentences=[]

    def node(self,label,kind='Entity'):
        label=label.strip(' \n\"“”,;')[:250];key=canonical(label)
        if not key:return None
        if key in self.entities:
            upgraded=specific_type(self.entities[key].type,kind)
            if upgraded:self.entities[key].type=upgraded
            return self.entities[key].id
        if len(self.entities)>=MAX_ENTITIES:self.truncated=True;return None
        self.entities[key]=Entity(id='e'+str(len(self.entities)+1),label=label,type=kind)
        return self.entities[key].id

    def actor(self,label,inherit=False):
        label=label.strip(' ,')
        label=re.sub(r'^(?:(?:this|last|next)\s+\w+|today|yesterday|meanwhile|however|later|earlier|recently|on\s+\w+|in\s+\w+(?:\s+\d{4})?)\s*,\s*','',label,flags=re.I)
        if not label:return self.last_actor if inherit else None
        if label.casefold() in {'he','she','they','him','her','it'}:return self.last_actor
        if len(label)>90 or re.search(r'\b(?:but|while|because|said|says|if|whether|not|never|might|could|would)\b',label,re.I):return None
        actor=self.node(label,'Agent')
        if actor:self.last_actor=actor
        return actor

    def add(self,a,predicate,b,evidence,confidence=1.,inferred=False,rationale='',comparison=None,negated=False):
        if not a or not b or (ONTOLOGY['relations'][predicate].get('requires_comparison') and (not comparison or comparison==b)):return
        if len(self.relations)>=MAX_RELATIONS:self.truncated=True;return
        edge=Relation(source=a,relation=predicate,target=b,comparison=comparison,evidence=evidence,
            evidence_sentences=evidence_indices(evidence,self.sentences),confidence=confidence,
            status='inferred' if inferred else 'stated',rationale=rationale,negated=negated)
        self.relations.append(edge)
        if not negated:
            if predicate=='performs':self.action_owners[b]=a
            if predicate in ('causes','predictably_causes') and a in self.action_owners:
                self.outcomes[self.action_owners[a]]=(b,evidence)

    def commitment(self,actor,label,evidence,confidence=1.,inferred=False):
        target=self.node(label)
        self.add(actor,'committed_to',target,evidence,confidence,inferred,
                 'Prior allocation or relationship is interpreted as an existing commitment.' if inferred else '')
        if actor and target:self.commitments[actor]=target
        return target

    def explicit(self,clause):
        preference=re.fullmatch(r'(.+?) (does not |did not |doesn\x27t |didn\x27t |never )?prefers? (.+?) over (.+)',clause,re.I)
        if preference:
            actor,negative,new,old=preference.groups()
            self.add(self.actor(actor),'prefers',self.node(new),clause,comparison=self.node(old),negated=bool(negative))
            return True
        patterns=[
            (r'(.+?) (?:is|was) (not )?committed to (.+)','committed_to'),
            (r'(.+?) (does not |did not |doesn\x27t |didn\x27t |never )?neglects? (.+)','neglects'),
            (r'(.+?) (?:is|was|were|are) (not )?surprised (?:by|at) (.+)','surprised_by'),
            (r'(.+?) (does not |did not |doesn\x27t |didn\x27t )?predictably causes (.+)','predictably_causes'),
            (r'(.+?) (does not |did not |doesn\x27t |didn\x27t )?causes? (.+)','causes'),
        ]
        represented={predicate for _,predicate in patterns}|{'prefers','chooses_over'}
        for predicate,spec in ONTOLOGY['relations'].items():
            if predicate in represented or spec.get('requires_comparison'):continue
            phrase=re.escape(predicate.replace('_',' '))
            patterns.append((r'(.+?) (does not |did not |doesn\x27t |didn\x27t |never )?'+phrase+r' (.+)',predicate))
        for pattern,predicate in patterns:
            match=re.fullmatch(pattern,clause,re.I)
            if not match:continue
            a,negative,b=match.groups();spec=ONTOLOGY['relations'][predicate]
            source_kind=spec['source'][0];target_kind=spec['target'][0]
            if predicate in ('causes','predictably_causes') and ADVERSE.search(b):target_kind='NegativeOutcome'
            elif predicate=='surprised_by' and ADVERSE.search(b):target_kind='NegativeOutcome'
            elif predicate in ('experiences','contradicts') and ADVERSE.search(b):target_kind='NegativeSituation'
            actor=self.actor(a) if source_kind=='Agent' else self.node(a,source_kind)
            target=self.node(b,target_kind)
            self.add(actor,predicate,target,clause,negated=bool(negative))
            if predicate=='committed_to' and not negative and actor:self.commitments[actor]=target
            return True
        return False

    def contrast(self,clause):
        # General behavior and contrast syntax, never party/template-specific.
        pattern=r'(.+?) (?:is |was |has |had |will |has been )?(?:votes?|voted|voting|sides?|sided|siding|aligns?|aligned|aligning|backs?|backed|backing|goes|went|going|chooses?|chose|choosing|picks?|picked|picking) (?:with |for )?(.+?) (?:instead of|rather than|over) (.+)'
        match=re.fullmatch(pattern,clause,re.I)
        defection=re.fullmatch(r'(.+?) (?:defected from|split from|broke (?:from|with)|abandoned|ditched) (.+?) (?:to (?:back|join|support)|to|for) (.+)',clause,re.I)
        if match:a,new,old=match.groups()
        elif defection:a,old,new=defection.groups()
        else:return False
        if re.search(r'\b(?:not|never|didn\x27t|doesn\x27t)\b',a,re.I):return False
        a=re.sub(r'^(?:the situation of|situation of)\s+','',a,flags=re.I)
        actor=self.actor(a)
        if not actor:return False
        # Issue qualifiers belong to the action, not either entity's identity.
        new=re.split(r'\s+(?:for|on|regarding)\s+',new,maxsplit=1,flags=re.I)[0]
        old=re.split(r'\s+(?:for|on|regarding|over)\s+',old,maxsplit=1,flags=re.I)[0]
        old=re.split(r'\s+(?:whom|who|which)\s+',old,maxsplit=1,flags=re.I)[0]
        owner=re.match(r"(.+?)(?:'s|’s)\s+(?:alliance |coalition )?(?:ally|partner)s?\s+(.+)",old,re.I)
        former=bool(re.search(r'\b(?:former|ex|previous)\b',old,re.I))
        if owner:
            owner_label,old=owner.groups()
            owned_elsewhere=canonical(owner_label)!=canonical(a)
        else:owned_elsewhere=False
        old=re.sub(r'^(?:(?:its|his|her|their|the|a|an)\s+)*(?:(?:former|longtime|existing|alliance|coalition)\s+)*(?:ally|partner)s?\s*,?\s*','',old,flags=re.I).strip(' ,')
        target=self.node(new);prior=self.node(old)
        self.add(actor,'prefers',target,clause,.9,comparison=prior)
        if not former and not owned_elsewhere:
            confidence=.95 if defection else .75
            self.add(actor,'committed_to',prior,clause,confidence,True,
                'A defection explicitly identifies the prior affiliation.' if defection else 'Contrastive phrasing ("instead of" / "rather than") presupposes prior alignment or expected choice.')
            self.commitments[actor]=prior
        else:self.unknowns.append('A former or differently owned affiliation does not establish a current commitment for this actor.')
        return True

    def causal(self,clause):
        match=re.fullmatch(r'(?:(?:despite (?:repeated )?warnings|after being warned|as experts warned),?\s+)?(.+?) (ignored|deleted|disabled|raised|increased|cut|introduced|announced|removed|stopped|refused|skipped|launched) (.+?)(?:,? (?:causing|triggering|which caused|leading to|resulting in)) (.+)',clause,re.I)
        if not match:return False
        a,verb,action,outcome=match.groups();actor=self.actor(a)
        if not actor:return False
        action_id=self.node(verb+' '+action,'Action')
        outcome_id=self.node(outcome,'NegativeOutcome' if ADVERSE.search(outcome) else 'Outcome')
        self.add(actor,'performs',action_id,clause)
        self.add(action_id,'causes',outcome_id,clause,.95)
        if FORESEEABLE.search(clause):
            self.add(action_id,'predictably_causes',outcome_id,clause,.8,True,'Warning or predictability language makes foreseeability a supported interpretation; it is not inferred from chronology alone.')
        else:self.unknowns.append('Causation is stated, but foreseeability is not established.')
        self.outcomes[actor]=(outcome_id,clause)
        return True

    def reaction(self,clause):
        cue=REACTION.search(clause)
        if cue is None:return False
        prefix=AUXILIARIES.sub('',clause[:cue.start()].strip()+' ').strip()
        actor=self.actor(prefix,inherit=True)
        if actor is None:return False
        remainder=clause[cue.end():].strip(' ,')
        if re.match(r'^(?:by|at|about|over|after)\s+',remainder,re.I):
            label=re.sub(r'^(?:by|at|about|over|after)\s+','',remainder,flags=re.I)
            outcome=self.node(label,'NegativeOutcome' if ADVERSE.search(label) else 'Outcome')
            evidence=clause
        elif actor in self.outcomes:
            outcome,previous=self.outcomes[actor]
            evidence=previous+' ... '+clause
        else:
            self.unknowns.append('A reaction is described but its outcome is unresolved.');return True
        self.add(actor,'surprised_by',outcome,evidence,.8,True,'An indirect reaction cue suggests surprise. It does not establish an expectation with certainty.')
        return True

    def natural(self,clause):
        if self.contrast(clause) or self.causal(clause):return True
        relationship=re.fullmatch(r'(.+?) (?:has|have) ((?:(?:a|an|his|her|their) )?(?:girlfriend|boyfriend|partner|wife|husband|fianc[eé]e?))',clause,re.I)
        dating=re.fullmatch(r'(.+?) (?:is|are) (?:dating|married to|in a relationship with) (.+)',clause,re.I)
        if relationship or dating:
            a,b=(relationship or dating).groups();actor=self.actor(a);target=self.node(b,'Agent')
            self.add(actor,'in_relationship_with',target,clause)
            self.commitment(actor,b,clause)
            return bool(actor)
        promise=re.fullmatch(r'(.+?) (?:promised|pledged|committed) to (.+)',clause,re.I)
        if promise:
            a=re.sub(r'\s+(?:is|was|are|were)$','',promise[1],flags=re.I)
            actor=self.actor(a);self.commitment(actor,promise[2],clause);return bool(actor)
        shift=re.fullmatch(r'(.+?) (?:is |has |will |plans to |reportedly )?(?:shift(?:s|ed|ing)?|redirect(?:s|ed|ing)?|divert(?:s|ed|ing)?|mov(?:es|ed|ing)|pivot(?:s|ed|ing)?|switch(?:es|ed|ing)?) (?:(?:its|their) )?(?:(?:spending|investment|investments|funding|resources|focus|attention|money|budget) )?from (.+?) (?:to|toward|towards) (.+)',clause,re.I)
        if shift:
            actor=self.actor(shift[1]);old=self.commitment(actor,shift[2],clause,.85,True)
            self.add(actor,'prefers',self.node(shift[3]),clause,.8,True,'Resource reallocation suggests relative priority, not private motives.',comparison=old)
            return bool(actor)
        reassurance=re.fullmatch(r'(.+?) (?:says|said|insists|insisted|claims|claimed) (?:that )?[\"“]?(.+?)[\"”]? (?:despite|amid|even though|while) (.+)',clause,re.I)
        if reassurance and ADVERSE.search(reassurance[3]) and NORMALCY.search(reassurance[2]) and not re.search(r"\b(?:not|isn't|aren't|wasn't)\s+(?:fine|stable|normal|okay|ok|manageable|under control|on track)\b",reassurance[2],re.I):
            actor=self.actor(reassurance[1]);claim=self.node(reassurance[2].strip(' \"“”'),'Proposition')
            situation=self.node(reassurance[3],'NegativeSituation')
            self.add(actor,'claims',claim,clause)
            self.add(claim,'contradicts',situation,clause,.8,True,'A minimizing normalcy claim is in tension with the described adverse circumstances. This is pragmatic interpretation, not proof of deception or denial.')
            return bool(actor)
        activity=re.search(r'\b(?:hanging out with|hangs out with|spend(?:s|ing)? (?:(?:too much|more|all|most of (?:his|her|their)|a lot of) )?time (?:with|on)|focus(?:es|ing)? on|prioritiz(?:es|ing)) (.+)',clause,re.I)
        if activity:
            prefix=AUXILIARIES.sub('',clause[:activity.start()].strip()+' ').strip()
            if re.search(r"\b(?:not|never|isn't|hasn't|without neglecting)\b",clause,re.I):return False
            actor=self.actor(prefix,inherit=True)
            alternative=re.sub(r'\s+(?:too much|all the time|constantly|lately|these days)(?:\s+(?:lately|these days))?$','',activity[1],flags=re.I).strip()
            old=self.commitments.get(actor)
            old_label=next((node.label for node in self.entities.values() if node.id==old),'')
            equal=lambda value:re.sub(r'^(?:his|her|their|my)\s+','',canonical(value))
            self.add(actor,'performs',self.node(activity[0],'Action'),clause)
            excessive=bool(re.search(r'\b(?:too much|all (?:his|her|their) time|all the time|rather than|instead of|at the expense of)\b',clause,re.I))
            if old and excessive and equal(old_label)!=equal(alternative):
                self.add(actor,'prefers',self.node(alternative,'Agent' if 'with' in activity[0].lower() else 'Entity'),clause,.75,True,'Excessive attention elsewhere suggests a relative priority; attraction or cheating is not inferred.',comparison=old)
            elif old:self.unknowns.append('Time spent elsewhere alone does not establish neglect or preference.')
            return bool(actor)
        return self.reaction(clause)

    def extract(self,text,distill=True):
        self.sentences=split_sentences(text[:24000])
        active_sentences=self.sentences
        if distill and needs_distillation(text[:24000],self.sentences):
            condensation=distill_focal_events(text[:24000])
            if condensation['distilled']:
                active_sentences=[item['text'] for item in condensation['focal_sentences']]
        for sentence in active_sentences:
            if sentence.endswith('?') or re.search(r'\b(?:if|imagine|suppose|might|could|would|maybe|perhaps)\b',sentence,re.I):
                self.unknowns.append('Hypothetical or interrogative statement left unresolved.');self.last_actor=None;continue
            sentence=sentence.rstrip('.!?')
            # Keep only reassuring claims with their adverse contrast intact.
            intact=bool(re.search(r'\b(?:says|said|insists|insisted|claims|claimed)\b.+\b(?:despite|amid|while|even though)\b',sentence,re.I))
            clauses=[sentence] if intact else re.split(r'\s+(?:but|yet)\s+',sentence,flags=re.I)
            for whole in clauses:
                # Separate reaction tails so the causal outcome is not a sentence
                # containing the reaction itself. All fragments remain verbatim.
                fragments=re.split(r'\s+(?:and|then)\s+(?=(?:(?:was|were|is|are)\s+)?(?:expressed surprise|expressed shock|stunned|shocked|outraged|scrambled|complained))',whole,flags=re.I)
                for clause in fragments:
                    clause=clause.strip(' ,;')
                    if len(clause)>1500:self.unknowns.append('Long clause omitted; split the passage.')
                    elif not (self.natural(clause) or self.explicit(clause)):
                        self.unknowns.append('Unparsed: '+clause[:180])
                        # Preserve context through short parentheticals; switch only
                        # when an unrecognized clause introduces a clear subject.
                        new=re.match(r'^([A-Z][\w-]*)\s+(?:arrived|left|went|returned|said|began|stopped)\b',clause)
                        if new:self.last_actor=self.node(new[1],'Agent')
                    if self.truncated:break
                if self.truncated:break
            if self.truncated:break
        if self.truncated:self.unknowns.append('Graph size limit reached. Analyze a shorter passage.')
        return sanitize_event({'summary':text[:1200],'entities':[node.model_dump() for node in self.entities.values()],
            'relations':[edge.model_dump() for edge in self.relations],'unknowns':self.unknowns[:30]},text,self.sentences)


def extract_language(text,distill=True):return LanguageExtractor().extract(text,distill=distill)
