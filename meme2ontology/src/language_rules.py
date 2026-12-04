"""Small, template-blind language rules for common relational statements.

These rules produce ontology assertions with excerpts and explicit uncertainty.
They never receive meme annotations or calculate a template score.
"""
import re
from .models import Entity, Relation, Event, validate_evidence

PARSER_VERSION = 'language-rules-0.2'
ADVERSE = re.compile(r'\b(outage|crisis|shortfall|loss|failure|backlash|damage|flood(?:ing)?|fire|burning|danger|bankruptcy|negative|adverse|injur(?:y|ies)|collapse|lost|fired|crash(?:ed)?|broken)\b', re.I)
PRONOUNS = {'he', 'she', 'they', 'him', 'her', 'it'}
AUXILIARIES = re.compile(r'\b(?:(?:has|have|had)\s+(?:been\s+)?|(?:is|are|was|were|keeps?|started|began|been)\s+)$', re.I)


def canonical(label):
    return re.sub(r'^(?:the|a|an)\s+', '', label.strip(' \n\"“”')).casefold()


class LanguageExtractor:
    def __init__(self):
        self.entities = {}
        self.relations = []
        self.unknowns = []
        self.last_actor = None
        self.commitments = {}
        self.truncated = False

    def node(self, label, kind):
        label = label.strip(' \n\"“”,;')[:250]
        key = (canonical(label), kind)
        if key not in self.entities:
            if len(self.entities) >= 18:
                self.truncated = True
                return None
            self.entities[key] = Entity(id='e' + str(len(self.entities)+1), label=label, type=kind)
        return self.entities[key].id

    def actor(self, label, inherit=False):
        label = label.strip(' ,')
        if not label or label.casefold() in PRONOUNS:
            return self.last_actor if (inherit or label) else None
        if len(label) > 90 or re.search(r'\b(?:but|while|because|said|says|if|whether|not|never)\b', label, re.I):
            return None
        actor = self.node(label, 'Agent')
        if actor:
            self.last_actor = actor
        return actor

    def add(self, a, predicate, b, evidence, confidence=1., inferred=False, rationale='', comparison=None, negated=False):
        if not a or not b or (predicate == 'prefers' and not comparison):
            return
        if len(self.relations) >= 60:
            self.truncated = True
            return
        self.relations.append(Relation(source=a, relation=predicate, target=b, comparison=comparison,
            evidence=evidence[:1500], confidence=confidence, status='inferred' if inferred else 'stated',
            rationale=rationale, negated=negated))

    def commitment(self, actor, label, evidence, confidence=1., inferred=False):
        target = self.node(label, 'Commitment')
        self.add(actor, 'committed_to', target, evidence, confidence, inferred)
        if actor and target:
            self.commitments[actor] = target
        return target

    def explicit(self, clause):
        pref = re.fullmatch(r'(.+?) prefers (.+?) over (.+)', clause, re.I)
        if pref:
            a, c, b = pref.groups()
            actor = self.actor(a)
            self.add(actor, 'prefers', self.node(c,'Alternative'), clause, comparison=self.node(b,'Commitment'))
            return True
        patterns = [
            (r'(.+?) (?:is|was) (not )?committed to (.+)', 'committed_to', 'Agent', 'Commitment'),
            (r'(.+?) (does not |doesn\x27t |never )?neglects? (.+)', 'neglects', 'Agent', 'Commitment'),
            (r'(.+?) experiences (.+)', 'experiences', 'Agent', 'Event'),
            (r'(.+?) claims (.+)', 'claims', 'Agent', 'Proposition'),
            (r'(.+?) contradicts (.+)', 'contradicts', 'Proposition', 'Event'),
            (r'(.+?) performs (.+)', 'performs', 'Agent', 'Action'),
            (r'(.+?) predictably causes (.+)', 'predictably_causes', 'Action', 'Outcome'),
            (r'(.+?) (does not |doesn\x27t )?causes? (.+)', 'causes', 'Action', 'Outcome'),
            (r'(.+?) (?:is|was|were|are) (not )?(?:surprised|shocked) (?:by|at) (.+)', 'surprised_by', 'Agent', 'Outcome'),
        ]
        for pattern, relation, source_type, target_type in patterns:
            m = re.fullmatch(pattern, clause, re.I)
            if not m:
                continue
            groups = m.groups()
            a, b = groups[0], groups[-1]
            negated = len(groups) == 3 and bool(groups[1])
            if target_type == 'Outcome' and ADVERSE.search(b):
                target_type = 'NegativeOutcome'
            if relation in ('experiences','contradicts') and ADVERSE.search(b):
                target_type = 'NegativeSituation'
            source = self.actor(a) if source_type == 'Agent' else self.node(a,source_type)
            target = self.node(b,target_type)
            self.add(source,relation,target,clause,negated=negated)
            if relation == 'committed_to' and not negated and source and target:
                self.commitments[source] = target
            if relation == 'predictably_causes':
                self.add(source,'causes',target,clause)
            return True
        return False

    def natural(self, clause):
        # Qualifying language should not be turned into an assertion.
        if re.match(r'^(?:if|imagine|suppose|what if|would|could|maybe|perhaps)\b', clause, re.I):
            return False
        relationship = re.fullmatch(r'(.+?) (?:has|have) ((?:(?:a|an|his|her|their) )?(?:girlfriend|boyfriend|partner|wife|husband|fianc[eé]e?))', clause, re.I)
        if relationship:
            a, partner = relationship.groups()
            actor = self.actor(a)
            self.commitment(actor, partner, clause)
            return bool(actor)
        dating = re.fullmatch(r'(.+?) (?:is|are) (?:dating|married to|in a relationship with) (.+)', clause, re.I)
        if dating:
            actor = self.actor(dating[1])
            self.commitment(actor, 'Relationship with '+dating[2], clause)
            return bool(actor)
        promised = re.fullmatch(r'(.+?) (?:promised|pledged|committed) to (.+)', clause, re.I)
        if promised:
            actor = self.actor(re.sub(r'\s+(?:is|was|are|were)$','',promised[1],flags=re.I))
            self.commitment(actor,promised[2],clause)
            return bool(actor)

        # Public reallocation is evidence of relative priority, not private motive.
        shift = re.fullmatch(r'(.+?) (?:is |has |will |plans to |reportedly )?(?:shift(?:s|ed|ing)?|redirect(?:s|ed|ing)?|divert(?:s|ed|ing)?|mov(?:es|ed|ing)|pivot(?:s|ed|ing)?|switch(?:es|ed|ing)?) (?:(?:its|their) )?(?:(?:spending|investment|investments|funding|resources|focus|attention|money|budget) )?from (.+?) (?:to|toward|towards) (.+)', clause, re.I)
        if shift:
            actor = self.actor(shift[1])
            old = self.commitment(actor,shift[2],clause,.85,True)
            new = self.node(shift[3],'Alternative')
            self.add(actor,'prefers',new,clause,.8,True,'Reallocation indicates relative resource priority; it does not establish private motives.',comparison=old)
            self.add(actor,'neglects',old,clause,.7,True,'A reduction in attention is interpreted as deprioritization, not proof of abandonment.')
            return bool(actor)

        # Attention allocation can support an analogy only when excess / displacement
        # is explicit. Ordinary friendship does not imply neglect or romantic interest.
        activity = re.search(r'\b(?:hanging out with|hangs out with|spend(?:s|ing)? (?:(?:too much|more|all|most of (?:his|her|their)|a lot of) )?time (?:with|on)|focus(?:es|ing)? on|prioritiz(?:es|ing)) (.+)', clause, re.I)
        if activity:
            prefix = clause[:activity.start()].strip()
            prefix = AUXILIARIES.sub('',prefix+' ').strip()
            actor = self.actor(prefix,inherit=True)
            alternative = re.sub(r'\s+(?:too much|all the time|constantly|lately|these days)(?:\s+(?:lately|these days))?$', '',activity[1], flags=re.I).strip()
            displacement = bool(re.search(r'\b(?:too much|all (?:his|her|their) time|all the time|rather than|instead of|at the expense of)\b', clause, re.I))
            # Do not interpret an explicit denial of neglect or preference as positive.
            if re.search(r"\b(?:not|never|isn\x27t|hasn\x27t|without neglecting)\b",clause,re.I):
                return False
            action = self.node(activity[0], 'Action')
            self.add(actor,'performs',action,clause)
            old = self.commitments.get(actor)
            old_label = next((e.label for e in self.entities.values() if e.id==old),'')
            same_target = re.sub(r'^(?:his|her|their|my)\s+','',canonical(alternative)) == re.sub(r'^(?:his|her|their|my)\s+','',canonical(old_label))
            if old and displacement and not same_target:
                new = self.node('Time with '+alternative if 'with' in activity[0].lower() else alternative,'Alternative')
                self.add(actor,'neglects',old,clause,.65,True,'The speaker describes excessive attention elsewhere. Reduced attention to the existing commitment is an interpretation, not an established fact.')
                self.add(actor,'prefers',new,clause,.75,True,'Time allocation suggests a relative attention preference. No romantic attraction or cheating is inferred.',comparison=old)
            elif old:
                self.unknowns.append('Spending time elsewhere alone does not establish neglect or a preference over the existing commitment.')
            return bool(actor)

        reassurance = re.fullmatch(r'(.+?) (?:says|said|insists|insisted|claims|claimed) (?:that )?[\"“]?(.+?)[\"”]? (?:despite|amid|even though|while) (.+)',clause,re.I)
        if reassurance and ADVERSE.search(reassurance[3]) and re.fullmatch(r'(?:everything|all|things|it|operations?) (?:is|are) (?:fine|normal|okay|ok)',reassurance[2].strip(' \"“”'),re.I):
            actor = self.actor(reassurance[1])
            claim = self.node(reassurance[2].strip(' \"“”'),'Proposition')
            circumstances = self.node(reassurance[3],'NegativeSituation')
            self.add(actor,'claims',claim,clause)
            self.add(actor,'experiences',circumstances,clause,.85,True,'The contrast connects the speaker to these adverse circumstances; verify the scope in the source.')
            self.add(claim,'contradicts',circumstances,clause,.8,True,'A blanket claim of normalcy conflicts with the described adverse circumstances. No private belief is assumed.')
            return bool(actor)

        causal = re.fullmatch(r'(.+?) (ignored|deleted|disabled|raised|increased|cut|introduced|announced|removed|stopped|refused|skipped|launched|ignored) (.+?)(?:,? (?:causing|which caused|leading to|resulting in)) (.+)',clause,re.I)
        if causal:
            actor = self.actor(causal[1])
            action = self.node(causal[2]+' '+causal[3],'Action')
            outcome = self.node(causal[4],'NegativeOutcome' if ADVERSE.search(causal[4]) else 'Outcome')
            self.add(actor,'performs',action,clause)
            self.add(action,'causes',outcome,clause,.95)
            if re.search(r'\b(?:ignored (?:the )?warnings|despite (?:the )?warnings|predictably|as warned)\b',clause,re.I):
                self.add(action,'predictably_causes',outcome,clause,.8,True,'The causal statement contains a warning / foreseeability cue; its relevance should be checked.')
            else:
                self.unknowns.append('Causation is stated, but foreseeability is not established.')
            return bool(actor)
        return False

    def extract(self,text):
        # Reassurance contrasts need their complete clause; other contrasts can
        # safely inherit the most recent parsed subject within a situation.
        for sentence in re.split(r'[.!?\n]+',text[:24000]):
            sentence = sentence.strip()
            if not sentence:
                continue
            clauses = [sentence] if re.search(r'\b(?:says|said|insists|claimed|claims)\b',sentence,re.I) else re.split(r'\s+(?:but|yet)\s+',sentence,flags=re.I)
            for clause in clauses:
                clause = clause.strip(' ,;')
                if len(clause)>1500:
                    self.unknowns.append('Long sentence omitted; split it into smaller situations.')
                elif not (self.natural(clause) or self.explicit(clause)):
                    self.unknowns.append('Unparsed: '+clause[:180])
                    # An intervening unrecognized subject makes pronouns ambiguous.
                    self.last_actor = None
                if self.truncated:
                    break
            if self.truncated:
                break
        if self.truncated:
            self.unknowns.append('Graph size limit reached. Analyze a shorter passage for complete coverage.')
        return validate_evidence(Event(summary=text[:1200],entities=list(self.entities.values()),relations=self.relations,unknowns=self.unknowns[:30]),text)


def extract_language(text):
    return LanguageExtractor().extract(text)
