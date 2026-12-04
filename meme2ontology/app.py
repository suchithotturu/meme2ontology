"""Run from any directory: streamlit run /path/to/meme2ontology/app.py."""
import hashlib
import html
import json
from pathlib import Path
import streamlit as st
from src.models import ROOT, ONTOLOGY, Event, validate_evidence
from src.graph_matcher import templates, rank
from src.ontology_extractor import available_models, extract_event, backend_version, extractor_options, distill_focal_events, TRAINED_BACKEND, LEGACY_BACKEND
from src.inference import normalize_event, expand_entailments
from src.semantic_parser import PARSER_VERSION, parser_status, parse_details
from src.news_retrieval import search_news_with_report, REGION_PRESETS
from src.image_renderer import render, captions_for
from src.evaluation import save_run

st.set_page_config(page_title='Meme2Ontology · Local Lab', page_icon='🧬', layout='wide')
st.markdown('''<style>
.stApp {background: #0d1424;} [data-testid="stSidebar"] {background:#131d32;}
.block-container {padding-top:2.4rem; max-width:1440px;}
h1 {letter-spacing:-.055em;} h2,h3 {letter-spacing:-.025em;}
.eyebrow {color:#a6a5ff;font-size:14px;font-weight:700;letter-spacing:.13em;}
.lede {font-size:18px;color:#b9c5db;max-width:850px;line-height:1.6;}
.notice {border:1px solid #34415c;border-radius:12px;padding:16px 20px;background:#151f34;margin:14px 0;}
div[data-testid="stMetric"] {background:#172238;padding:18px;border:1px solid #30405e;border-radius:12px;}
.stButton>button[kind="primary"] {background:#6862f3;border-color:#6862f3;}
</style>''', unsafe_allow_html=True)
st.markdown('<div class="eyebrow">LOCAL RESEARCH LAB / V0.5</div>', unsafe_allow_html=True)
st.title('Same structure. Different story.')
st.markdown('<p class="lede">Can a news event fit a meme because of how its relationships work? Map the event, compare templates, and inspect every connection.</p>', unsafe_allow_html=True)

library = templates()
by_id = {t['id']: t for t in library}
examples = json.loads((ROOT/'data/news_examples.json').read_text())
manual_examples = json.loads((ROOT/'data/manual_examples.json').read_text())


@st.cache_data(ttl=20, show_spinner=False)
def model_list():
    return available_models()


with st.sidebar:
    st.markdown('### Match settings')
    threshold = st.slider('Minimum score', .0, 1., .70, .05)
    inferred = st.toggle('Include inferred relationships', value=True,
                         help='Interpretations contribute at their confidence weight. Switch off to require stated evidence.')
    penalty = st.slider('Contradiction penalty', .5, 2., 1., .25)
    st.caption('Every essential relationship must also be present. A high partial score alone cannot select a meme.')
    st.divider()
    st.markdown('### Extraction backend')
    models = model_list()
    backend = st.selectbox('Backend', extractor_options() + models, key='extraction_backend_v3')
    if not models:
        st.caption('A pretrained English model reads sentence structure locally. Ontology mapping separates observed relationships from interpretations. No local LLM server is needed.')
    else:
        st.caption('Ollama sees the source and ontology only. Template annotations never enter its extraction prompt.')
    if st.button('Refresh local models'):
        model_list.clear()
        st.rerun()
    st.divider()
    st.markdown('**'+str(len(library))+' templates. Shared ontology inference.**')
    st.caption('Scores measure structural fit, not truth, humor, or validated research performance.')


def config():
    return {'threshold':threshold, 'allow_inferred':inferred, 'contradiction_penalty':penalty,
            'required_edge_gate':True}


def get_event(article):
    key = 'graph_' + article['id']
    previous = st.session_state.get('extractor_'+article['id'])
    stale = previous not in (None, 'manual graph editor', 'curated graph', backend_version(backend))
    if key not in st.session_state or stale:
        seeded = article.get('event') if article.get('kind')=='curated historical news' and not stale else None
        st.session_state[key] = seeded if seeded and seeded.get('relations') else extract_event(source_text(article), backend).model_dump()
        st.session_state['extractor_'+article['id']] = 'curated graph' if seeded else backend_version(backend)
    event=normalize_event(Event.model_validate(st.session_state[key]))
    return expand_entailments(event) if inferred else event


def source_text(article):
    if article.get('kind') != 'live':
        return article.get('text') or article['title'] + '. ' + article.get('summary','')
    # Keep headlines and summaries: they often state relationships omitted from
    # accessible body text. Deduplicate identical chunks, preserving provenance.
    return '\n'.join(dict.fromkeys(part.strip() for part in [article.get('title',''),article.get('summary',''),article.get('text','')] if part.strip()))


def dot_graph(event, selected=None):
    def quote(value):
        return json.dumps(value, ensure_ascii=False)
    colors = {'stated':'#8bd7cb','inferred':'#c2a1ff'}
    dot = ['digraph G { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#1d2b46", color="#6e83aa", fontcolor="white", fontname="Arial"]; edge [fontname="Arial", fontsize=11, color="#8bd7cb", fontcolor="#cfdaeb"];']
    for e in event.entities:
        dot.append(quote(e.id) + ' [label=' + quote(e.label + '\n' + e.type) + '];')
    for r in event.relations:
        if not inferred and r.status == 'inferred' and not r.negated:
            continue
        label = ('NOT ' if r.negated else '') + r.relation + ' · ' + str(round(r.confidence,2))
        if r.comparison:
            label += ' over ' + r.comparison
        dot.append(quote(r.source) + ' -> ' + quote(r.target) + ' [label=' + quote(label) +
                   ', color=' + quote('#ff9aa9' if r.negated else colors[r.status]) +
                   ', style=' + quote('dashed' if r.status=='inferred' else 'solid') + '];')
    dot.append('}')
    st.graphviz_chart('\n'.join(dot), use_container_width=True)


def graph_editor(article, event):
    aid = article['id']
    with st.expander('Edit the event graph', expanded=not bool(event.relations)):
        st.write('Add only relationships supported by this source. Use an exact evidence snippet; mark interpretations as inferred.')
        st.caption('The editor uses the shared ontology. It does not prefill relationships from a selected meme.')
        with st.form('editor_' + aid):
            summary = st.text_area('Event summary', event.summary, key='summary_'+aid, max_chars=1200)
            st.markdown('**Entities**')
            node_rows = [e.model_dump() for e in event.entities] or [{'id':'e1','label':'','type':'Agent'}]
            nodes = st.data_editor(node_rows, num_rows='dynamic', use_container_width=True, key='nodes_'+aid,
                                   column_config={'type':st.column_config.SelectboxColumn(options=list(ONTOLOGY['types']))})
            st.markdown('**Directed relationships**')
            edge_rows = [r.model_dump() for r in event.relations] or [{'source':'e1','relation':'performs','target':'',
                'comparison':None,'confidence':1.0,'status':'stated','negated':False,'evidence':'','rationale':''}]
            edges = st.data_editor(edge_rows, num_rows='dynamic', use_container_width=True, key='edges_'+aid,
                column_config={'relation':st.column_config.SelectboxColumn(options=list(ONTOLOGY['relations'])),
                               'status':st.column_config.SelectboxColumn(options=['stated','inferred']),
                               'confidence':st.column_config.NumberColumn(min_value=0., max_value=1., step=.05)})
            if st.form_submit_button('Validate graph and update matches', type='primary'):
                try:
                    node_data = [n for n in nodes if n.get('label')]
                    edge_data = []
                    for row in edges:
                        if row.get('source') and row.get('target') and row.get('evidence'):
                            row = dict(row)
                            if not row.get('comparison'):
                                row['comparison'] = None
                            edge_data.append(row)
                    updated = Event(summary=summary, entities=node_data, relations=edge_data, unknowns=event.unknowns)
                    validate_evidence(updated, source_text(article))
                    st.session_state['graph_'+aid] = updated.model_dump()
                    st.session_state['extractor_'+aid] = 'manual graph editor'
                    st.rerun()
                except (ValueError, TypeError) as exc:
                    st.error('Graph not saved: ' + str(exc))
        with st.expander('Advanced: replace with validated JSON'):
            raw = st.text_area('Event JSON', json.dumps(event.model_dump(), indent=2), height=260, key='raw_'+aid)
            if st.button('Apply event JSON', key='apply_'+aid):
                try:
                    updated = validate_evidence(Event.model_validate_json(raw), source_text(article))
                    st.session_state['graph_'+aid] = updated.model_dump()
                    st.session_state['extractor_'+aid] = 'manual graph editor'
                    for key in ['nodes_'+aid, 'edges_'+aid, 'summary_'+aid]:
                        st.session_state.pop(key, None)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))


def inspect(article):
    aid = article['id']
    raw_source = source_text(article)
    event = get_event(article)
    results, selected = rank(event, library, threshold, inferred, penalty)
    st.markdown('### ' + article['title'])
    st.caption(str(article.get('source','Manual input')) + ' · ' + article.get('published','') + ' · ' + article.get('kind','manual'))
    if article.get('url'):
        st.link_button('Read source', article['url'])
    st.markdown('#### 1. Source & Distilled Facts')
    with st.expander('Source text and provenance', expanded=False):
        st.write(raw_source)
        status_line = article.get('text_status','Pasted by user')
        if article.get('url_decoded'):
            status_line += ' · Google News URL decoded to publisher'
        st.caption(status_line)
        if article.get('annotation_note'):
            st.info(article['annotation_note'])
    distillation = distill_focal_events(raw_source)
    if distillation['distilled']:
        with st.expander('Stage 1 focal-event distillation (' + str(len(distillation['focal_sentences'])) + '/' + str(distillation['total_sentences']) + ' sentences)', expanded=False):
            st.caption('Long articles are condensed to lead and core-conflict sentences with original [S#] citations before grounding.')
            st.dataframe([{'Sentence': 'S' + str(item['index']), 'Cues': ', '.join(item['cues']), 'Text': item['text']} for item in distillation['focal_sentences']], hide_index=True, use_container_width=True)
    actual_backend=st.session_state.get('extractor_'+aid,'Unknown')
    st.caption('Extraction: '+actual_backend)
    parser_debug=None
    if actual_backend==PARSER_VERSION:
        parser_debug=parse_details(raw_source)
        with st.expander('What the parser understood', expanded=bool(parser_debug['observations'])):
            st.caption('Observed statements come from the supplied text. This view does not independently verify news claims.')
            st.dataframe([{k:v for k,v in row.items() if k!='evidence'} for row in parser_debug['observations']],hide_index=True,use_container_width=True)
            st.caption('Trained syntax model: '+parser_debug['model']+' '+parser_debug['model_version']+' · '+str(parser_debug['processing_ms'])+' ms processing. Repeated inputs are cached.')
            if parser_debug['legacy_adapter_used']:
                st.caption('An explicit legacy mapping adapter supplied the event graph for this input. The trained token analysis is available below.')
            with st.expander('Syntax and derivation details'):
                st.json(parser_debug)
    if st.button('Extract this source with ' + backend, key='extract_'+aid):
        try:
            with st.spinner('Extracting an event using only the shared ontology…'):
                updated = extract_event(raw_source, backend)
                st.session_state['graph_'+aid] = updated.model_dump()
                st.session_state['extractor_'+aid] = backend_version(backend)
                for key in ['nodes_'+aid, 'edges_'+aid, 'summary_'+aid, 'raw_'+aid]:
                    st.session_state.pop(key, None)
            st.rerun()
        except Exception as exc:
            st.error('Extraction failed; previous graph retained. ' + str(exc))
    st.markdown('#### 3. Meme Analogy Match')
    st.caption('Structural analogy mapping is kept separate from reported facts and ontology inferences.')
    columns = st.columns(min(3,len(library)))
    for index,template in enumerate(library):
        col=columns[index % len(columns)]
        result = next(r for r in results if r['template_id']==template['id'])
        with col:
            st.metric(template['name'], '{:.0%}'.format(result['score']))
            st.caption(str(result['required_found']) + '/' + str(result['required_total']) + ' essential relationships present')
    if selected:
        st.success('Selected: ' + selected['name'] + ' · ' + '{:.1%}'.format(selected['score']))
        interpreted = sum(d.get('positive_evidence',{}).get('status') == 'inferred' for d in selected['details'] if d.get('positive_evidence'))
        if interpreted:
            st.info(str(interpreted)+' matching relationships are interpretations. Inspect their evidence below, or disable inferred relationships to see the stated-facts-only result.')
    else:
        st.warning('No suitable meme found. Inspect the partial scores or add evidence in the graph editor.')
    if not event.relations:
        st.info('I could not establish a supported relationship in this passage. Include who acted, what they did, and any existing relationship or expectation. You can also edit the graph below.')
    left, right = st.columns([1.05, 1])
    with left:
        st.markdown('#### 2. Stated vs. Inferred Ontology Graph')
        st.write(event.summary)
        if event.entities:
            dot_graph(event)
            st.caption('Solid: stated · dashed: inferred · red: explicitly negated. Preference labels include the comparison entity ID.')
        if event.relations:
            entity_labels = {e.id: e.label for e in event.entities}
            visible_edges = [r for r in event.relations if inferred or r.status == 'stated' or r.negated]
            if visible_edges:
                with st.expander('Stated vs. inferred edges with evidence & rationale (' + str(len(visible_edges)) + ')', expanded=False):
                    st.dataframe([
                        {
                            'Layer': 'Negated' if r.negated else r.status.title(),
                            'Relation': entity_labels.get(r.source, r.source) + ' ' + ('NOT ' if r.negated else '') + r.relation + ' ' + entity_labels.get(r.target, r.target) + (' (over ' + entity_labels.get(r.comparison, r.comparison) + ')' if r.comparison else ''),
                            'Confidence': round(r.confidence, 4),
                            'Sentences': ', '.join('S' + str(i) for i in r.evidence_sentences) if r.evidence_sentences else '—',
                            'Evidence': r.evidence[:160],
                            'Rationale': r.rationale or '—',
                        }
                        for r in visible_edges
                    ], hide_index=True, use_container_width=True)
        if event.unknowns:
            st.caption('Unknown / unparsed: ' + ' · '.join(event.unknowns))
        inspect_id = st.selectbox('Inspect a template’s reasoning', [r['template_id'] for r in results],
                                 format_func=lambda i:by_id[i]['name'], key='reason_'+aid)
        result = next(r for r in results if r['template_id']==inspect_id)
        labels = {e.id:e.label for e in event.entities}
        st.dataframe([{'Role':k + ' · ' + by_id[inspect_id]['roles'][k]['description'],
                       'Event entity':labels.get(v,'Unassigned')} for k,v in result['mapping'].items()], hide_index=True, use_container_width=True)
        for detail in result['details']:
            expr = detail['source'] + ' ' + detail['relation'] + ' ' + detail['target']
            if detail.get('comparison'):
                expr += ' over ' + detail['comparison']
            icon = {'matched':'✓','missing':'○','contradictory':'×'}[detail['state']]
            with st.expander(icon + ' ' + expr + ' · ' + detail['state'] + ' · weight ' + str(detail['weight'])):
                evidence = detail['evidence']
                if evidence:
                    st.write(evidence['evidence'])
                    st.caption(evidence['status'] + ' · confidence ' + str(evidence['confidence']))
                    if evidence.get('negated'):
                        st.caption('This evidence explicitly negates the required relationship.')
                    if detail.get('positive_evidence') and detail.get('negative_evidence'):
                        st.write('Conflicting positive evidence: ' + detail['positive_evidence']['evidence'])
                        st.caption('Both confidence-weighted contributions enter the score; the essential-edge contradiction prevents selection.')
                    if evidence.get('rationale'):
                        st.write(evidence['rationale'])
                else:
                    st.caption('No supported edge under this consistent role assignment. Missing is not a contradiction.')
    with right:
        st.markdown('#### Meme preview')
        if selected:
            template = by_id[selected['template_id']]
            st.caption('Captions use mapped entity labels. Edit them below before downloading.')
            signature = hashlib.sha256(json.dumps(selected['mapping'], sort_keys=True).encode() + event.model_dump_json().encode()).hexdigest()[:10]
            caption_key = aid+'_'+template['id']+'_'+signature
            default = captions_for(event, selected)
            captions = {role:st.text_input(role+' · '+template['roles'][role]['description'], value=value,
                        key='caption_'+caption_key+role, max_chars=220) for role,value in default.items()}
            upload = st.file_uploader('Use your own template image (optional)', type=['png','jpg','jpeg'], key='upload_'+aid)
            try:
                image = render(template, captions, upload.getvalue() if upload else None)
                st.image(image, use_container_width=True)
                st.download_button('Download meme PNG', image, file_name=template['id']+'.png', mime='image/png', key='png_'+aid)
            except Exception as exc:
                st.error('Image could not be rendered: '+str(exc))
            st.caption(template['attribution'])
            st.caption('Template image: ' + template['image_source'])
        else:
            st.markdown('<div class="notice">A missing essential relationship prevents a recommendation. This is part of the experiment: the matcher can abstain.</div>', unsafe_allow_html=True)
        with st.expander('Save this experiment / feedback'):
            relevance = st.slider('Relevance', 1, 5, 3, key='rel_'+aid)
            accuracy = st.slider('Structural accuracy', 1, 5, 3, key='acc_'+aid)
            feedback = st.text_area('Notes', key='notes_'+aid)
            payload = {'source':article, 'event':event.model_dump(), 'results':results, 'selected':selected,
                       'parser_details':parser_debug,
                       'config':config(), 'extractor':st.session_state.get('extractor_'+aid, 'curated graph' if article.get('event') else PARSER_VERSION),
                       'template_annotations':library,
                       'captions':captions if selected else {}, 'feedback':{'relevance':relevance,'structural_accuracy':accuracy,'notes':feedback}}
            if st.button('Save run locally', key='save_'+aid):
                path = save_run(payload)
                st.success('Saved: '+str(path))
            st.download_button('Download experiment JSON', json.dumps(payload,indent=2), file_name='meme2ontology_run.json', mime='application/json', key='json_'+aid)
    graph_editor(article, event)
    with st.expander('Research view: full intermediate JSON'):
        st.json({'source':article, 'event':event.model_dump(), 'parser_details':parser_debug, 'matching_config':config(), 'scores':results, 'selected':selected})


news_tab, manual_tab, library_tab, method_tab = st.tabs(['News matches', 'Paste a situation', 'Template library', 'How it works'])
with news_tab:
    with st.form('news_search'):
        c1,c2,c3,c4 = st.columns([2.6,0.9,1,1])
        topic = c1.text_input('Search recent news', placeholder='AI companies, cricket, housing…', value='AI companies')
        region = c2.selectbox('Region', ['US', 'IN', 'GB', 'Global'], index=0, key='news_region')
        limit = c3.number_input('Articles', min_value=5, max_value=15, value=10)
        days = c4.selectbox('Look back', [7,30,90], format_func=lambda d:str(d)+' days')
        search = st.form_submit_button('Find live news', type='primary')
    if search and topic.strip():
        try:
            with st.spinner('Searching six feeds in parallel, decoding publisher URLs, and extracting article text…'):
                progress = st.progress(0, text='Searching Google News ('+region+'), Bing News, BBC, The Guardian, NPR, and Al Jazeera…')
                def feed_progress(done,total,report):
                    progress.progress(done/total,text=str(done)+'/'+str(total)+' feeds completed · '+report['feed']+' · '+report['status'])
                report = search_news_with_report(topic, int(limit), days, progress=feed_progress, region=region)
                progress.empty()
                articles = report['articles']
                for article in articles:
                    article['id'] = 'live_' + hashlib.sha256((topic + '|' + region + '|' + article['url']).encode()).hexdigest()[:16]
                # Purge all cached graphs/editor state from previous live queries so queries never bleed or append.
                for stale_key in [k for k in list(st.session_state) if any(k.startswith(p) for p in ('graph_live_','extractor_live_','nodes_live_','edges_live_','summary_live_','raw_live_','reason_live_'))]:
                    st.session_state.pop(stale_key, None)
                st.session_state['live_news'] = articles
                st.session_state['search_report'] = report
                st.session_state['live_topic'] = topic
                st.session_state['live_region'] = region
                st.session_state['news_mode'] = 'Live search'
                st.session_state.pop('article_select', None)
            if not articles:
                st.warning('No articles returned. Try a broader topic or the saved examples.')
        except Exception as exc:
            st.error('Live retrieval failed: '+str(exc)+'. Saved examples remain available; they are not live search results.')
    mode = st.radio('News collection', ['Saved news examples','Live search'], horizontal=True, key='news_mode')
    articles = examples if mode=='Saved news examples' else st.session_state.get('live_news',[])
    if mode=='Saved news examples':
        st.caption('Historical, sourced examples with researcher-written paraphrases and hand-annotated event graphs. These demonstrate matching, not automatic extraction. Two candidate matches and one deliberate abstention.')
    else:
        st.caption('Multi-source live search · '+st.session_state.get('live_topic','Search above to begin')+' ('+st.session_state.get('live_region','US')+'). Every retrieved article is parsed and scored against every loaded template. Full text may be unavailable.')
        report = st.session_state.get('search_report')
        if report:
            successes = sum(feed['status']=='ok' for feed in report['feeds'])
            h_left, h_right = st.columns([4, 1])
            h_left.write('**'+str(len(articles))+' articles · '+str(len(report['publishers']))+' publishers · '+str(successes)+'/'+str(len(report['feeds']))+' feeds responded**')
            if articles and h_right.button('Clear results', key='clear_live_news'):
                for stale_key in [k for k in list(st.session_state) if any(k.startswith(p) for p in ('graph_live_','extractor_live_','nodes_live_','edges_live_','summary_live_','raw_live_','reason_live_'))]:
                    st.session_state.pop(stale_key, None)
                st.session_state.pop('live_news', None)
                st.session_state.pop('search_report', None)
                st.session_state.pop('article_select', None)
                st.rerun()
            with st.expander('Search coverage and feed errors'):
                st.dataframe(report['feeds'], hide_index=True, use_container_width=True)
                st.caption(str(report['total_candidates'])+' unique relevant candidates before publisher-diverse selection. Feed failures do not discard successful results.')
        if articles and st.button('Analyze all retrieved articles with '+backend):
            progress = st.progress(0,text='Analyzing all retrieved articles…')
            failures = []
            for index,article in enumerate(articles):
                try:
                    event = extract_event(source_text(article),backend)
                    st.session_state['graph_'+article['id']] = event.model_dump()
                    st.session_state['extractor_'+article['id']] = backend_version(backend)
                    for key in ['nodes_','edges_','summary_','raw_']:
                        st.session_state.pop(key+article['id'],None)
                except Exception as exc:
                    failures.append(article['title']+': '+str(exc))
                progress.progress((index+1)/len(articles),text='Analyzed '+str(index+1)+'/'+str(len(articles))+' articles')
            progress.empty()
            if failures:
                st.warning('Some articles could not be extracted. Existing graphs were retained: '+'; '.join(failures))
    if articles:
        rows = []
        for article in articles:
            event = get_event(article)
            ranking, selection = rank(event, library, threshold, inferred, penalty)
            rows.append({'News event':article['title'], 'Publisher':article.get('source',''), 'Relationships':len(event.relations), **{r['name']:round(r['score'],3) for r in ranking},
                         'Recommendation':selection['name'] if selection else 'No suitable meme found'})
        st.dataframe(rows, hide_index=True, use_container_width=True)
        chosen = st.selectbox('Choose an event to inspect', [a['id'] for a in articles],
                              index=1 if mode=='Saved news examples' else 0,
                              format_func=lambda i:next(a['title'] for a in articles if a['id']==i), key='article_select')
        inspect(next(a for a in articles if a['id']==chosen))

with manual_tab:
    st.markdown('### Start with one situation')
    st.caption('Write a situation in everyday language or try an example. The trained parser reads sentence structure; observed facts and inferred connections are shown separately. More complex prose may still need a local model or graph editing.')
    names=[x['name'] for x in manual_examples]
    default_example=next((i for i,name in enumerate(names) if name.startswith('DMK benchmark')),0)
    chosen_example = st.selectbox('Load an example', names, index=default_example)
    with st.form('manual_input'):
        text = st.text_area('Article or situation', value=next(x['text'] for x in manual_examples if x['name']==chosen_example),
                            height=150, key='manual_text_'+chosen_example, max_chars=24000)
        submit = st.form_submit_button('Extract and match', type='primary')
    if submit and text.strip():
        try:
            with st.spinner('Extracting supported relationships…'):
                event = extract_event(text, backend)
                aid = 'manual_'+hashlib.sha256(text.encode()).hexdigest()[:16]
                st.session_state['manual_article'] = {'id':aid,'title':'Your situation','text':text,'source':'Manual input',
                    'kind':'user input','event':event.model_dump()}
                st.session_state['graph_'+aid] = event.model_dump()
                st.session_state['extractor_'+aid] = backend_version(backend)
        except Exception as exc:
            st.error('Extraction failed: '+str(exc))
    if st.session_state.get('manual_article'):
        inspect(st.session_state['manual_article'])
    with st.expander('Supported clause syntax / shared vocabulary'):
        st.code('Alex is committed to studying.\nAlex neglects studying.\nAlex prefers gaming over studying.\n\nAcme experiences an outage.\nAcme claims all is well.\nAll is well contradicts an outage.\n\nAlex performs disabling backups.\nDisabling backups predictably causes data loss.\nAlex is surprised by data loss.')
        st.caption('Everyday forms such as “my friend has a girlfriend but has been hanging out with his other friend too much” are also recognized. Short, local pronoun references can be resolved. Neglect and relative preference remain interpretations, not accusations.')

with library_tab:
    for template in library:
        left,right = st.columns([1,2])
        with left:
            path = ROOT/template['image_path']
            if path.is_file():
                st.image(str(path), use_container_width=True)
        with right:
            st.markdown('### '+template['name'])
            st.write(template['abstract_description'])
            st.caption(template['attribution'])
            if template['image_source']:
                st.link_button('Image source', template['image_source'])
            with st.expander('Editable annotation file'):
                st.code(str(ROOT/'memes/annotations'/(template['id']+'.json')))
                st.json(template)
        st.divider()

with method_tab:
    st.markdown('### Structure, with the evidence attached')
    st.write('Source text → event entities and relationships → consistent role assignments → weighted edge comparison → template or abstention → captions from role labels.')
    st.markdown('''1. Events and memes share a small typed vocabulary. Institution is a kind of Group, which is a kind of Agent.
2. Shared ontology rules derive additional relationships, with confidence and source excerpts. The matcher searches consistent role assignments, preserving the same actor across every relationship. Roles may remain unassigned for partial scores.
3. A relation contributes only when its direction, label, endpoints, and preference comparison agree. Its contribution is multiplied by the confidence of its evidence.
4. A missing relationship adds zero. An explicitly negated relationship incurs a penalty. Reverse edges never count as matches.
5. All essential edges must be supported, without explicit contradiction, and the score must meet your threshold before a meme is selected.''')
    st.latex(r'S(f)=\operatorname{clip}_{[0,1]}\left(\frac{\sum_e w_e c_e^+(f)-\lambda\sum_e w_e c_e^-(f)}{\sum_e w_e}\right),\quad S^*=\max_f S(f)')
    st.write('Weights come from the JSON template annotations. Positive and negative confidence are each the maximum among eligible evidence edges, so duplicate assertions cannot inflate a score. Inferred edges can be excluded globally.')
    st.markdown('### What today’s demo establishes')
    st.write('The matcher can recover a template from an explicit event graph and explain the mapping. Saved news graphs are hand-authored; fictional examples test the full clause-parser pipeline. This does not establish that the approach generalizes, or that it outperforms keyword matching.')
    st.markdown('### What is deliberately small')
    st.write(str(len(library))+' templates are loaded from JSON annotations. A small pretrained English model runs locally, with deterministic rules available in the backend selector. Optional Ollama and configured OpenAI-compatible models see the source and ontology only. The default uses trained syntax plus explicit semantic mapping, with a labeled rules fallback. News summaries often omit essential evidence, and the app then abstains. Cross-publisher deduplication is a title-similarity heuristic. Captions are editable role labels.')
    with st.expander('Shared ontology JSON'):
        st.json(ONTOLOGY)
