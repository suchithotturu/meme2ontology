from streamlit.testing.v1 import AppTest
from src.models import ROOT


def test_initial_app_and_inference_toggle():
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
    assert not app.exception
    assert any('This Is Fine' in success.value for success in app.success)
    app.selectbox(key='article_select').set_value('meta').run()
    assert not app.exception
    assert any('Distracted Boyfriend' in success.value for success in app.success)
    app.toggle[0].set_value(False).run()
    assert not app.exception
    assert any('No suitable meme found' in warning.value for warning in app.warning)


def test_manual_pikachu():
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
    next(s for s in app.selectbox if s.label=='Load an example').set_value('Surprised Pikachu · fictional administrator').run()
    next(b for b in app.button if b.label=='Extract and match').click().run()
    assert not app.exception
    assert any('Surprised Pikachu' in x.value for x in app.success)


def test_everyday_sentence_through_manual_ui():
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
    sentence='my friend has a girlfriend but has been hanging out with his other friend too much'
    next(t for t in app.text_area if t.label=='Article or situation').set_value(sentence)
    next(b for b in app.button if b.label=='Extract and match').click().run()
    assert not app.exception
    # Scores now include declarative entailments rather than old hand-set edges.
    assert any('Selected: Distracted Boyfriend' in x.value for x in app.success)
    assert any('interpretations' in x.value for x in app.info)
    app.toggle[0].set_value(False).run()
    assert not app.exception
    assert any('No suitable meme found' in x.value for x in app.warning)


def test_multi_source_search_ui(monkeypatch):
    from src import news_retrieval
    def search(*args,**kwargs):
        articles=[{'id':str(i),'title':title,'source':source,'kind':'live','published':'',
                   'url':'https://example.com/'+str(i),'text':'','summary':''}
                  for i,(title,source) in enumerate([('Meta shifts investment from metaverse to AI','Publisher A'),('A studio shifts funding from maintenance to games','Publisher B')])]
        return {'articles':articles,'feeds':[{'feed':name,'status':'ok','retrieved':1,'relevant':1,'error':''} for name in ['Google News','Bing News','BBC','The Guardian','NPR','Al Jazeera']],
                'publishers':['Publisher A','Publisher B'],'total_candidates':2}
    monkeypatch.setattr(news_retrieval,'search_news_with_report',search)
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
    next(b for b in app.button if b.label=='Find live news').click().run()
    assert not app.exception
    assert any('2 articles · 2 publishers · 6/6 feeds responded' in x.value for x in app.markdown)
    assert len(app.session_state['live_news'])==2
    assert len(app.session_state['search_report']['feeds'])==6
    assert all(app.session_state['graph_'+article['id']]['relations'] for article in app.session_state['live_news'])


def test_dmk_benchmark_works_in_regular_user_flow():
    from src.ontology_extractor import TRAINED_BACKEND
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
    assert app.selectbox(key='extraction_backend_v3').value==TRAINED_BACKEND
    text='DMK voting with bjp on delimitation instead of its alliance partner congress'
    next(t for t in app.text_area if t.label=='Article or situation').set_value(text)
    next(b for b in app.button if b.label=='Extract and match').click().run()
    assert not app.exception
    # Scores now include declarative entailments rather than old hand-set edges.
    assert any('Selected: Distracted Boyfriend' in x.value for x in app.success)
    assert any('What the parser understood' in expander.label for expander in app.expander)
    assert any('spacy-en_core_web_sm' in caption.value for caption in app.caption)
    app.toggle[0].set_value(False).run()
    assert not app.exception
    assert any('No suitable meme found' in x.value for x in app.warning)


def test_exact_refactor_benchmark_with_rules_and_fourth_template(monkeypatch):
    from src import graph_matcher
    from src.ontology_extractor import LEGACY_BACKEND,OPENAI_BACKEND
    library=graph_matcher.templates()
    fourth={'id':'fourth','name':'Fourth template','roles':{'A':{'type':'Agent'},'B':{'type':'Entity'}},
            'relationships':[{'source':'A','relation':'rejects','target':'B'}]}
    monkeypatch.setattr(graph_matcher,'templates',lambda:library+[graph_matcher.MemeTemplate.model_validate(fourth).model_dump()])
    monkeypatch.setenv('LLM_BASE_URL','http://localhost:1234/v1')
    monkeypatch.setenv('LLM_MODEL','configured-model')
    app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
    assert OPENAI_BACKEND in app.selectbox(key='extraction_backend_v3').options
    assert any(metric.label=='Fourth template' for metric in app.metric)
    app.selectbox(key='extraction_backend_v3').set_value(LEGACY_BACKEND).run()
    next(t for t in app.text_area if t.label=='Article or situation').set_value('DMK voting with BJP instead of Congress for delimitation')
    next(b for b in app.button if b.label=='Extract and match').click().run()
    assert not app.exception
    assert any('Selected: Distracted Boyfriend' in x.value for x in app.success)
    assert any('Fourth template'==metric.label for metric in app.metric)
