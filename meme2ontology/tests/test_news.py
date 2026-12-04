from datetime import datetime,timezone,timedelta
from email.utils import format_datetime
from threading import Barrier
from urllib.parse import urlparse
import requests
from src import news_retrieval as news


def test_six_feeds_concurrent_and_failure_does_not_abort(monkeypatch):
    barrier = Barrier(6,timeout=5)
    called = []
    date = format_datetime(datetime.now(timezone.utc))
    class Response:
        def __init__(self,name):
            self.content = ('<rss><channel><item><title>AI development at '+name+'</title><source>'+name+'</source><link>https://'+name+'.example/story</link><pubDate>'+date+'</pubDate><description>AI report</description></item></channel></rss>').encode()
        def raise_for_status(self): pass
    def get(url,**kwargs):
        host = urlparse(url).hostname
        called.append(host)
        barrier.wait()  # This test fails if feeds are fetched serially.
        if host=='feeds.npr.org': raise requests.Timeout('simulated failure')
        return Response(host.split('.')[-2])
    monkeypatch.setattr(news.requests,'get',get)
    monkeypatch.setattr(news,'article_text',lambda article:article)
    result = news.search_news_with_report('AI',10,7)
    assert len(called)==6
    assert len(result['feeds'])==6
    assert sum(feed['status']=='ok' for feed in result['feeds'])==5
    assert len(result['articles'])==5
    assert len(result['publishers'])==5
    assert all(a['retrieval_feeds'] for a in result['articles'])


def test_publisher_diversity_before_multiple_articles_from_one_publisher():
    articles=[{'source':publisher,'title':str(i),'url':'https://example.com/'+str(i),'published':''} for i,publisher in enumerate(['A','A','A','B','C'])]
    selected = news.diverse_selection(articles,3)
    assert {a['source'] for a in selected}=={'A','B','C'}


def test_same_story_from_multiple_feeds_has_combined_provenance():
    articles=[{'title':'AI company moves to new office - Reuters','url':'https://example.com/1','retrieval_feeds':['Google News']},
              {'title':'AI company moves to new office','url':'https://example.com/2','retrieval_feeds':['Bing News']}]
    deduped=news.deduplicate(articles)
    assert len(deduped)==1
    assert deduped[0]['retrieval_feeds']==['Bing News','Google News']


def test_numbers_distinguish_otherwise_similar_news_events():
    articles=[{'title':'Team wins by '+str(i)+' runs','url':'https://example.com/'+str(i)} for i in [12,23]]
    assert len(news.deduplicate(articles))==2


def test_topic_filter_matches_ai_without_matching_said():
    assert news.topic_relevant({'title':'Artificial intelligence study','summary':''},'AI companies')
    assert not news.topic_relevant({'title':'The minister said hello','summary':''},'AI companies')


def test_old_and_unrelated_publisher_feed_items_are_excluded(monkeypatch):
    old = format_datetime(datetime.now(timezone.utc)-timedelta(days=50))
    class Response:
        content=('<rss><channel><item><title>AI old report</title><link>https://example.com/old</link><pubDate>'+old+'</pubDate></item><item><title>Football team wins</title><link>https://example.com/football</link></item></channel></rss>').encode()
        def raise_for_status(self): pass
    monkeypatch.setattr(news.requests,'get',lambda *a,**kw:Response())
    articles, report = news._fetch_feed({'name':'BBC','url':'https://example.com','search':False},'AI',7)
    assert articles==[]
    assert report['status']=='ok' and report['relevant']==0
