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


def test_feed_specs_region_presets():
    us_url = news.feed_specs('delimitation', 7, region='US')[0]['url']
    in_url = news.feed_specs('delimitation', 7, region='IN')[0]['url']
    gb_url = news.feed_specs('delimitation', 7, region='GB')[0]['url']
    global_url = news.feed_specs('delimitation', 7, region='Global')[0]['url']
    assert 'hl=en-US&gl=US&ceid=US:en' in us_url
    assert 'hl=en-IN&gl=IN&ceid=IN:en' in in_url
    assert 'hl=en-GB&gl=GB&ceid=GB:en' in gb_url
    assert 'hl=en&gl=US&ceid=US:en' in global_url


def test_decode_google_news_urls_batch_and_safe_fallback(monkeypatch):
    g1 = 'https://news.google.com/rss/articles/CBMiTEST1'
    g2 = 'https://news.google.com/read/CBMiTEST2'
    direct = 'https://www.bbc.com/news/world-123'
    articles = [
        {'title': 'One', 'url': g1},
        {'title': 'Direct', 'url': direct},
        {'title': 'Two', 'url': g2},
    ]
    seen = []
    def fake_decoder(urls, timeout=10.0):
        seen.append(urls)
        return [
            {'success': True, 'decoded_url': 'https://www.thehindu.com/news/story-1'},
            {'success': False, 'message': 'rate limited'},
        ]
    monkeypatch.setattr(news, 'gnewsdecoder', fake_decoder)
    decoded = news.decode_google_news_urls(articles)
    assert seen == [[g1, g2]]
    assert decoded[0]['url'] == 'https://www.thehindu.com/news/story-1'
    assert decoded[0]['aggregator_url'] == g1
    assert decoded[0]['url_decoded'] is True
    assert decoded[1]['url'] == direct
    assert decoded[2]['url'] == g2  # failed decode preserves original URL safely


def test_decode_google_news_urls_exception_never_crashes(monkeypatch):
    g1 = 'https://news.google.com/rss/articles/CBMiERR'
    def boom(*args, **kwargs):
        raise RuntimeError('rate limit 429')
    monkeypatch.setattr(news, 'gnewsdecoder', boom)
    decoded = news.decode_google_news_urls([{'title': 'Story', 'url': g1}])
    assert decoded[0]['url'] == g1


def test_article_text_trafilatura_and_requests_fallback(monkeypatch):
    long_body = 'This is a full news article extracted from a publisher page. ' * 8
    class FakeTrafilatura:
        def __init__(self, fetch_result, extract_result):
            self.fetch_result = fetch_result
            self.extract_result = extract_result
        def fetch_url(self, url):
            return self.fetch_result
        def extract(self, html, include_comments=False, include_tables=False):
            return self.extract_result if html else None

    # Primary path: trafilatura.fetch_url + extract succeeds after decoding Google News URL.
    monkeypatch.setattr(news, 'gnewsdecoder', lambda url, timeout=8.0: {'success': True, 'decoded_url': 'https://publisher.example/story'})
    monkeypatch.setattr(news, 'trafilatura', FakeTrafilatura('<html><body>body</body></html>', long_body))
    res = news.article_text({'title': 'Headline', 'url': 'https://news.google.com/rss/articles/CBMi123', 'summary': 'RSS'})
    assert res['url'] == 'https://publisher.example/story'
    assert res['url_decoded'] is True
    assert len(res['text']) >= 200
    assert 'trafilatura' in res['text_status']

    # Fallback path: trafilatura.fetch_url returns None -> browser-like requests.get + trafilatura.extract succeeds.
    class FakeResp:
        text = '<html><article>fallback body</article></html>'
        def raise_for_status(self): pass
    monkeypatch.setattr(news, 'trafilatura', FakeTrafilatura(None, long_body))
    monkeypatch.setattr(news.requests, 'get', lambda url, headers=None, timeout=None: FakeResp())
    res2 = news.article_text({'title': 'Headline', 'url': 'https://publisher.example/story', 'summary': 'RSS'})
    assert len(res2['text']) >= 200
    assert 'requests+trafilatura' in res2['text_status']

    # Paywall / empty extraction path preserves decoded URL and reports clear text_status.
    monkeypatch.setattr(news, 'trafilatura', FakeTrafilatura('<html></html>', 'Too short'))
    res3 = news.article_text({'title': 'Headline', 'url': 'https://publisher.example/paywalled', 'summary': 'RSS'})
    assert res3.get('text', '') == ''
    assert 'Full text unavailable' in res3['text_status']


def test_multi_term_topic_filter_rejects_single_word_offtopic_noise():
    epstein = {
        'title': 'Trump says he rather not focus on Epstein files as he reviews bill',
        'summary': 'Members of the US Congress debated the legislation on Friday.',
    }
    dmk_story = {
        'title': 'Conflict between Congress and DMK deepens after delimitation bill vote',
        'summary': 'Regional leaders reacted to the parliamentary vote.',
    }
    assert not news.topic_relevant(epstein, 'dmk congress delimitation')
    assert news.topic_relevant(dmk_story, 'dmk congress delimitation')
    assert news.relevance_score(dmk_story, 'dmk congress delimitation') > news.relevance_score(epstein, 'dmk congress delimitation')


def test_diverse_selection_prioritizes_relevance_over_raw_recency():
    newer_low = {'source': 'Guardian', 'title': 'Offtopic', 'url': 'https://example.com/1', 'published': 'Fri, 04 Dec 2026 20:00:00 GMT', 'relevance': 0.2}
    older_high = {'source': 'India Today', 'title': 'DMK Congress delimitation', 'url': 'https://example.com/2', 'published': 'Thu, 03 Dec 2026 10:00:00 GMT', 'relevance': 1.0}
    selected = news.diverse_selection([newer_low, older_high], 2)
    assert selected[0]['source'] == 'India Today'


def test_bing_redirect_unwrapping_and_duplicate_title_suffix_cleanup():
    bing_url = 'http://www.bing.com/news/apiclick.aspx?ref=FexRss&url=https%3A%2F%2Fwww.thestatesman.com%2Findia%2Fdmk-story'
    decoded, ok = news.unwrap_bing_news_url(bing_url)
    assert ok is True
    assert decoded == 'https://www.thestatesman.com/india/dmk-story'
    xml = '<rss><channel><item><title>Conflict deepens - India Today - India Today</title><link>https://example.com/1</link></item></channel></rss>'
    assert news.parse_rss(xml)[0]['title'] == 'Conflict deepens - India Today'
