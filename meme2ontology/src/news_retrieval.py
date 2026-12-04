"""Concurrent multi-feed retrieval with provenance and visible partial failures."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from urllib.parse import quote, urlparse, urlunparse
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
import re
import xml.etree.ElementTree as ET
import requests
from bs4 import BeautifulSoup

HEADERS = {'User-Agent': 'Meme2Ontology/0.2 (local research prototype)'}
PUBLISHER_FEEDS = [
    ('BBC', 'https://feeds.bbci.co.uk/news/rss.xml'),
    ('The Guardian', 'https://www.theguardian.com/world/rss'),
    ('NPR', 'https://feeds.npr.org/1001/rss.xml'),
    ('Al Jazeera', 'https://www.aljazeera.com/xml/rss/all.xml'),
]


def clean_html(value):
    return BeautifulSoup(value or '', 'html.parser').get_text(' ', strip=True)


def date_value(value):
    try:
        date = parsedate_to_datetime(value)
        return date.replace(tzinfo=timezone.utc) if date.tzinfo is None else date
    except (TypeError, ValueError, OverflowError):
        try:
            date = datetime.fromisoformat(value.replace('Z','+00:00'))
            return date.replace(tzinfo=timezone.utc) if date.tzinfo is None else date
        except (ValueError, TypeError, AttributeError):
            return None


def _identity(title):
    # Aggregators append publisher names. Keep numeric distinctions between events.
    title = re.split(r'\s+(?:-|\|)\s+', title)[0]
    return re.sub(r'[^\w\s]', '', title).lower().strip()


def deduplicate(items):
    unique = []
    for item in items:
        normalized = _identity(item['title'])
        match = None
        for old in unique:
            same_url = item['url'].rstrip('/') == old['url'].rstrip('/')
            other = _identity(old['title'])
            same_numbers = re.findall(r'\d+',normalized) == re.findall(r'\d+',other)
            words, old_words = set(normalized.split()), set(other.split())
            overlap = len(words & old_words)/max(1,len(words | old_words))
            if same_url or (same_numbers and overlap>=.75 and SequenceMatcher(None, normalized, other).ratio() > .84):
                match = old
                break
        if match:
            match['retrieval_feeds'] = sorted(set(match.get('retrieval_feeds',[]) + item.get('retrieval_feeds',[])))
            if len(item.get('summary','')) > len(match.get('summary','')):
                match['summary'] = item['summary']
        else:
            unique.append(dict(item))
    return unique


def parse_rss(xml, limit=10, feed_name=None, publisher=None):
    root = ET.fromstring(xml)
    items = []
    for item in root.findall('.//item'):
        title = clean_html(item.findtext('title', ''))
        link = item.findtext('link', '').strip()
        if not title or urlparse(link).scheme not in ('https', 'http'):
            continue
        # Bing uses a namespaced Source, Google uses a lowercase source.
        source = item.findtext('source','')
        if not source:
            source = next((node.text or '' for node in item.iter() if node.tag.split('}')[-1].lower()=='source'), '')
        description = item.findtext('description', '')
        items.append({'title':title, 'url':link,
                      'published':item.findtext('pubDate', ''),
                      'source':source or publisher or urlparse(link).hostname,
                      'summary':clean_html(description)[:3000], 'text':'', 'text_status':'RSS summary only',
                      'retrieval_feeds':[feed_name] if feed_name else [],
                      'retrieved_at':datetime.now(timezone.utc).isoformat(), 'kind':'live'})
    return deduplicate(items)[:limit]


def topic_relevant(article, topic):
    tokens = set(re.findall(r'[\w]+',topic.casefold())) - {'the','a','an','and','or','of','in','on','for','about','latest','recent','news','companies','company','market'}
    if not tokens:
        tokens = set(re.findall(r'[\w]+',topic.casefold()))
    aliases = {'ai':{'ai','artificial intelligence'}, 'indian':{'indian','india'},
               'politics':{'politics','political','election','elections'},
               'housing':{'housing','property','real estate'}, 'games':{'games','gaming','videogame','videogames'}}
    words = set().union(*(aliases.get(token,{token}) for token in tokens)) if tokens else set()
    text = article['title']+' '+article.get('summary','')
    return any(re.search(r'(?<!\w)'+re.escape(word)+r'(?!\w)',text,re.I) for word in words)


def article_text(article):
    """Try public page text; never replace a useful publisher summary with chrome."""
    result = dict(article)
    try:
        response = requests.get(article['url'], headers=HEADERS, timeout=(3, 7))
        response.raise_for_status()
        soup = BeautifulSoup(response.content[:2_000_000], 'html.parser')
        for node in soup(['script','style','nav','header','footer','aside']):
            node.decompose()
        root = soup.find('article') or soup.find('main')
        text = '\n'.join(p.get_text(' ',strip=True) for p in root.find_all('p')) if root else ''
        if len(text)>=200:
            result.update(text=text[:20000],text_status='Accessible page text; verify against publisher')
        else:
            result['text_status']='Full text unavailable; using RSS title and summary'
    except requests.RequestException:
        result['text_status']='Publisher unavailable; using RSS title and summary'
    return result


def feed_specs(topic, days):
    return [
        {'name':'Google News', 'url':'https://news.google.com/rss/search?q='+quote(topic.strip()+' when:'+str(days)+'d')+'&hl=en-US&gl=US&ceid=US:en','search':True},
        {'name':'Bing News', 'url':'https://www.bing.com/news/search?q='+quote(topic.strip())+'&format=rss&sortby=date','search':True},
    ] + [{'name':name,'url':url,'search':False} for name,url in PUBLISHER_FEEDS]


def _fetch_feed(spec, topic, days):
    try:
        response = requests.get(spec['url'],headers=HEADERS,timeout=(4,9))
        response.raise_for_status()
        articles = parse_rss(response.content,100,spec['name'],None if spec['search'] else spec['name'])
        cutoff = datetime.now(timezone.utc)-timedelta(days=days)
        relevant = []
        for article in articles:
            date = date_value(article['published'])
            if date and date < cutoff:
                continue
            if spec['search'] or topic_relevant(article,topic):
                relevant.append(article)
        return relevant, {'feed':spec['name'],'status':'ok','retrieved':len(articles),'relevant':len(relevant),'error':''}
    except (requests.RequestException, ET.ParseError, ValueError) as exc:
        return [], {'feed':spec['name'],'status':'failed','retrieved':0,'relevant':0,'error':str(exc)[:240]}


def diverse_selection(articles, limit):
    # Round-robin by publisher, favouring direct publisher links for usable text.
    buckets = {}
    for article in sorted(articles,key=lambda a: date_value(a.get('published','')) or datetime.min.replace(tzinfo=timezone.utc),reverse=True):
        publisher = (article.get('source') or urlparse(article['url']).hostname or 'Unknown').casefold()
        buckets.setdefault(publisher,[]).append(article)
    selected = []
    while buckets and len(selected)<limit:
        for publisher in list(buckets):
            selected.append(buckets[publisher].pop(0))
            if not buckets[publisher]:
                del buckets[publisher]
            if len(selected)==limit:
                break
    return selected


def search_news_with_report(topic, limit=8, days=7, progress=None):
    if not topic.strip():
        return {'articles':[],'feeds':[],'publishers':[],'total_candidates':0}
    specs = feed_specs(topic,days)
    batches, reports = {}, {}
    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        pending = {pool.submit(_fetch_feed,spec,topic,days):spec['name'] for spec in specs}
        for future in as_completed(pending):
            articles, report = future.result()
            batches[report['feed']] = articles
            reports[report['feed']] = report
            if progress:
                progress(len(reports),len(specs),report)
    # Prefer original publisher URLs over aggregator redirects for duplicate stories.
    ordered = [spec for spec in specs if not spec['search']] + [spec for spec in specs if spec['search']]
    candidates = deduplicate([a for spec in ordered for a in batches.get(spec['name'],[])])
    selected = diverse_selection(candidates,limit)
    with ThreadPoolExecutor(max_workers=6) as pool:
        enriched = list(pool.map(article_text, selected))
    return {'articles':enriched,'feeds':[reports[spec['name']] for spec in specs],
            'publishers':sorted({a['source'] for a in enriched}), 'total_candidates':len(candidates),
            'retrieved_at':datetime.now(timezone.utc).isoformat()}


def search_news(topic, limit=8, days=7):
    """Compatibility wrapper for the original list-returning interface."""
    return search_news_with_report(topic,limit,days)['articles']
