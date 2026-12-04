"""Concurrent multi-feed retrieval with provenance and visible partial failures."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from urllib.parse import quote, urlparse, urlunparse, parse_qs
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
import re
import xml.etree.ElementTree as ET
import requests
from bs4 import BeautifulSoup
try:
    from googlenewsdecoder import gnewsdecoder
except ImportError:
    gnewsdecoder = None
try:
    import trafilatura
except ImportError:
    trafilatura = None

HEADERS = {'User-Agent': 'Meme2Ontology/0.2 (local research prototype)'}
BROWSER_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.9',
}
REGION_PRESETS = {
    'US': {'hl': 'en-US', 'gl': 'US', 'ceid': 'US:en'},
    'IN': {'hl': 'en-IN', 'gl': 'IN', 'ceid': 'IN:en'},
    'GB': {'hl': 'en-GB', 'gl': 'GB', 'ceid': 'GB:en'},
    'AU': {'hl': 'en-AU', 'gl': 'AU', 'ceid': 'AU:en'},
    'CA': {'hl': 'en-CA', 'gl': 'CA', 'ceid': 'CA:en'},
    'Global': {'hl': 'en', 'gl': 'US', 'ceid': 'US:en'},
}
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


def _clean_title(title):
    # Remove duplicated trailing publisher suffixes like "- India Today - India Today".
    title = ' '.join((title or '').split())
    return re.sub(r'(\s+[-|]\s+[^-|]{2,60})\1$', r'\1', title, flags=re.I)


def parse_rss(xml, limit=10, feed_name=None, publisher=None):
    root = ET.fromstring(xml)
    items = []
    for item in root.findall('.//item'):
        title = _clean_title(clean_html(item.findtext('title', '')))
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


_TOPIC_STOPWORDS = {
    'the','a','an','and','or','of','in','on','for','to','with','from','by','at','as',
    'over','instead','rather','than','about','latest','recent','news','companies','company','market','vs',
}
_TOPIC_ALIASES = {
    'ai':{'ai','artificial intelligence'},
    'indian':{'indian','india'},
    'politics':{'politics','political','election','elections'},
    'housing':{'housing','property','real estate'},
    'games':{'games','gaming','videogame','videogames'},
}


def _topic_groups(topic):
    tokens = [t for t in dict.fromkeys(re.findall(r'[\w]+', (topic or '').casefold())) if t not in _TOPIC_STOPWORDS]
    if not tokens:
        tokens = list(dict.fromkeys(re.findall(r'[\w]+', (topic or '').casefold())))
    return [_TOPIC_ALIASES.get(token, {token}) for token in tokens]


def relevance_score(article, topic):
    """Score article relevance by distinct query-term coverage, weighting title matches."""
    groups = _topic_groups(topic)
    if not groups:
        return 0.0
    title = article.get('title', '')
    body = title + ' ' + article.get('summary', '')
    title_hits = 0
    body_hits = 0
    for variants in groups:
        if any(re.search(r'(?<!\w)' + re.escape(word) + r'(?!\w)', title, re.I) for word in variants):
            title_hits += 1
            body_hits += 1
        elif any(re.search(r'(?<!\w)' + re.escape(word) + r'(?!\w)', body, re.I) for word in variants):
            body_hits += 1
    return round((body_hits + 0.5 * title_hits) / (1.5 * len(groups)), 4)


def topic_relevant(article, topic):
    groups = _topic_groups(topic)
    if not groups:
        return False
    text = article.get('title', '') + ' ' + article.get('summary', '')
    hits = sum(
        any(re.search(r'(?<!\w)' + re.escape(word) + r'(?!\w)', text, re.I) for word in variants)
        for variants in groups
    )
    # Multi-term queries (e.g. "dmk congress delimitation") require at least 2 distinct
    # terms to match so unrelated single-word hits (like US "Congress") are rejected.
    required = min(2, len(groups))
    return hits >= required


def unwrap_bing_news_url(url):
    """Extract the target publisher URL embedded in Bing News apiclick redirect links."""
    parsed = urlparse(url or '')
    if parsed.hostname and parsed.hostname.endswith('bing.com') and 'apiclick' in parsed.path:
        target = parse_qs(parsed.query).get('url', [''])[0]
        if target and urlparse(target).scheme in ('http', 'https'):
            return target, True
    return url, False


def is_google_news_url(url):
    parsed = urlparse(url or '')
    return parsed.hostname == 'news.google.com' and parsed.path.startswith(('/rss/articles/', '/articles/', '/read/'))


def decode_google_news_url(url):
    """Safely decode a single Google News redirect URL; returns original URL on failure."""
    if not is_google_news_url(url) or gnewsdecoder is None:
        return url, False
    try:
        outcome = gnewsdecoder(url, timeout=8.0)
        if isinstance(outcome, dict) and outcome.get('status') is not False and outcome.get('success', outcome.get('status')) and outcome.get('decoded_url'):
            return outcome['decoded_url'], True
    except Exception:
        pass
    return url, False


def decode_google_news_urls(articles):
    """Unwrap Bing News redirects and batch-decode Google News redirect URLs safely."""
    updated = [dict(article) for article in articles]
    for item in updated:
        unwrapped, ok = unwrap_bing_news_url(item.get('url', ''))
        if ok:
            item['aggregator_url'] = item['url']
            item['url'] = unwrapped
            item['url_decoded'] = True
    indexed = [(i, item['url']) for i, item in enumerate(updated) if is_google_news_url(item.get('url', ''))]
    if not indexed or gnewsdecoder is None:
        return updated
    urls = [url for _, url in indexed]
    decoded_batch = None
    try:
        if len(urls) > 1:
            result = gnewsdecoder(urls, timeout=10.0)
            if isinstance(result, list) and len(result) == len(urls):
                decoded_batch = result
        else:
            single = gnewsdecoder(urls[0], timeout=8.0)
            if isinstance(single, dict):
                decoded_batch = [single]
    except Exception:
        decoded_batch = None
    if decoded_batch is not None:
        for (idx, original), outcome in zip(indexed, decoded_batch):
            if isinstance(outcome, dict) and outcome.get('success', outcome.get('status')) and outcome.get('decoded_url'):
                updated[idx]['aggregator_url'] = original
                updated[idx]['url'] = outcome['decoded_url']
                updated[idx]['url_decoded'] = True
        return updated
    # Safe per-URL fallback if batch execution fails or is rate-limited.
    for idx, original in indexed:
        decoded, ok = decode_google_news_url(original)
        if ok:
            updated[idx]['aggregator_url'] = original
            updated[idx]['url'] = decoded
            updated[idx]['url_decoded'] = True
    return updated


def _extract_with_trafilatura(html_content):
    if not html_content or trafilatura is None:
        return ''
    try:
        text = trafilatura.extract(html_content, include_comments=False, include_tables=False)
        return (text or '').strip()
    except Exception:
        return ''


def article_text(article):
    """Decode aggregator URLs if needed and extract main article text via trafilatura."""
    result = dict(article)
    url = result.get('url', '')
    unwrapped, bing_ok = unwrap_bing_news_url(url)
    if bing_ok:
        result['aggregator_url'] = url
        result['url'] = unwrapped
        result['url_decoded'] = True
        url = unwrapped
    elif is_google_news_url(url):
        decoded, ok = decode_google_news_url(url)
        if ok:
            result['aggregator_url'] = url
            result['url'] = decoded
            result['url_decoded'] = True
            url = decoded
    if trafilatura is not None:
        try:
            downloaded = trafilatura.fetch_url(url)
            extracted = _extract_with_trafilatura(downloaded)
            if len(extracted) >= 200:
                result.update(text=extracted[:20000], text_status='Extracted page text (trafilatura); verify against publisher')
                return result
        except Exception:
            pass
    try:
        response = requests.get(url, headers=BROWSER_HEADERS, timeout=(3, 7))
        response.raise_for_status()
        extracted = _extract_with_trafilatura(response.text[:2_000_000])
        if len(extracted) >= 200:
            result.update(text=extracted[:20000], text_status='Extracted page text (requests+trafilatura); verify against publisher')
        else:
            result['text_status'] = 'Full text unavailable or paywalled; using RSS title and summary'
    except requests.RequestException:
        result['text_status'] = 'Publisher unavailable; using RSS title and summary'
    return result


def _region_params(region='US'):
    if not region:
        return REGION_PRESETS['US']
    key = region.strip()
    if key in REGION_PRESETS:
        return REGION_PRESETS[key]
    upper = key.upper()
    if upper in REGION_PRESETS:
        return REGION_PRESETS[upper]
    titled = key.title()
    if titled in REGION_PRESETS:
        return REGION_PRESETS[titled]
    return REGION_PRESETS['US']


def feed_specs(topic, days, region='US'):
    params = _region_params(region)
    gnews_query = quote(topic.strip() + ' when:' + str(days) + 'd')
    gnews_url = (
        'https://news.google.com/rss/search?q=' + gnews_query
        + '&hl=' + params['hl'] + '&gl=' + params['gl'] + '&ceid=' + params['ceid']
    )
    return [
        {'name':'Google News', 'url':gnews_url, 'search':True},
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
            score = relevance_score(article, topic)
            if spec['search'] or topic_relevant(article, topic):
                if spec['search'] and score == 0.0:
                    continue
                article['relevance'] = score
                relevant.append(article)
        return relevant, {'feed':spec['name'],'status':'ok','retrieved':len(articles),'relevant':len(relevant),'error':''}
    except (requests.RequestException, ET.ParseError, ValueError) as exc:
        return [], {'feed':spec['name'],'status':'failed','retrieved':0,'relevant':0,'error':str(exc)[:240]}


def diverse_selection(articles, limit):
    # Round-robin by publisher, ranking by query relevance first and recency second.
    buckets = {}
    ranked = sorted(
        articles,
        key=lambda a: (
            a.get('relevance', 0.0),
            date_value(a.get('published','')) or datetime.min.replace(tzinfo=timezone.utc),
        ),
        reverse=True,
    )
    for article in ranked:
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


def search_news_with_report(topic, limit=8, days=7, progress=None, region='US'):
    if not topic.strip():
        return {'articles':[],'feeds':[],'publishers':[],'total_candidates':0,'region':region}
    specs = feed_specs(topic, days, region=region)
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
    selected = decode_google_news_urls(selected)
    with ThreadPoolExecutor(max_workers=6) as pool:
        enriched = list(pool.map(article_text, selected))
    return {'articles':enriched,'feeds':[reports[spec['name']] for spec in specs],
            'publishers':sorted({a['source'] for a in enriched}), 'total_candidates':len(candidates),
            'region':region, 'retrieved_at':datetime.now(timezone.utc).isoformat()}


def search_news(topic, limit=8, days=7, region='US'):
    """Compatibility wrapper for the original list-returning interface."""
    return search_news_with_report(topic, limit, days, region=region)['articles']
