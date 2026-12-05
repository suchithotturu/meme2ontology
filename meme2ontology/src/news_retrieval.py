"""Stage 0: Concurrent 6-feed RSS retrieval, URL decoding, trafilatura scraping, and normalization."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import re
from typing import List, Optional
from urllib.parse import parse_qs, quote, urlparse
import xml.etree.ElementTree as ET
import requests
from bs4 import BeautifulSoup
from .models import AppConfig, IndexedSentence, NormalizedArticle
from .text_utils import split_sentences, truncate_at_sentence_boundary

try:
    from googlenewsdecoder import gnewsdecoder
except ImportError:
    gnewsdecoder = None

try:
    import trafilatura
except ImportError:
    trafilatura = None

HEADERS = {"User-Agent": "Meme2Ontology/1.0 (local research app)"}
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
REGION_PRESETS = {
    "US": {"hl": "en-US", "gl": "US", "ceid": "US:en"},
    "IN": {"hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
    "GB": {"hl": "en-GB", "gl": "GB", "ceid": "GB:en"},
    "AU": {"hl": "en-AU", "gl": "AU", "ceid": "AU:en"},
    "CA": {"hl": "en-CA", "gl": "CA", "ceid": "CA:en"},
    "Global": {"hl": "en", "gl": "US", "ceid": "US:en"},
}
PUBLISHER_FEEDS = [
    ("BBC", "https://feeds.bbci.co.uk/news/rss.xml"),
    ("The Guardian", "https://www.theguardian.com/world/rss"),
    ("NPR", "https://feeds.npr.org/1001/rss.xml"),
    ("Al Jazeera", "https://www.aljazeera.com/xml/rss/all.xml"),
]
_TOPIC_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "on", "for", "to", "with", "from", "by", "at", "as",
    "over", "instead", "rather", "than", "about", "latest", "recent", "news", "companies", "company", "market", "vs",
}
_TOPIC_ALIASES = {
    "ai": {"ai", "artificial intelligence"},
    "indian": {"indian", "india"},
    "politics": {"politics", "political", "election", "elections"},
    "housing": {"housing", "property", "real estate"},
    "games": {"games", "gaming", "videogame", "videogames"},
}


def clean_html(value: str) -> str:
    return BeautifulSoup(value or "", "html.parser").get_text(" ", strip=True)


def date_value(value: str):
    try:
        date = parsedate_to_datetime(value)
        return date.replace(tzinfo=timezone.utc) if date.tzinfo is None else date
    except (TypeError, ValueError, OverflowError):
        try:
            date = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return date.replace(tzinfo=timezone.utc) if date.tzinfo is None else date
        except (ValueError, TypeError, AttributeError):
            return None


def _identity(title: str) -> str:
    title = re.split(r"\s+(?:-|\|)\s+", title)[0]
    return re.sub(r"[^\w\s]", "", title).lower().strip()


def _clean_title(title: str) -> str:
    title = " ".join((title or "").split())
    return re.sub(r"(\s+[-|]\s+[^-|]{2,60})\1$", r"\1", title, flags=re.I)


def deduplicate(items: list[dict]) -> list[dict]:
    unique: list[dict] = []
    for item in items:
        normalized = _identity(item["title"])
        match = None
        for old in unique:
            same_url = item["url"].rstrip("/") == old["url"].rstrip("/")
            other = _identity(old["title"])
            same_numbers = re.findall(r"\d+", normalized) == re.findall(r"\d+", other)
            words, old_words = set(normalized.split()), set(other.split())
            overlap = len(words & old_words) / max(1, len(words | old_words))
            if same_url or (same_numbers and overlap >= 0.75 and SequenceMatcher(None, normalized, other).ratio() > 0.84):
                match = old
                break
        if match:
            match["retrieval_feeds"] = sorted(set(match.get("retrieval_feeds", []) + item.get("retrieval_feeds", [])))
            if len(item.get("summary", "")) > len(match.get("summary", "")):
                match["summary"] = item["summary"]
        else:
            unique.append(dict(item))
    return unique


def parse_rss(xml, limit: int = 10, feed_name: Optional[str] = None, publisher: Optional[str] = None) -> list[dict]:
    root = ET.fromstring(xml)
    items: list[dict] = []
    for item in root.findall(".//item"):
        title = _clean_title(clean_html(item.findtext("title", "")))
        link = item.findtext("link", "").strip()
        if not title or urlparse(link).scheme not in ("https", "http"):
            continue
        source = item.findtext("source", "")
        if not source:
            source = next((node.text or "" for node in item.iter() if node.tag.split("}")[-1].lower() == "source"), "")
        description = item.findtext("description", "")
        items.append({
            "title": title,
            "url": link,
            "published": item.findtext("pubDate", ""),
            "source": source or publisher or urlparse(link).hostname or "",
            "summary": clean_html(description)[:3000],
            "text": "",
            "text_status": "RSS summary only",
            "retrieval_feeds": [feed_name] if feed_name else [],
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "kind": "live",
        })
    return deduplicate(items)[:limit]


def _topic_groups(topic: str) -> list[set[str]]:
    tokens = [t for t in dict.fromkeys(re.findall(r"[\w]+", (topic or "").casefold())) if t not in _TOPIC_STOPWORDS]
    if not tokens:
        tokens = list(dict.fromkeys(re.findall(r"[\w]+", (topic or "").casefold())))
    return [_TOPIC_ALIASES.get(token, {token}) for token in tokens]


def relevance_score(article: dict, topic: str) -> float:
    groups = _topic_groups(topic)
    if not groups:
        return 0.0
    title = article.get("title", "")
    body = title + " " + article.get("summary", "")
    title_hits = 0
    body_hits = 0
    for variants in groups:
        if any(re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", title, re.I) for word in variants):
            title_hits += 1
            body_hits += 1
        elif any(re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", body, re.I) for word in variants):
            body_hits += 1
    return round((body_hits + 0.5 * title_hits) / (1.5 * len(groups)), 4)


def topic_relevant(article: dict, topic: str) -> bool:
    groups = _topic_groups(topic)
    if not groups:
        return False
    text = article.get("title", "") + " " + article.get("summary", "")
    hits = sum(
        any(re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text, re.I) for word in variants)
        for variants in groups
    )
    return hits >= min(2, len(groups))


def unwrap_bing_news_url(url: str) -> tuple[str, bool]:
    parsed = urlparse(url or "")
    if parsed.hostname and parsed.hostname.endswith("bing.com") and "apiclick" in parsed.path:
        target = parse_qs(parsed.query).get("url", [""])[0]
        if target and urlparse(target).scheme in ("http", "https"):
            return target, True
    return url, False


def is_google_news_url(url: str) -> bool:
    parsed = urlparse(url or "")
    return parsed.hostname == "news.google.com" and parsed.path.startswith(("/rss/articles/", "/articles/", "/read/"))


def decode_google_news_url(url: str, timeout: float = 6.0) -> tuple[str, bool]:
    if not is_google_news_url(url) or gnewsdecoder is None:
        return url, False
    try:
        outcome = gnewsdecoder(url, timeout=timeout)
        if isinstance(outcome, dict) and outcome.get("success", outcome.get("status")) and outcome.get("decoded_url"):
            return outcome["decoded_url"], True
    except Exception:
        pass
    return url, False


def decode_google_news_urls(articles: list[dict], timeout: float = 6.0) -> list[dict]:
    updated = [dict(article) for article in articles]
    for item in updated:
        unwrapped, ok = unwrap_bing_news_url(item.get("url", ""))
        if ok:
            item["aggregator_url"] = item["url"]
            item["url"] = unwrapped
            item["url_decoded"] = True
    indexed = [(i, item["url"]) for i, item in enumerate(updated) if is_google_news_url(item.get("url", ""))]
    if not indexed or gnewsdecoder is None:
        return updated
    urls = [url for _, url in indexed]
    decoded_batch = None
    try:
        if len(urls) > 1:
            result = gnewsdecoder(urls, timeout=timeout)
            if isinstance(result, list) and len(result) == len(urls):
                decoded_batch = result
        else:
            single = gnewsdecoder(urls[0], timeout=timeout)
            if isinstance(single, dict):
                decoded_batch = [single]
    except Exception:
        decoded_batch = None
    if decoded_batch is not None:
        for (idx, original), outcome in zip(indexed, decoded_batch):
            if isinstance(outcome, dict) and outcome.get("success", outcome.get("status")) and outcome.get("decoded_url"):
                updated[idx]["aggregator_url"] = original
                updated[idx]["url"] = outcome["decoded_url"]
                updated[idx]["url_decoded"] = True
        return updated
    for idx, original in indexed:
        decoded, ok = decode_google_news_url(original, timeout=timeout)
        if ok:
            updated[idx]["aggregator_url"] = original
            updated[idx]["url"] = decoded
            updated[idx]["url_decoded"] = True
    return updated


def _extract_with_trafilatura(html_content: Optional[str]) -> str:
    if not html_content or trafilatura is None:
        return ""
    try:
        text = trafilatura.extract(html_content, include_comments=False, include_tables=False)
        return (text or "").strip()
    except Exception:
        return ""


def _trafilatura_fetch(url: str, timeout_sec: int) -> Optional[str]:
    if trafilatura is None:
        return None
    try:
        settings_mod = getattr(trafilatura, "settings", None)
        if settings_mod and hasattr(settings_mod, "use_config"):
            cfg = settings_mod.use_config()
            cfg.set("DEFAULT", "DOWNLOAD_TIMEOUT", str(max(1, int(timeout_sec))))
            return trafilatura.fetch_url(url, config=cfg)
        return trafilatura.fetch_url(url)
    except TypeError:
        return trafilatura.fetch_url(url)
    except Exception:
        return None


def article_text(article: dict, scrape_timeout_sec: int = 6) -> dict:
    """Decode aggregator URLs if needed and scrape article text with hard timeout + summary fallback."""
    result = dict(article)
    url = result.get("url", "")
    unwrapped, bing_ok = unwrap_bing_news_url(url)
    if bing_ok:
        result["aggregator_url"] = url
        result["url"] = unwrapped
        result["url_decoded"] = True
        url = unwrapped
    elif is_google_news_url(url):
        decoded, ok = decode_google_news_url(url, timeout=float(scrape_timeout_sec))
        if ok:
            result["aggregator_url"] = url
            result["url"] = decoded
            result["url_decoded"] = True
            url = decoded

    if trafilatura is not None and url:
        downloaded = _trafilatura_fetch(url, scrape_timeout_sec)
        extracted = _extract_with_trafilatura(downloaded)
        if len(extracted) >= 200:
            result.update(
                text=extracted[:20000],
                used_fallback_summary=False,
                text_status="Extracted page text (trafilatura)",
            )
            return result

    try:
        connect_t = min(3, max(1, scrape_timeout_sec))
        response = requests.get(url, headers=BROWSER_HEADERS, timeout=(connect_t, scrape_timeout_sec))
        response.raise_for_status()
        extracted = _extract_with_trafilatura(response.text[:2_000_000])
        if len(extracted) >= 200:
            result.update(
                text=extracted[:20000],
                used_fallback_summary=False,
                text_status="Extracted page text (requests+trafilatura)",
            )
            return result
        result["used_fallback_summary"] = True
        result["text_status"] = "Full text unavailable or paywalled; using headline and RSS summary"
    except requests.RequestException:
        result["used_fallback_summary"] = True
        result["text_status"] = "Publisher unavailable; using headline and RSS summary"
    return result


def normalize_article(
    article: dict,
    max_input_chars: int = 3500,
    source_type: str = "rss",
    article_id: Optional[str] = None,
) -> NormalizedArticle:
    """Build a sentence-indexed NormalizedArticle with fallback summary and clean sentence truncation."""
    title = " ".join((article.get("title") or "").split()) or "Untitled"
    body = (article.get("text") or "").strip()
    summary = (article.get("summary") or "").strip()
    used_fallback = bool(article.get("used_fallback_summary")) or len(body) < 200
    content = summary if used_fallback else body

    # Avoid duplicating the headline if the scraped body begins with it verbatim.
    if content and content.casefold().startswith(title.casefold()):
        content = content[len(title):].lstrip(" \n:-—")

    combined = f"{title}\n{content}".strip() if content else title
    raw_text, truncated = truncate_at_sentence_boundary(combined, max_input_chars)

    # Index sentences: [S1] = title, [S2..Sn] = remaining body/summary sentences.
    lines = raw_text.split("\n", 1)
    first_line = lines[0].strip()
    remainder = lines[1].strip() if len(lines) > 1 else ""
    body_sentences = split_sentences(remainder) if remainder else []
    sentences = [IndexedSentence(index=1, text=first_line)] + [
        IndexedSentence(index=i, text=s) for i, s in enumerate(body_sentences, 2)
    ]

    aid = article_id or article.get("id") or article.get("article_id") or (
        "art_" + hashlib.sha256((article.get("url", "") or title).encode()).hexdigest()[:12]
    )
    return NormalizedArticle(
        article_id=aid,
        source_type="pasted" if source_type == "pasted" else "rss",
        title=title,
        publisher=str(article.get("source") or article.get("publisher") or ""),
        url=str(article.get("url") or ""),
        published_at=str(article.get("published") or article.get("published_at") or ""),
        raw_text=raw_text,
        used_fallback_summary=used_fallback,
        truncated=truncated,
        sentences=sentences,
    )


def normalize_pasted_text(text: str, title: str = "Pasted situation", max_input_chars: int = 3500) -> NormalizedArticle:
    """Normalize pasted text into 1-based IndexedSentences without dropping short prompts."""
    cleaned = (text or "").strip()
    raw_text, truncated = truncate_at_sentence_boundary(cleaned, max_input_chars)
    parts = split_sentences(raw_text)
    sentences = [IndexedSentence(index=i, text=s) for i, s in enumerate(parts, 1)]
    aid = "pasted_" + hashlib.sha256(raw_text.encode()).hexdigest()[:12]
    display_title = title if title and title != "Pasted situation" else (parts[0][:100] if parts else "Pasted situation")
    return NormalizedArticle(
        article_id=aid,
        source_type="pasted",
        title=display_title,
        publisher="Pasted text",
        url="",
        published_at="",
        raw_text=raw_text,
        used_fallback_summary=False,
        truncated=truncated,
        sentences=sentences,
    )


def save_article_snapshot(articles: List[NormalizedArticle], path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [article.model_dump() for article in articles]
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return target


def load_article_snapshot(path) -> List[NormalizedArticle]:
    raw = json.loads(Path(path).read_text())
    items = raw["articles"] if isinstance(raw, dict) and "articles" in raw else raw
    allowed = set(NormalizedArticle.model_fields)
    return [
        NormalizedArticle.model_validate({k: v for k, v in item.items() if k in allowed})
        for item in items
    ]


def _region_params(region: str = "US") -> dict:
    if not region:
        return REGION_PRESETS["US"]
    key = region.strip()
    for candidate in (key, key.upper(), key.title()):
        if candidate in REGION_PRESETS:
            return REGION_PRESETS[candidate]
    return REGION_PRESETS["US"]


def feed_specs(topic: str, days: int, region: str = "US") -> list[dict]:
    params = _region_params(region)
    gnews_query = quote(topic.strip() + " when:" + str(days) + "d")
    gnews_url = (
        "https://news.google.com/rss/search?q=" + gnews_query
        + "&hl=" + params["hl"] + "&gl=" + params["gl"] + "&ceid=" + params["ceid"]
    )
    return [
        {"name": "Google News", "url": gnews_url, "search": True},
        {"name": "Bing News", "url": "https://www.bing.com/news/search?q=" + quote(topic.strip()) + "&format=rss&sortby=date", "search": True},
    ] + [{"name": name, "url": url, "search": False} for name, url in PUBLISHER_FEEDS]


def _fetch_feed(spec: dict, topic: str, days: int) -> tuple[list[dict], dict]:
    try:
        response = requests.get(spec["url"], headers=HEADERS, timeout=(4, 9))
        response.raise_for_status()
        articles = parse_rss(response.content, 100, spec["name"], None if spec["search"] else spec["name"])
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        relevant: list[dict] = []
        for article in articles:
            date = date_value(article["published"])
            if date and date < cutoff:
                continue
            score = relevance_score(article, topic)
            if spec["search"] or topic_relevant(article, topic):
                if spec["search"] and score == 0.0:
                    continue
                article["relevance"] = score
                relevant.append(article)
        return relevant, {"feed": spec["name"], "status": "ok", "retrieved": len(articles), "relevant": len(relevant), "error": ""}
    except (requests.RequestException, ET.ParseError, ValueError) as exc:
        return [], {"feed": spec["name"], "status": "failed", "retrieved": 0, "relevant": 0, "error": str(exc)[:240]}


def diverse_selection(articles: list[dict], limit: int) -> list[dict]:
    buckets: dict[str, list[dict]] = {}
    ranked = sorted(
        articles,
        key=lambda a: (
            a.get("relevance", 0.0),
            date_value(a.get("published", "")) or datetime.min.replace(tzinfo=timezone.utc),
        ),
        reverse=True,
    )
    for article in ranked:
        publisher = (article.get("source") or urlparse(article["url"]).hostname or "Unknown").casefold()
        buckets.setdefault(publisher, []).append(article)
    selected: list[dict] = []
    while buckets and len(selected) < limit:
        for publisher in list(buckets):
            selected.append(buckets[publisher].pop(0))
            if not buckets[publisher]:
                del buckets[publisher]
            if len(selected) == limit:
                break
    return selected


def _scrape_with_deadline(article: dict, scrape_timeout_sec: int) -> dict:
    """Guard each article scrape so a hanging site falls back to RSS summary cleanly."""
    def _invoke():
        try:
            return article_text(article, scrape_timeout_sec)
        except TypeError:
            return article_text(article)

    with ThreadPoolExecutor(max_workers=1) as single_pool:
        future = single_pool.submit(_invoke)
        try:
            return future.result(timeout=scrape_timeout_sec + 1)
        except FuturesTimeoutError:
            fallback = dict(article)
            fallback["used_fallback_summary"] = True
            fallback["text_status"] = "Scrape timed out; using headline and RSS summary"
            return fallback


def search_news_with_report(
    topic: str,
    limit: int = 10,
    days: int = 7,
    progress=None,
    region: str = "US",
    config: Optional[AppConfig] = None,
) -> dict:
    cfg = config or AppConfig()
    if not (topic or "").strip():
        return {"articles": [], "normalized_articles": [], "feeds": [], "publishers": [], "total_candidates": 0, "region": region}
    specs = feed_specs(topic, days, region=region)
    batches: dict[str, list[dict]] = {}
    reports: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        pending = {pool.submit(_fetch_feed, spec, topic, days): spec["name"] for spec in specs}
        for future in as_completed(pending):
            articles, report = future.result()
            batches[report["feed"]] = articles
            reports[report["feed"]] = report
            if progress:
                progress(len(reports), len(specs), report)
    ordered = [spec for spec in specs if not spec["search"]] + [spec for spec in specs if spec["search"]]
    candidates = deduplicate([a for spec in ordered for a in batches.get(spec["name"], [])])
    selected = diverse_selection(candidates, limit)
    selected = decode_google_news_urls(selected, timeout=float(cfg.scrape_timeout_sec))
    with ThreadPoolExecutor(max_workers=6) as pool:
        enriched = list(pool.map(lambda item: _scrape_with_deadline(item, cfg.scrape_timeout_sec), selected))
    normalized = [
        normalize_article(item, max_input_chars=cfg.max_input_chars, source_type="rss")
        for item in enriched
    ]
    return {
        "articles": enriched,
        "normalized_articles": normalized,
        "feeds": [reports[spec["name"]] for spec in specs],
        "publishers": sorted({a["source"] for a in enriched}),
        "total_candidates": len(candidates),
        "region": region,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }


def search_news(topic: str, limit: int = 10, days: int = 7, region: str = "US") -> list[dict]:
    return search_news_with_report(topic, limit, days, region=region)["articles"]
