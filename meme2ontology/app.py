"""Meme2Ontology v1.0 — Local-LLM news-to-meme app.

Run from any directory: streamlit run /path/to/meme2ontology/app.py
"""
import hashlib
import json
from pathlib import Path
import streamlit as st
from src.models import (
    AppConfig, ArticlePipelineResult, MODEL_PRESETS,
    NormalizedArticle, ROOT, TemplateCandidate,
)
from src.ontology_loader import load_ontology, load_templates
from src.ontology_extractor import DEFAULT_EXTRACTION_RULES, available_models, check_ollama_version
from src.graph_matcher import run_article_pipeline
from src.news_retrieval import normalize_pasted_text, search_news_with_report
from src.renderer import captions_for, render
from src.evaluation import save_run

st.set_page_config(page_title="Meme2Ontology · v1.0", page_icon="🧬", layout="wide")
st.markdown(
    """<style>
.stApp {background: #0d1424;} [data-testid="stSidebar"] {background:#131d32;}
.block-container {padding-top:2.2rem; max-width:1440px;}
h1 {letter-spacing:-.055em;} h2,h3 {letter-spacing:-.025em;}
.eyebrow {color:#a6a5ff;font-size:14px;font-weight:700;letter-spacing:.13em;}
.lede {font-size:17px;color:#b9c5db;max-width:860px;line-height:1.55;}
.badge {display:inline-block;padding:3px 10px;border-radius:999px;font-size:12px;font-weight:700;margin-right:6px;}
.badge-strong {background:#163d33;color:#7ef0c7;border:1px solid #2b7a64;}
.badge-playful {background:#2b2350;color:#cbb8ff;border:1px solid #6b58b8;}
.badge-fallback {background:#3d2f17;color:#ffd082;border:1px solid #8a6427;}
.badge-skip {background:#242e44;color:#aebcd4;border:1px solid #3f4e6d;}
.notice {border:1px solid #34415c;border-radius:12px;padding:16px 20px;background:#151f34;margin:14px 0;}
div[data-testid="stMetric"] {background:#172238;padding:16px;border:1px solid #30405e;border-radius:12px;}
.stButton>button[kind="primary"] {background:#6862f3;border-color:#6862f3;}
</style>""",
    unsafe_allow_html=True,
)
st.markdown('<div class="eyebrow">MEME2ONTOLOGY / V1.0</div>', unsafe_allow_html=True)
st.title("Same structure. Different story.")
st.markdown(
    '<p class="lede">Scan live RSS news or paste text, extract a single-pass verbatim-grounded narrative graph via local LLM, and match declaratively against meme templates with receipts and clean skips.</p>',
    unsafe_allow_html=True,
)

ontology = load_ontology()
library = load_templates(ontology)
by_id = {t.template_id: t for t in library}


@st.cache_data(ttl=20, show_spinner=False)
def cached_ollama_status(base_url: str):
    ver, warn = check_ollama_version(base_url)
    models = available_models(base_url)
    return ver, warn, models


with st.sidebar:
    st.markdown("### Model & Extraction")
    provider = st.selectbox("Provider", ["ollama", "openai_compat"], index=0, key="v1_provider")
    ollama_url = st.text_input("Ollama URL", value="http://localhost:11434", key="v1_ollama_url") if provider == "ollama" else "http://localhost:11434"
    ollama_ver, ollama_warn, detected_models = cached_ollama_status(ollama_url) if provider == "ollama" else (None, None, [])

    model_choices = list(dict.fromkeys(MODEL_PRESETS + detected_models + ["Custom..."]))
    selected_model = st.selectbox("Model", model_choices, index=0, key="v1_model_select")
    if selected_model == "Custom...":
        model_name = st.text_input("Custom model name", value="qwen3.5:9b", key="v1_model_custom").strip() or "qwen3.5:9b"
    else:
        model_name = selected_model

    if provider == "ollama":
        if ollama_warn:
            st.warning(ollama_warn)
        elif ollama_ver:
            st.caption(f"Ollama v{ollama_ver} connected · {len(detected_models)} local model(s) detected")
        else:
            st.caption("Ollama daemon not detected at configured URL. Start Ollama and click Refresh.")
        if st.button("Refresh local models", key="v1_refresh_models"):
            cached_ollama_status.clear()
            st.rerun()
    else:
        st.caption("Uses LLM_BASE_URL and LLM_API_KEY environment variables with JSON schema output.")

    st.divider()
    st.markdown("### Matching Mode")
    matching_mode = st.radio(
        "Mode",
        ["Playful (Default)", "Strict"],
        index=0,
        key="v1_matching_mode",
        help="Playful allows pragmatic leaps for humor and higher recall. Strict requires every required edge to be explicitly stated.",
    )
    allow_pragmatic = matching_mode == "Playful (Default)"

    st.divider()
    st.markdown("### Fast-Scan Budget")
    max_input_chars = st.slider(
        "Fast-Scan Character Budget",
        min_value=1500,
        max_value=12000,
        value=3500,
        step=500,
        key="v1_max_chars",
        help="Long scraped articles are cleanly truncated at the last sentence boundary within this character budget.",
    )
    st.divider()
    with st.expander("Edit extraction rules prompt", expanded=False):
        st.caption("Edit the slim extraction rules live. Types and predicates still load dynamically from ontology/schema.json.")
        if "v1_custom_rules" not in st.session_state:
            st.session_state["v1_custom_rules"] = DEFAULT_EXTRACTION_RULES
        custom_rules_text = st.text_area(
            "Extraction rules",
            key="v1_custom_rules",
            height=200,
            label_visibility="collapsed",
        )
        if st.button("Reset rules to default", key="v1_reset_rules"):
            st.session_state["v1_custom_rules"] = DEFAULT_EXTRACTION_RULES
            st.rerun()
    st.divider()
    st.markdown(f"**{len(library)} templates · {len(ontology.entity_types)} entity types · {len(ontology.predicates)} predicates**")
    st.caption("Single source of truth: ontology/schema.json + ontology/templates.json.")


def current_config() -> AppConfig:
    return AppConfig(
        llm_provider=provider,
        ollama_base_url=ollama_url,
        model_name=model_name,
        max_input_chars=max_input_chars,
        allow_pragmatic_leaps=allow_pragmatic,
        custom_rules_prompt=custom_rules_text.strip() or None,
    )


def _badge_html(text: str, css_class: str) -> str:
    return f'<span class="badge {css_class}">{text}</span>'


def _render_receipts(candidate: TemplateCandidate, article: NormalizedArticle) -> None:
    st.markdown("**Role bindings**")
    st.dataframe(
        [{"Role": role, "Display label": ent.display_label, "Type": ent.type, "Canonical": ent.canonical_name}
         for role, ent in candidate.role_bindings.items()],
        hide_index=True,
        use_container_width=True,
    )
    sentence_map = {s.index: s.text for s in article.sentences}
    st.markdown("**Source sentence receipts**")
    rows = []
    for item in candidate.matched_required + candidate.matched_optional:
        edge = item.edge
        src = candidate.role_bindings.get(item.constraint.source)
        tgt = candidate.role_bindings.get(item.constraint.target)
        cmp_ent = candidate.role_bindings.get(item.constraint.comparison) if item.constraint.comparison else None
        rel_str = f"{src.display_label if src else edge.source_id} {edge.relation} {tgt.display_label if tgt else edge.target_id}"
        if cmp_ent:
            rel_str += f" (over {cmp_ent.display_label})"
        anchored = " ".join(f"[S{i}] {sentence_map[i]}" for i in edge.sentence_ids if i in sentence_map)
        rows.append({
            "Edge": rel_str,
            "Tier": edge.support_tier,
            "Attribution": edge.attribution or "narrator",
            "Source sentence(s)": anchored or edge.quote,
            "Model note / quote": edge.quote,
        })
    if rows:
        st.dataframe(rows, hide_index=True, use_container_width=True)


def render_matched_card(res: ArticlePipelineResult, prefix: str) -> None:
    winner = res.winner
    assert winner is not None
    template = by_id[winner.template_id]
    article = res.article
    uid = f"{prefix}_{article.article_id}_{winner.template_id}"

    with st.container(border=True):
        badges = _badge_html(
            "Strong Match" if winner.match_tier == "strong" else "Playful Leap",
            "badge-strong" if winner.match_tier == "strong" else "badge-playful",
        )
        if article.used_fallback_summary:
            badges += _badge_html("Headline/Summary Only", "badge-fallback")
        st.markdown(badges, unsafe_allow_html=True)
        st.markdown(f"### {article.title}")
        meta = " · ".join(p for p in [article.publisher, article.published_at, f"{res.latency_ms:.0f} ms"] if p)
        if meta:
            st.caption(meta)
        if article.url:
            st.link_button("Read source", article.url)

        col_img, col_info = st.columns([1.05, 1.0])
        with col_img:
            default_caps = captions_for(winner, template)
            png_bytes = render(template, default_caps)
            st.image(png_bytes, use_container_width=True)
            st.download_button(
                "Download meme PNG",
                png_bytes,
                file_name=f"{article.article_id}_{template.template_id}.png",
                mime="image/png",
                key=f"dl_{uid}",
            )
            st.caption(template.attribution)

        with col_info:
            st.markdown(f"**Winner:** {winner.template_name}")
            st.caption(winner.diagnostic_reason)
            with st.expander("Source receipts", expanded=True):
                _render_receipts(winner, article)

            with st.expander("Customize captions & re-render", expanded=False):
                custom_caps = {
                    slot: st.text_input(f"Slot: {slot}", value=val, key=f"cap_{uid}_{slot}", max_chars=80)
                    for slot, val in default_caps.items()
                }
                if custom_caps != default_caps:
                    custom_png = render(template, custom_caps)
                    st.image(custom_png, use_container_width=True)
                    st.download_button(
                        "Download custom PNG",
                        custom_png,
                        file_name=f"{article.article_id}_{template.template_id}_custom.png",
                        mime="image/png",
                        key=f"dl_custom_{uid}",
                    )

            inspect_more = st.toggle("Inspect Runner-Ups & Graph", value=False, key=f"inspect_{uid}")
            if inspect_more:
                if res.runner_ups:
                    st.markdown("**Runner-Ups & Near-Misses**")
                    for ru in res.runner_ups:
                        if ru.eligible:
                            ru_tpl = by_id[ru.template_id]
                            st.markdown(f"- **{ru.template_name}** ({ru.match_tier}) — {ru.diagnostic_reason}")
                            st.image(render(ru_tpl, captions_for(ru, ru_tpl)), width=320)
                        else:
                            st.markdown(f"- **{ru.template_name}** (near-miss) — {ru.diagnostic_reason}")
                else:
                    st.caption("No eligible runner-ups or qualifying near-misses.")
                if res.graph is not None:
                    st.markdown("**Extracted NarrativeGraph JSON**")
                    st.json(res.graph.model_dump())


def render_results_bundle(results: list[ArticlePipelineResult], prefix: str) -> None:
    matched = [r for r in results if r.status == "matched" and r.winner is not None]
    skipped = [r for r in results if r.status != "matched" or r.winner is None]

    m1, m2, m3 = st.columns(3)
    m1.metric("Articles scanned", len(results))
    m2.metric("Matched memes", len(matched))
    m3.metric("Skipped / errors", len(skipped))

    if matched:
        st.markdown("## Matched Memes")
        for res in matched:
            render_matched_card(res, prefix)
    else:
        st.info("No articles matched a template under the current mode. Inspect the Skipped drawer below for exact diagnostics.")

    if skipped:
        with st.expander(f"Skipped ({len(skipped)})", expanded=not bool(matched)):
            for idx, res in enumerate(skipped):
                art = res.article
                reason = res.overall_skip_reason or res.error_message or "Skipped"
                tag = " · Headline/Summary Only" if art.used_fallback_summary else ""
                st.markdown(f"**{art.title}** ({art.publisher or art.source_type}{tag})")
                st.caption(f"{reason} · {res.latency_ms:.0f} ms")
                if art.url:
                    st.markdown(f"[Read source]({art.url})")
                with st.expander(f"Inspect graph & sentences · {art.article_id}", expanded=False):
                    if res.runner_ups:
                        st.caption("Closest near-miss: " + "; ".join(f"{r.template_name}: {r.diagnostic_reason}" for r in res.runner_ups))
                    if res.graph is not None:
                        st.json(res.graph.model_dump())
                    elif res.error_message:
                        st.error(res.error_message)
                if idx + 1 < len(skipped):
                    st.divider()


news_tab, paste_tab, library_tab, method_tab = st.tabs(
    ["News matches", "Paste a situation", "Template library", "How it works"]
)

with news_tab:
    with st.form("news_search"):
        c1, c2, c3, c4 = st.columns([2.6, 0.9, 0.9, 1.0])
        topic = c1.text_input("Search recent news", placeholder="DMK Congress delimitation, AI layoffs…", value="AI companies")
        region = c2.selectbox("Region", ["US", "IN", "GB", "Global"], index=0, key="news_region")
        limit = c3.number_input("Articles", min_value=1, max_value=20, value=10)
        days = c4.selectbox("Look back", [7, 30, 90], format_func=lambda d: f"{d} days")
        submitted = st.form_submit_button("Scan live news", type="primary")

    if submitted and topic.strip():
        cfg = current_config()
        try:
            with st.spinner("Fetching 6 RSS feeds, decoding publisher URLs, and scraping articles…"):
                bar = st.progress(0.0, text=f"Querying 6 feeds ({region})…")
                def _on_feed(done, total, rep):
                    bar.progress(done / total, text=f"{done}/{total} feeds · {rep['feed']} ({rep['status']})")
                report = search_news_with_report(topic, int(limit), int(days), progress=_on_feed, region=region, config=cfg)
                bar.empty()

            articles: list[NormalizedArticle] = report["normalized_articles"]
            results: list[ArticlePipelineResult] = []
            if articles:
                scan_bar = st.progress(0.0, text=f"Extracting narrative graphs with {cfg.model_name}…")
                for i, art in enumerate(articles):
                    results.append(run_article_pipeline(art, config=cfg, ontology=ontology, templates=library))
                    scan_bar.progress((i + 1) / len(articles), text=f"Processed {i + 1}/{len(articles)} articles")
                scan_bar.empty()

            # Replace previous search state completely so queries never append or bleed.
            st.session_state["v1_news_results"] = [r.model_dump() for r in results]
            st.session_state["v1_news_report"] = report
            st.session_state["v1_news_query"] = f"{topic} ({region})"
        except Exception as exc:
            st.error(f"Live scan failed: {exc}")

    stored_raw = st.session_state.get("v1_news_results")
    stored_report = st.session_state.get("v1_news_report")
    if stored_raw is not None:
        h_left, h_right = st.columns([4, 1])
        ok_feeds = sum(f["status"] == "ok" for f in stored_report["feeds"]) if stored_report else 0
        total_feeds = len(stored_report["feeds"]) if stored_report else 0
        h_left.caption(
            f"Query: {st.session_state.get('v1_news_query', '')} · {ok_feeds}/{total_feeds} feeds responded · "
            f"{len(stored_report.get('publishers', [])) if stored_report else 0} publishers"
        )
        if h_right.button("Clear results", key="v1_clear_news"):
            st.session_state.pop("v1_news_results", None)
            st.session_state.pop("v1_news_report", None)
            st.rerun()
        if stored_report:
            with st.expander("Search coverage and feed status", expanded=False):
                st.dataframe(stored_report["feeds"], hide_index=True, use_container_width=True)
        parsed_results = [ArticlePipelineResult.model_validate(item) for item in stored_raw]
        render_results_bundle(parsed_results, prefix="rss")
    else:
        st.markdown(
            '<div class="notice">Enter a topic above and click <b>Scan live news</b> to fetch 6 RSS feeds, extract grounded narrative graphs via your local LLM, and render matched memes.</div>',
            unsafe_allow_html=True,
        )

with paste_tab:
    st.markdown("### Test pasted text or a single article")
    sample_prompt = "DMK voted alongside BJP on the delimitation bill instead of its longtime coalition ally Congress."
    with st.form("paste_form"):
        pasted_title = st.text_input("Optional headline", value="", placeholder="Leave blank to use first sentence")
        pasted_text = st.text_area("Paste headline, excerpt, or full article", value=sample_prompt, height=160, max_chars=20000)
        run_paste = st.form_submit_button("Extract and match", type="primary")

    if run_paste and pasted_text.strip():
        cfg = current_config()
        article = normalize_pasted_text(pasted_text, title=pasted_title.strip() or "Pasted situation", max_input_chars=cfg.max_input_chars)
        with st.spinner(f"Extracting narrative graph with {cfg.model_name}…"):
            res = run_article_pipeline(article, config=cfg, ontology=ontology, templates=library)
        st.session_state["v1_paste_result"] = res.model_dump()

    if st.session_state.get("v1_paste_result"):
        paste_res = ArticlePipelineResult.model_validate(st.session_state["v1_paste_result"])
        render_results_bundle([paste_res], prefix="paste")
        if st.button("Save run JSON locally", key="v1_save_paste"):
            out_path = save_run({"config": current_config().model_dump(), "result": paste_res.model_dump()})
            st.success(f"Saved: {out_path}")

with library_tab:
    st.caption("Adding a new meme template only requires adding an entry to ontology/templates.json and a PNG/JPG asset—zero Python changes.")
    for tpl in library:
        left, right = st.columns([1, 2])
        with left:
            img_path = ROOT / tpl.image_path
            if img_path.is_file():
                st.image(str(img_path), use_container_width=True)
        with right:
            st.markdown(f"### {tpl.name} (`{tpl.template_id}`)")
            st.write(tpl.abstract_description)
            st.caption(tpl.attribution)
            with st.expander("Template definition (ontology/templates.json)"):
                st.json(tpl.model_dump())
        st.divider()

with method_tab:
    st.markdown("### Meme2Ontology v1.0 Pipeline")
    st.markdown(
        """1. **Stage 0 (RSS + Fast-Scan Normalization):** Concurrent 6-feed RSS retrieval with Google News & Bing URL unwrapping, `trafilatura` scraping (6s timeout), never-drop fallback to headline + RSS summary, sentence-boundary truncation, and 1-based `[S#]` indexing.
2. **Stage 1 (Single-Pass Local-LLM Extraction):** Template-blind Ollama `/api/chat` structured extraction with dynamic JSON schema enums injected straight from `ontology/schema.json`. Post-extraction verifies entity canonicalization, `<= 6`-word `display_label`s, ontology endpoint rules, and verbatim substring quotes (with at most 1 targeted repair if parse fails or >50% edges fail).
3. **Stage 2 (Exact Injective Matching):** Exhaustive type-checked injective backtracking over declarative templates in `ontology/templates.json` with 4 hard gates: all required edges present, Strict/Playful mode gate, Playful Anchor Cap (>=1 explicit edge), and Contradiction Block (negated edges always veto).
4. **Stage 3 (Deterministic Rendering):** Word-wrapping and font-size downscaling maps each bound role's `<= 6`-word `display_label` into template slots without overflow."""
    )
    with st.expander("Single Source of Truth: ontology/schema.json"):
        st.json(ontology.model_dump())
