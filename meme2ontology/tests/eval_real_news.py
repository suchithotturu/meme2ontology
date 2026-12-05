"""Opt-in live Ollama/OpenAI-compatible evaluation runner over tests/fixtures/real_news_v1.json.

Usage (from meme2ontology/):
    python tests/eval_real_news.py --model qwen3.5:9b
    python tests/eval_real_news.py --provider openai_compat --model gpt-4o-mini
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import AppConfig, NormalizedArticle
from src.ontology_loader import load_ontology, load_templates
from src.ontology_extractor import check_ollama_version
from src.graph_matcher import run_article_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Meme2Ontology v1.0 on 15 realistic news snapshot articles.")
    parser.add_argument("--fixture", default=str(ROOT / "tests/fixtures/real_news_v1.json"))
    parser.add_argument("--provider", choices=["ollama", "openai_compat"], default="ollama")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--strict", action="store_true", help="Disable pragmatic leaps (Strict mode).")
    args = parser.parse_args()

    cfg = AppConfig(
        llm_provider=args.provider,
        ollama_base_url=args.ollama_url,
        model_name=args.model,
        allow_pragmatic_leaps=not args.strict,
    )
    if cfg.llm_provider == "ollama":
        ver, warn = check_ollama_version(cfg.ollama_base_url)
        if warn:
            print(f"[WARNING] {warn}")
        elif ver:
            print(f"[INFO] Connected to Ollama v{ver} using model {cfg.model_name}")

    raw = json.loads(Path(args.fixture).read_text())
    ontology = load_ontology()
    templates = load_templates(ontology)

    matched = 0
    skipped = 0
    errors = 0
    expected_hits = 0
    verified_edges = 0
    dropped_edges = 0
    started = perf_counter()

    for entry in raw["articles"]:
        article = NormalizedArticle.model_validate({
            k: v for k, v in entry.items()
            if k in NormalizedArticle.model_fields
        })
        res = run_article_pipeline(article, config=cfg, ontology=ontology, templates=templates)
        if res.status == "matched" and res.winner is not None:
            matched += 1
            actual_tpl = res.winner.template_id
            tier = res.winner.match_tier
        elif res.status == "skipped":
            skipped += 1
            actual_tpl = None
            tier = "none"
        else:
            errors += 1
            actual_tpl = None
            tier = "error"

        if res.graph is not None:
            verified_edges += len(res.graph.edges)
            dropped_edges += res.graph.dropped_ungrounded_count

        ok = (actual_tpl == entry.get("expected_template"))
        if ok:
            expected_hits += 1
        ru_names = [r.template_id for r in res.runner_ups if r.eligible]
        print(
            f"[{'OK' if ok else 'MISS'}] {article.article_id:<24} | beat={entry['beat']:<15} "
            f"| expected={str(entry.get('expected_template')):<20} | actual={str(actual_tpl):<20} "
            f"| tier={tier:<7} | runner_ups={ru_names} | {res.latency_ms:.0f}ms"
        )
        if res.overall_skip_reason:
            print(f"      reason: {res.overall_skip_reason}")

    total_ms = (perf_counter() - started) * 1000
    total = len(raw["articles"])
    total_edges = verified_edges + dropped_edges
    grounding_rate = (verified_edges / total_edges * 100.0) if total_edges else 100.0

    print("\n=== Meme2Ontology v1.0 Real-News Eval Summary ===")
    print(f"Articles:               {total}")
    print(f"Match rate:             {matched}/{total} ({matched / total * 100:.1f}%)")
    print(f"Skip rate:              {skipped}/{total} ({skipped / total * 100:.1f}%)")
    print(f"Extraction errors:      {errors}/{total}")
    print(f"Expected-label match:   {expected_hits}/{total} ({expected_hits / total * 100:.1f}%)")
    print(f"Verbatim grounding:     {verified_edges}/{total_edges} ({grounding_rate:.1f}%)")
    print(f"Total batch latency:    {total_ms:.0f} ms (avg {total_ms / max(1, total):.0f} ms/article)")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
