"""Stage 1 reusable EDA script for ATAI HS26 conversational agent datasets.

Inspects:
  1. Legal/course PDFs (primary_doc.pdf, fallback_doc.pdf, script.pdf) via PyMuPDF
     including span/font/superscript recovery check (e.g. 10^25 in Article 51(2)).
  2. Knowledge graph (graph.nt) predicate frequencies, entity/movie counts,
     missing predicates (P2047 duration, P570 death date), and noisy genre degree.
  3. Tabular CSVs (item_ratings, user_ratings, plots, user_comments), including
     runtime mentions in plots.csv.

Outputs:
  - artifacts/eda/eda_summary.json (full structured digest)
  - artifacts/eda/eda_overview.png (compact visual diagnostics)
  - <= 2 KB text summary to stdout
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf  # PyMuPDF
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAG_DIR = ROOT / "old" / "additional_files" / "rag_docs"
DATA_DIR = ROOT / "data" / "space_mounts" / "atai-hs26" / "dataset"
OUT_DIR = ROOT / "artifacts" / "eda"

NT_TRIPLE_RE = re.compile(r"^<([^>]+)>\s+<([^>]+)>\s+(.+?)\s+\.\s*$")
URI_OBJ_RE = re.compile(r"^<([^>]+)>$")
LIT_OBJ_RE = re.compile(r'^"((?:[^"\\]|\\.)*)"')


def extract_page_with_superscripts(page: pymupdf.Page) -> tuple[str, list[dict]]:
    """Extract text preserving line breaks and detecting superscripts via span flags/baseline."""
    data = page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)
    lines_out: list[str] = []
    sup_samples: list[dict] = []

    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            if not spans:
                continue
            sizes = [s["size"] for s in spans if s["text"].strip()]
            med_size = float(np.median(sizes)) if sizes else 10.0
            parts: list[str] = []
            prev_span = None
            for s in spans:
                txt = s["text"]
                if not txt:
                    continue
                stripped = txt.strip()
                is_flag_sup = bool(s["flags"] & 1)
                is_geom_sup = False
                if prev_span is not None and stripped and s["size"] < prev_span["size"] * 0.85:
                    # Baseline significantly raised above previous span's bottom
                    prev_mid = 0.5 * (prev_span["bbox"][1] + prev_span["bbox"][3])
                    cur_mid = 0.5 * (s["bbox"][1] + s["bbox"][3])
                    if cur_mid < prev_mid - prev_span["size"] * 0.15:
                        is_geom_sup = True

                is_sup = (is_flag_sup or is_geom_sup) and bool(stripped)
                prev_txt = parts[-1].rstrip() if parts else ""
                if (
                    is_sup
                    and stripped.isdigit()
                    and prev_txt.endswith("10")
                    and len(stripped) <= 3
                ):
                    parts.append(f"^{stripped}")
                    sup_samples.append({
                        "prev": prev_txt[-20:],
                        "sup": stripped,
                        "size": round(s["size"], 2),
                        "med": round(med_size, 2),
                        "flag": is_flag_sup,
                        "geom": is_geom_sup,
                    })
                else:
                    parts.append(txt)
                if stripped:
                    prev_span = s
            line_str = "".join(parts).strip()
            if line_str:
                lines_out.append(line_str)
    return "\n".join(lines_out), sup_samples


def inspect_pdfs() -> tuple[dict, list[int]]:
    pdf_stats: dict = {}
    script_page_lens: list[int] = []

    # 1. Primary doc: EU AI Act
    p_path = RAG_DIR / "primary_doc.pdf"
    t0 = time.perf_counter()
    doc = pymupdf.open(p_path)
    p_pages_text = []
    sup_hits = []
    dims = []
    for i, pg in enumerate(doc, 1):
        dims.append([round(pg.rect.width, 1), round(pg.rect.height, 1)])
        txt, sups = extract_page_with_superscripts(pg)
        p_pages_text.append(txt)
        for s in sups:
            s["page"] = i
            sup_hits.append(s)
    full_p = "\n".join(p_pages_text)
    art_headers = re.findall(r"(?m)^Article\s+(\d+)\s*$", full_p)
    art_headers_inline = re.findall(r"(?m)^Article\s+(\d+)\b", full_p)
    chapter_headers = re.findall(r"(?m)^CHAPTER\s+([IVXLCDM]+)\b", full_p)
    section_headers = re.findall(r"(?m)^SECTION\s+(\d+)\b", full_p)
    annex_headers = re.findall(r"(?m)^ANNEX\s+([IVXLCDM]+)\s*$", full_p)
    recital_starts = re.findall(r"(?m)^\((\d{1,3})\)\s*$", full_p)
    recital_inline = re.findall(r"(?m)^\((\d{1,3})\)\s+[A-Z]", full_p)
    # Check Article 51(2) line around floating point
    art51_ctx = ""
    for m in re.finditer(r"floating.{0,120}", full_p, re.I | re.S):
        if "10" in m.group(0):
            art51_ctx = m.group(0).replace("\n", " ")[:140]
            break
    pdf_stats["primary_doc.pdf"] = {
        "pages": len(doc),
        "toc_entries": len(doc.get_toc()),
        "page_dims_sample": dims[:3],
        "total_chars": len(full_p),
        "total_lines": full_p.count("\n") + 1,
        "repl_chars": full_p.count("\ufffd"),
        "article_exact_headers": len(art_headers),
        "article_unique_exact": sorted({int(x) for x in art_headers})[-5:] if art_headers else [],
        "article_inline_headers": len(art_headers_inline),
        "chapters": chapter_headers[:15],
        "sections_count": len(section_headers),
        "annex_exact_headers": annex_headers,
        "recital_standalone": len(recital_starts),
        "recital_inline": len(recital_inline),
        "has_10_pow_25": "10^25" in full_p,
        "sup_10_hits": sup_hits[:8],
        "art51_sample": art51_ctx,
        "parse_sec": round(time.perf_counter() - t0, 2),
    }
    doc.close()

    # 2. Fallback doc: Magnifica Humanitas
    f_path = RAG_DIR / "fallback_doc.pdf"
    t0 = time.perf_counter()
    doc = pymupdf.open(f_path)
    f_dims = [[round(pg.rect.width, 1), round(pg.rect.height, 1)] for pg in doc]
    full_f = "\n".join(pg.get_text("text") for pg in doc)
    para_nums_inline = [int(x) for x in re.findall(r"(?m)^(\d{1,3})\.\s+[A-Z\u201c\u2018\"']", full_f)]
    para_nums_any = [int(x) for x in re.findall(r"(?m)^(\d{1,3})\.\s+\S", full_f)]
    has_178 = bool(re.search(r"(?m)^178\.\s+", full_f))
    # Find sequential body paragraphs starting from 1
    expected = 1
    seq_found = []
    for n in para_nums_any:
        if n == expected:
            seq_found.append(n)
            expected += 1
    p178_ctx = ""
    m178 = re.search(r"(?m)^178\.\s+.*", full_f)
    if m178:
        start = m178.start()
        p178_ctx = full_f[start : start + 220].replace("\n", " ")
    pdf_stats["fallback_doc.pdf"] = {
        "pages": len(doc),
        "toc_entries": len(doc.get_toc()),
        "page_dims_sample": f_dims[:3],
        "total_chars": len(full_f),
        "repl_chars": full_f.count("\ufffd"),
        "para_inline_count": len(para_nums_inline),
        "para_any_count": len(para_nums_any),
        "sequential_body_paras_1_to": len(seq_found),
        "max_para_num": max(para_nums_any) if para_nums_any else 0,
        "has_178_line_start": has_178,
        "has_rare_earths": "rare earths" in full_f.lower(),
        "p178_sample": p178_ctx,
        "parse_sec": round(time.perf_counter() - t0, 2),
    }
    doc.close()

    # 3. Complementary doc: script.pdf (text only)
    s_path = RAG_DIR / "script.pdf"
    t0 = time.perf_counter()
    doc = pymupdf.open(s_path)
    empty_pages = 0
    short_pages = 0
    repl = 0
    total_chars = 0
    toc = doc.get_toc()
    for pg in doc:
        txt = pg.get_text("text").strip()
        n = len(txt)
        script_page_lens.append(n)
        total_chars += n
        repl += txt.count("\ufffd")
        if n == 0:
            empty_pages += 1
        elif n < 80:
            short_pages += 1
    pdf_stats["script.pdf"] = {
        "pages": len(doc),
        "toc_entries": len(toc),
        "toc_sample": [[lvl, title[:50], p] for lvl, title, p in toc[:8]],
        "total_chars": total_chars,
        "empty_pages": empty_pages,
        "short_pages_lt80": short_pages,
        "median_chars_per_page": int(np.median(script_page_lens)) if script_page_lens else 0,
        "repl_chars": repl,
        "parse_sec": round(time.perf_counter() - t0, 2),
    }
    doc.close()
    return pdf_stats, script_page_lens


def inspect_kg() -> tuple[dict, Counter, list[int]]:
    t0 = time.perf_counter()
    nt_path = DATA_DIR / "graph.nt"
    pred_counts: Counter = Counter()
    labels: dict[str, str] = {}
    film_types = {
        "http://www.wikidata.org/entity/Q11424",
        "http://www.wikidata.org/entity/Q202866",
        "http://www.wikidata.org/entity/Q506240",
        "http://www.wikidata.org/entity/Q29168811",
        "http://www.wikidata.org/entity/Q24862",
        "http://www.wikidata.org/entity/Q17517379",
    }
    movies: set[str] = set()
    movie_genres: dict[str, set[str]] = defaultdict(set)
    movie_tags: Counter = Counter()
    subjects: set[str] = set()
    total_lines = 0
    unparsed = 0
    p_p31 = "http://www.wikidata.org/prop/direct/P31"
    p_p136 = "http://www.wikidata.org/prop/direct/P136"
    p_label = "http://www.w3.org/2000/01/rdf-schema#label"
    p_tag = "http://ddis.ch/atai/tag"

    with open(nt_path, "r", encoding="utf-8") as f:
        for line in f:
            total_lines += 1
            m = NT_TRIPLE_RE.match(line)
            if not m:
                unparsed += 1
                continue
            s, p, o = m.group(1), m.group(2), m.group(3)
            pred_counts[p] += 1
            subjects.add(s)
            if p == p_p31:
                om = URI_OBJ_RE.match(o)
                if om and om.group(1) in film_types:
                    movies.add(s)
            elif p == p_p136:
                om = URI_OBJ_RE.match(o)
                if om:
                    movie_genres[s].add(om.group(1))
            elif p == p_tag:
                movie_tags[s] += 1
            elif p == p_label and s.startswith("http://www.wikidata.org/prop/direct/"):
                lm = LIT_OBJ_RE.match(o)
                if lm and s not in labels:
                    labels[s] = lm.group(1)

    genre_degrees = [len(movie_genres[m]) for m in movies]
    horror_uri = "http://www.wikidata.org/entity/Q200092"
    horror_movies = [m for m in movies if horror_uri in movie_genres[m]]
    horror_multi = sum(1 for m in horror_movies if len(movie_genres[m]) >= 5)

    def short_p(uri: str) -> str:
        tail = uri.rsplit("/", 1)[-1].rsplit("#", 1)[-1]
        lbl = labels.get(uri)
        return f"{tail} ({lbl})" if lbl else tail

    top_preds = [[short_p(p), c] for p, c in pred_counts.most_common(15)]
    duration_preds = [
        [short_p(p), c]
        for p, c in pred_counts.items()
        if any(k in (labels.get(p, "").lower()) for k in ("durat", "time", "length", "death", "die", "birth", "award", "imdb", "box office"))
    ]
    kg_stats = {
        "total_triples": total_lines,
        "unparsed_lines": unparsed,
        "unique_subjects": len(subjects),
        "unique_predicates": len(pred_counts),
        "typed_film_entities": len(movies),
        "movies_with_tags": sum(1 for m in movies if movie_tags[m] > 0),
        "genre_degree_median": float(np.median(genre_degrees)) if genre_degrees else 0.0,
        "genre_degree_p95": float(np.percentile(genre_degrees, 95)) if genre_degrees else 0.0,
        "genre_degree_max": max(genre_degrees) if genre_degrees else 0,
        "horror_movies_total": len(horror_movies),
        "horror_movies_with_5plus_genres": horror_multi,
        "p2047_duration_triples": pred_counts.get("http://www.wikidata.org/prop/direct/P2047", 0),
        "p570_death_triples": pred_counts.get("http://www.wikidata.org/prop/direct/P570", 0),
        "top_15_predicates": top_preds,
        "selected_temporal_predicates": sorted(duration_preds, key=lambda x: -x[1])[:12],
        "scan_sec": round(time.perf_counter() - t0, 2),
    }
    return kg_stats, Counter({short_p(p): c for p, c in pred_counts.most_common(12)}), genre_degrees


def inspect_csvs() -> dict:
    out: dict = {}
    # item_ratings
    ir_vals = []
    with open(DATA_DIR / "item_ratings.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                ir_vals.append(float(r["rating"]))
            except (ValueError, KeyError):
                pass
    out["item_ratings.csv"] = {
        "rows": len(ir_vals),
        "min": min(ir_vals) if ir_vals else None,
        "median": round(float(np.median(ir_vals)), 3) if ir_vals else None,
        "max": max(ir_vals) if ir_vals else None,
    }

    # user_ratings
    ur_rows = 0
    ur_users: set[str] = set()
    ur_items: set[str] = set()
    with open(DATA_DIR / "user_ratings.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ur_rows += 1
            ur_users.add(r["user_id"])
            ur_items.add(r["item_id"])
    out["user_ratings.csv"] = {
        "rows": ur_rows,
        "unique_users": len(ur_users),
        "unique_items": len(ur_items),
    }

    # plots.csv
    runtime_rx = re.compile(r"\b(\d{2,3})\s*(?:-\s*)?(?:min(?:ute)?s?)\b", re.I)
    p_rows = 0
    p_empty = 0
    p_runtime_hits = 0
    p_lens = []
    with open(DATA_DIR / "plots.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p_rows += 1
            txt = (r.get("plot") or "").strip()
            if not txt:
                p_empty += 1
                continue
            p_lens.append(len(txt))
            if runtime_rx.search(txt):
                p_runtime_hits += 1
    out["plots.csv"] = {
        "rows": p_rows,
        "empty": p_empty,
        "median_chars": int(np.median(p_lens)) if p_lens else 0,
        "rows_mentioning_minutes": p_runtime_hits,
    }

    # user_comments.csv
    uc_rows = 0
    uc_items: set[str] = set()
    uc_sent: Counter = Counter()
    with open(DATA_DIR / "user_comments.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            uc_rows += 1
            uc_items.add(r["index"])
            uc_sent[r.get("sentiment", "")] += 1
    out["user_comments.csv"] = {
        "rows": uc_rows,
        "unique_items": len(uc_items),
        "sentiment_counts": dict(uc_sent),
    }
    return out


def make_plot(pdf_stats: dict, script_lens: list[int], top_preds: Counter, genre_degrees: list[int]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.suptitle("ATAI HS26 Dataset EDA Overview", fontsize=14, fontweight="bold")

    # 1. PDF total characters
    ax = axes[0, 0]
    names = [
        f"EU AI Act\n(primary, {pdf_stats['primary_doc.pdf']['pages']} pg)",
        f"Magnifica Humanitas\n(fallback, {pdf_stats['fallback_doc.pdf']['pages']} pg)",
        f"Course Script\n(complementary, {pdf_stats['script.pdf']['pages']} pg)",
    ]
    vals = [
        pdf_stats["primary_doc.pdf"]["total_chars"] / 1e3,
        pdf_stats["fallback_doc.pdf"]["total_chars"] / 1e3,
        pdf_stats["script.pdf"]["total_chars"] / 1e3,
    ]
    bars = ax.bar(names, vals, color=["#2563eb", "#059669", "#94a3b8"])
    ax.set_ylabel("Extracted text (thousands of chars)")
    ax.set_title("RAG Corpus Text Volume by Tier")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 15, f"{v:.0f}K", ha="center", fontsize=9)

    # 2. script.pdf page char length distribution
    ax = axes[0, 1]
    clipped = [min(x, 6000) for x in script_lens]
    ax.hist(clipped, bins=30, color="#64748b", edgecolor="white")
    ax.axvline(80, color="#dc2626", linestyle="--", label="Sparse page (<80 chars)")
    ax.set_xlabel("Characters per page (clipped at 6000)")
    ax.set_ylabel("Page count")
    ax.set_title(f"Course Script Page Density (n={len(script_lens)})")
    ax.legend(fontsize=8)

    # 3. Top KG predicates
    ax = axes[1, 0]
    items = list(top_preds.most_common(12))[::-1]
    ax.barh([k[:28] for k, _ in items], [v / 1e3 for _, v in items], color="#0f766e")
    ax.set_xlabel("Triples (thousands)")
    ax.set_title("Top 12 Predicates in graph.nt")
    ax.tick_params(axis="y", labelsize=8)

    # 4. Movie genre degree histogram
    ax = axes[1, 1]
    max_bin = min(max(genre_degrees) if genre_degrees else 10, 14)
    ax.hist([min(g, max_bin) for g in genre_degrees], bins=range(0, max_bin + 2), align="left", color="#d97706", edgecolor="white")
    ax.axvline(5, color="#dc2626", linestyle="--", label="High multi-genre (>=5)")
    ax.set_xlabel("Number of P136 genres per film (clipped at 14)")
    ax.set_ylabel("Film count")
    ax.set_title("Film Genre Multiplicity (Noisy-Genre Exposure)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "eda_overview.png", dpi=140)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_stats, script_lens = inspect_pdfs()
    kg_stats, top_preds, genre_degrees = inspect_kg()
    csv_stats = inspect_csvs()
    make_plot(pdf_stats, script_lens, top_preds, genre_degrees)

    summary = {"pdfs": pdf_stats, "kg": kg_stats, "csvs": csv_stats}
    out_json = OUT_DIR / "eda_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact <= 2 KB stdout digest
    p = pdf_stats["primary_doc.pdf"]
    f = pdf_stats["fallback_doc.pdf"]
    s = pdf_stats["script.pdf"]
    print("=== EDA COMPACT DIGEST ===")
    print(f"primary_doc.pdf : {p['pages']}pg, {p['total_chars']:,}ch, exact_arts={p['article_exact_headers']}, inline_arts={p['article_inline_headers']}, chaps={len(p['chapters'])}, annexes={len(p['annex_exact_headers'])}, recitals={p['recital_standalone']}/{p['recital_inline']}, 10^25={p['has_10_pow_25']}, parse={p['parse_sec']}s")
    print(f"  art51 sample  : {p['art51_sample']}")
    print(f"fallback_doc.pdf: {f['pages']}pg, {f['total_chars']:,}ch, seq_paras=1..{f['sequential_body_paras_1_to']}, any_paras={f['para_any_count']}, has_178={f['has_178_line_start']}, rare_earths={f['has_rare_earths']}, parse={f['parse_sec']}s")
    print(f"script.pdf      : {s['pages']}pg, {s['total_chars']:,}ch, toc={s['toc_entries']}, empty={s['empty_pages']}, short(<80)={s['short_pages_lt80']}, med={s['median_chars_per_page']}ch, repl={s['repl_chars']}, parse={s['parse_sec']}s")
    print(f"graph.nt        : {kg_stats['total_triples']:,} triples ({kg_stats['unparsed_lines']} unparsed), {kg_stats['unique_subjects']:,} subjs, {kg_stats['unique_predicates']} preds, {kg_stats['typed_film_entities']:,} films, tagged={kg_stats['movies_with_tags']:,}, scan={kg_stats['scan_sec']}s")
    print(f"  missing preds : P2047(duration)={kg_stats['p2047_duration_triples']}, P570(death)={kg_stats['p570_death_triples']}")
    print(f"  genres/film   : med={kg_stats['genre_degree_median']}, p95={kg_stats['genre_degree_p95']}, max={kg_stats['genre_degree_max']} | horror={kg_stats['horror_movies_total']} ({kg_stats['horror_movies_with_5plus_genres']} w/ >=5 genres)")
    print(f"item_ratings.csv: {csv_stats['item_ratings.csv']}")
    print(f"user_ratings.csv: {csv_stats['user_ratings.csv']}")
    print(f"plots.csv       : {csv_stats['plots.csv']}")
    print(f"user_comments   : {csv_stats['user_comments.csv']}")
    print(f"Saved: {out_json} and {OUT_DIR / 'eda_overview.png'}")


if __name__ == "__main__":
    main()
