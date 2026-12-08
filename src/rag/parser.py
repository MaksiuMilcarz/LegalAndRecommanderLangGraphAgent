"""Deterministic PyMuPDF Hierarchical Legal AST parser.

Extracts structured, citation-preserving nodes (no flat mid-sentence slicing):
  - Tier 1 (`primary`, EU AI Act — primary_doc.pdf):
      * Recitals 1..180           -> citation: "Regulation, Recital N"
      * Articles 1..113 (parents) -> citation: "Regulation, Article N"
      * Article 3 definitions     -> citation: "Regulation, Article 3(k)"
      * Article paragraphs        -> citation: "Regulation, Article N(p)"
      * Sub-clause children       -> when a paragraph > 1500 chars (keeps full parent!)
      * Annexes I..XIII + points  -> citation: "Regulation, Annex X" / "Regulation, Annex X, point k"
      * Preserves superscripts (e.g. 10^25 in Article 51(2)) via PyMuPDF span flags/baseline.
      * Extracts cross-reference edges (Article N, Article N(p), Annex X).
  - Tier 2 (`fallback`, Pope Leo XIV — Magnifica Humanitas — fallback_doc.pdf):
      * Chapters/Introduction/Conclusion tracked cleanly
      * Body paragraphs 1..245    -> citation: "Magnifica Humanitas, paragraph N"
      * Strips browser print header/footer noise and separates endnotes.
  - Tier 3 (`complementary`, Course Script — script.pdf, text only):
      * Mapped to the 100 native PDF outline/TOC bookmarks
      * Clean section/page nodes  -> citation: "Course Script, <Section>, p. N"
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pymupdf

MAX_CHILD_CHARS = 1400
SUB_OVERLAP_CHARS = 180

_CROSS_REF_ART_RE = re.compile(r"\bArticle\s+(\d{1,3})(?:\s*\((\d{1,2})\))?", re.I)
_CROSS_REF_ANNEX_RE = re.compile(r"\bAnnex\s+(XIII|XII|XI|IX|VIII|VII|VI|IV|V|III|II|I|X)\b", re.I)
_VATICAN_CHROME_RE = re.compile(
    r"^(?:\d{2}/\d{2}/\d{2},\s*\d{2}:\d{2}\b.*|https?://www\.vatican\.va/.*|\d+/\d+\s*$|"
    r"AR\s*-\s*BE\s*-\s*DE\s*-\s*EN.*|\[Multimedia\]\s*|_{10,}\s*|©\s*Copyright.*)$",
    re.I,
)
_EURLEX_NOISE_RE = re.compile(
    r"^(?:EN\s+Official Journal of the European Union\b.*|OJ L,\s*\d+.*|ELI:\s*http.*|"
    r"\d+/\d+\s*$|\uf105.*)$",
    re.I,
)


@dataclass
class LegalNode:
    node_id: str
    doc_tier: str          # "primary" | "fallback" | "complementary"
    source_file: str
    layer: str             # "article" | "definition" | "annex" | "recital" | "paragraph" | "endnote" | "script"
    citation: str          # Canonical citation string, e.g. "Regulation, Article 6(3)"
    cite_key: str          # Normalized lookup key, e.g. "art:6:3", "annex:iii", "mh:178"
    header: str            # Contextual prefix prepended for BM25 & embedding
    title: str
    text: str
    parent_id: Optional[str] = None
    is_leaf: bool = True   # Leaf nodes are indexed for search; parent nodes returned for context expansion
    page: int = 1
    order_idx: int = 0
    cross_refs: list[str] = field(default_factory=list)

    def contextual_text(self) -> str:
        return f"[{self.header}]\n{self.text}" if self.header else self.text


def _clean_whitespace(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    # Preserve structural line breaks (numbered paragraphs, lettered clauses, headings),
    # while joining soft PDF column wraps mid-sentence (fixes "profiling of\nnatural persons", "2 August\n2026").
    merged: list[str] = [lines[0]]
    struct_start = re.compile(
        r"^(?:(?:\(\d{1,3}\)|\([a-z]{1,2}\)|\([ivx]{1,4}\)|\d{1,3}\.|[•\-—])(?=\s|$)|"
        r"(?:Article\s+\d+|CHAPTER\s+[IVX]+|SECTION\s+\d+|ANNEX\s+[IVX]+)\b)"
    )
    for ln in lines[1:]:
        prev = merged[-1]
        if struct_start.match(ln) or re.match(r"^(?:\(\d{1,3}\)|\([a-z]{1,2}\)|\d{1,3}\.)$", prev):
            merged.append(ln)
        elif prev.endswith((";", ":")):
            merged.append(ln)
        else:
            merged[-1] = prev + " " + ln
    return "\n".join(merged).strip()


def _extract_cross_refs(text: str, self_key: str) -> list[str]:
    refs: list[str] = []
    seen: set[str] = {self_key}
    for m in _CROSS_REF_ART_RE.finditer(text):
        art_num = int(m.group(1))
        if not (1 <= art_num <= 113):
            continue
        key = f"art:{art_num}:{int(m.group(2))}" if m.group(2) else f"art:{art_num}"
        if key not in seen:
            seen.add(key)
            refs.append(key)
    for m in _CROSS_REF_ANNEX_RE.finditer(text):
        roman = m.group(1).upper()
        key = f"annex:{roman.lower()}"
        if key not in seen:
            seen.add(key)
            refs.append(key)
    return refs[:12]


def _split_long_text(text: str, max_chars: int = MAX_CHILD_CHARS, overlap: int = SUB_OVERLAP_CHARS) -> list[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            min_end = start + max_chars // 2
            cut = text.rfind("\n(", min_end, end)
            if cut == -1:
                cut = text.rfind("; ", min_end, end)
            if cut == -1:
                cut = text.rfind(". ", min_end, end)
            if cut == -1:
                cut = text.rfind("\n", min_end, end)
            if cut == -1:
                cut = text.rfind(" ", min_end, end)
            if cut != -1 and cut > min_end:
                end = cut + (1 if text[cut] in (".", ";") else 0)
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
        sp = text.find(" ", start, end)
        if sp != -1:
            start = sp + 1
    return pieces


def _extract_page_with_superscripts(page: pymupdf.Page) -> str:
    """Extract PDF page text preserving line breaks and numeric exponents (e.g. 10^25)."""
    data = page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)
    lines_out: list[str] = []
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            if not spans:
                continue
            parts: list[str] = []
            prev_span = None
            for s in spans:
                txt = s.get("text", "")
                if not txt:
                    continue
                stripped = txt.strip()
                is_flag_sup = bool(s.get("flags", 0) & 1)
                is_geom_sup = False
                if prev_span is not None and stripped and s["size"] < prev_span["size"] * 0.85:
                    prev_mid = 0.5 * (prev_span["bbox"][1] + prev_span["bbox"][3])
                    cur_mid = 0.5 * (s["bbox"][1] + s["bbox"][3])
                    if cur_mid < prev_mid - prev_span["size"] * 0.15:
                        is_geom_sup = True
                prev_joined = "".join(parts).rstrip()
                if (
                    (is_flag_sup or is_geom_sup)
                    and stripped.isdigit()
                    and 1 <= len(stripped) <= 3
                    and re.search(r"\b(?:10|2|e|m|km|cm)$", prev_joined)
                ):
                    parts.append(f"^{stripped}")
                else:
                    parts.append(txt)
                if stripped:
                    prev_span = s
            line_str = "".join(parts).replace("\xa0", " ").strip()
            if line_str and not _EURLEX_NOISE_RE.match(line_str):
                lines_out.append(line_str)
    return "\n".join(lines_out)


def parse_eu_ai_act(pdf_path: Path) -> tuple[list[LegalNode], dict]:
    """Parse primary_doc.pdf (EU AI Act) into exact Recitals, Articles, Paragraphs & Annexes."""
    doc = pymupdf.open(pdf_path)
    page_texts: list[str] = []
    page_offsets: list[tuple[int, int]] = []
    cursor = 0
    for pg_no, pg in enumerate(doc, 1):
        pt = _extract_page_with_superscripts(pg)
        page_offsets.append((cursor, pg_no))
        page_texts.append(pt)
        cursor += len(pt) + 1
    doc.close()
    full_text = "\n".join(page_texts)

    def offset_to_page(pos: int) -> int:
        res = 1
        for off, pno in page_offsets:
            if off <= pos:
                res = pno
            else:
                break
        return res

    m_en = re.search(r"(?m)^HAVE ADOPTED THIS REGULATION:\s*$", full_text)
    m_concl = re.search(r"(?m)^This Regulation shall be binding in its entirety", full_text)
    m_annex = re.search(r"(?m)^ANNEX I\s*$", full_text)
    if not m_en or not m_annex:
        raise RuntimeError("Could not locate EU AI Act enacting terms or ANNEX I boundaries.")

    preamble_text = full_text[: m_en.start()]
    enacting_end = m_concl.start() if (m_concl and m_concl.start() < m_annex.start()) else m_annex.start()
    enacting_text = full_text[m_en.end() : enacting_end]
    enacting_base = m_en.end()
    annex_text = full_text[m_annex.start() :]
    annex_base = m_annex.start()

    nodes: list[LegalNode] = []
    order = 0

    def add(node: LegalNode) -> None:
        nonlocal order
        node.order_idx = order
        order += 1
        nodes.append(node)

    # 1. Recitals (1..180): handle standalone "(1)\nText" and inline "(100) Text"
    rec_matches = list(re.finditer(r"(?m)^\((\d{1,3})\)(?:\s*$|\s+(?=\S))", preamble_text))
    # Keep monotonic sequence 1..180
    seq_recs: list[tuple[int, int, int]] = []
    expected = 1
    for m in rec_matches:
        num = int(m.group(1))
        if num == expected:
            seq_recs.append((num, m.start(), m.end()))
            expected += 1
    # Back-check any missed recital number with looser inline match
    rec_count = len(seq_recs)
    for idx, (num, st, body_st) in enumerate(seq_recs):
        end = seq_recs[idx + 1][1] if idx + 1 < len(seq_recs) else len(preamble_text)
        body = _clean_whitespace(preamble_text[body_st:end])
        if not body:
            continue
        cite = f"Regulation, Recital {num}"
        ckey = f"rec:{num}"
        hdr = f"EU AI Act | Preamble | Recital {num}"
        pg = offset_to_page(st)
        xrefs = _extract_cross_refs(body, ckey)
        if len(body) <= MAX_CHILD_CHARS:
            add(LegalNode(ckey, "primary", pdf_path.name, "recital", cite, ckey, hdr, f"Recital {num}", body, None, True, pg, 0, xrefs))
        else:
            add(LegalNode(ckey, "primary", pdf_path.name, "recital", cite, ckey, hdr, f"Recital {num}", body, None, False, pg, 0, xrefs))
            for ci, piece in enumerate(_split_long_text(body), 1):
                add(LegalNode(f"{ckey}:c{ci}", "primary", pdf_path.name, "recital", cite, ckey, f"{hdr} (part {ci})", f"Recital {num}", piece, ckey, True, pg, 0, xrefs))

    # 2. Enacting Terms: Chapters, Sections, Articles 1..113
    # Build ordered structural map of chapters & sections for contextual headers
    struct_events: list[tuple[int, str, str]] = []
    for m in re.finditer(r"(?m)^CHAPTER\s+([IVXLCDM]+)\s*\n([^\n]+)", enacting_text):
        struct_events.append((m.start(), "chapter", f"Chapter {m.group(1)}: {m.group(2).strip()}"))
    for m in re.finditer(r"(?m)^SECTION\s+(\d+)\s*\n([^\n]+)", enacting_text):
        struct_events.append((m.start(), "section", f"Section {m.group(1)}: {m.group(2).strip()}"))
    struct_events.sort(key=lambda x: x[0])

    def context_at(pos: int) -> tuple[str, str]:
        chap, sec = "", ""
        for epos, kind, label in struct_events:
            if epos > pos:
                break
            if kind == "chapter":
                chap = label
                sec = ""
            else:
                sec = label
        return chap, sec

    art_matches = list(re.finditer(r"(?m)^Article\s+(\d{1,3})\s*$", enacting_text))
    art_nums_found: list[int] = []
    for idx, m in enumerate(art_matches):
        art_num = int(m.group(1))
        art_nums_found.append(art_num)
        end = art_matches[idx + 1].start() if idx + 1 < len(art_matches) else len(enacting_text)
        # Strip trailing next CHAPTER / SECTION header accidentally inside slice
        raw_slice = enacting_text[m.end() : end]
        m_tail = re.search(r"(?m)^(?:CHAPTER\s+[IVXLCDM]+|SECTION\s+\d+)\s*$", raw_slice)
        if m_tail:
            raw_slice = raw_slice[: m_tail.start()]
        lines = [ln.strip() for ln in raw_slice.splitlines() if ln.strip()]
        if not lines:
            continue
        title = lines[0]
        # Handle occasional 2-line article titles (before "1. " or "For the purposes")
        body_start_line = 1
        while (
            body_start_line < len(lines)
            and body_start_line < 3
            and not re.match(r"^(?:1\.|\(1\)|For the purposes|This Regulation|The |In |Where |Member States|Providers|Deployers|A |An )", lines[body_start_line])
            and len(lines[body_start_line]) < 85
            and not lines[body_start_line].endswith(".")
        ):
            title += " " + lines[body_start_line]
            body_start_line += 1
        art_body = _clean_whitespace("\n".join(lines[body_start_line:]))
        if not art_body:
            art_body = title

        chap, sec = context_at(m.start())
        ctx_prefix = " | ".join(x for x in ("EU AI Act", chap, sec) if x)
        pg = offset_to_page(enacting_base + m.start())
        art_id = f"art:{art_num}"
        art_cite = f"Regulation, Article {art_num}"
        art_hdr = f"{ctx_prefix} | Article {art_num} — {title}"
        art_xrefs = _extract_cross_refs(art_body, art_id)

        # Special clean split for Article 3 (Definitions): (1) .. (68)
        if art_num == 3:
            def_matches = list(re.finditer(r"(?m)^\((\d{1,2})\)(?:\s*$|\s+(?=\S))", art_body))
            seq_defs: list[tuple[int, int, int]] = []
            exp_d = 1
            for dm in def_matches:
                dn = int(dm.group(1))
                if dn == exp_d:
                    seq_defs.append((dn, dm.start(), dm.end()))
                    exp_d += 1
            if seq_defs:
                add(LegalNode(art_id, "primary", pdf_path.name, "article", art_cite, art_id, art_hdr, title, art_body[:4000], None, False, pg, 0, art_xrefs))
                for di, (dn, _, db_st) in enumerate(seq_defs):
                    dend = seq_defs[di + 1][1] if di + 1 < len(seq_defs) else len(art_body)
                    dtext = _clean_whitespace(art_body[db_st:dend])
                    term_m = re.match(r"[‘'\"“]([^’'\"”]{2,80})[’'\"”]", dtext)
                    term = term_m.group(1) if term_m else f"definition {dn}"
                    did = f"art:3:{dn}"
                    dcite = f"Regulation, Article 3({dn})"
                    dhdr = f"{ctx_prefix} | Article 3({dn}) — Definition of '{term}'"
                    dxrefs = _extract_cross_refs(dtext, did)
                    add(LegalNode(did, "primary", pdf_path.name, "definition", dcite, did, dhdr, f"Definition: {term}", f"({dn}) {dtext}", art_id, True, pg, 0, dxrefs))
                continue

        # Standard Articles: split by sequential top-level paragraphs "1. ", "2. ", ...
        para_matches = list(re.finditer(r"(?m)^(\d{1,2})\.\s+", art_body))
        seq_paras: list[tuple[int, int]] = []
        exp_p = 1
        for pm in para_matches:
            pn = int(pm.group(1))
            if pn == exp_p:
                seq_paras.append((pn, pm.start()))
                exp_p += 1

        if len(seq_paras) >= 2:
            # Parent Article node (not leaf so children don't duplicate it in RRF, available for exact lookup & expansion)
            add(LegalNode(art_id, "primary", pdf_path.name, "article", art_cite, art_id, art_hdr, title, art_body, None, False, pg, 0, art_xrefs))
            for pi, (pn, pst) in enumerate(seq_paras):
                pend = seq_paras[pi + 1][1] if pi + 1 < len(seq_paras) else len(art_body)
                ptext = _clean_whitespace(art_body[pst:pend])
                pid = f"art:{art_num}:{pn}"
                pcite = f"Regulation, Article {art_num}({pn})"
                phdr = f"{ctx_prefix} | Article {art_num}({pn}) — {title}"
                pxrefs = _extract_cross_refs(ptext, pid)
                if len(ptext) <= MAX_CHILD_CHARS:
                    add(LegalNode(pid, "primary", pdf_path.name, "article", pcite, pid, phdr, f"Article {art_num}({pn}): {title}", ptext, art_id, True, pg, 0, pxrefs))
                else:
                    # Keep full paragraph as parent for long paragraphs (e.g. Article 5(1), Article 6(2)-(3))
                    add(LegalNode(pid, "primary", pdf_path.name, "article", pcite, pid, phdr, f"Article {art_num}({pn}): {title}", ptext, art_id, False, pg, 0, pxrefs))
                    for ci, piece in enumerate(_split_long_text(ptext), 1):
                        add(LegalNode(f"{pid}:c{ci}", "primary", pdf_path.name, "article", pcite, pid, f"{phdr} (part {ci})", f"Article {art_num}({pn}): {title}", piece, pid, True, pg, 0, pxrefs))
        else:
            # Single-paragraph article (e.g. Article 1 or Article 113 if flat)
            if len(art_body) <= MAX_CHILD_CHARS:
                add(LegalNode(art_id, "primary", pdf_path.name, "article", art_cite, art_id, art_hdr, title, art_body, None, True, pg, 0, art_xrefs))
            else:
                add(LegalNode(art_id, "primary", pdf_path.name, "article", art_cite, art_id, art_hdr, title, art_body, None, False, pg, 0, art_xrefs))
                for ci, piece in enumerate(_split_long_text(art_body), 1):
                    add(LegalNode(f"{art_id}:c{ci}", "primary", pdf_path.name, "article", art_cite, art_id, f"{art_hdr} (part {ci})", title, piece, art_id, True, pg, 0, art_xrefs))

    # 3. Annexes I..XIII
    an_matches = list(re.finditer(r"(?m)^ANNEX\s+(XIII|XII|XI|IX|VIII|VII|VI|IV|V|III|II|I|X)\s*$", annex_text))
    annex_romans: list[str] = []
    for idx, m in enumerate(an_matches):
        roman = m.group(1).upper()
        annex_romans.append(roman)
        end = an_matches[idx + 1].start() if idx + 1 < len(an_matches) else len(annex_text)
        raw_an = annex_text[m.end() : end]
        lines = [ln.strip() for ln in raw_an.splitlines() if ln.strip()]
        if not lines:
            continue
        an_title = lines[0]
        an_body = _clean_whitespace("\n".join(lines[1:])) or an_title
        an_id = f"annex:{roman.lower()}"
        an_cite = f"Regulation, Annex {roman}"
        an_hdr = f"EU AI Act | Annex {roman} — {an_title}"
        pg = offset_to_page(annex_base + m.start())
        an_xrefs = _extract_cross_refs(an_body, an_id)

        # Split annex into numbered points "1. ", "2. ", ... if >=2 sequential exist
        pt_matches = list(re.finditer(r"(?m)^(\d{1,2})\.\s+", an_body))
        seq_pts: list[tuple[int, int]] = []
        exp_pt = 1
        for pm in pt_matches:
            pn = int(pm.group(1))
            if pn == exp_pt:
                seq_pts.append((pn, pm.start()))
                exp_pt += 1

        if len(seq_pts) >= 2:
            add(LegalNode(an_id, "primary", pdf_path.name, "annex", an_cite, an_id, an_hdr, an_title, an_body, None, False, pg, 0, an_xrefs))
            for pi, (pn, pst) in enumerate(seq_pts):
                pend = seq_pts[pi + 1][1] if pi + 1 < len(seq_pts) else len(an_body)
                ptext = _clean_whitespace(an_body[pst:pend])
                pid = f"{an_id}:{pn}"
                pcite = f"Regulation, Annex {roman}, point {pn}"
                phdr = f"{an_hdr} | Point {pn}"
                pxrefs = _extract_cross_refs(ptext, pid)
                if len(ptext) <= MAX_CHILD_CHARS:
                    add(LegalNode(pid, "primary", pdf_path.name, "annex", pcite, pid, phdr, f"Annex {roman}, point {pn}", ptext, an_id, True, pg, 0, pxrefs))
                else:
                    add(LegalNode(pid, "primary", pdf_path.name, "annex", pcite, pid, phdr, f"Annex {roman}, point {pn}", ptext, an_id, False, pg, 0, pxrefs))
                    for ci, piece in enumerate(_split_long_text(ptext), 1):
                        add(LegalNode(f"{pid}:c{ci}", "primary", pdf_path.name, "annex", pcite, pid, f"{phdr} (part {ci})", f"Annex {roman}, point {pn}", piece, pid, True, pg, 0, pxrefs))
        else:
            if len(an_body) <= MAX_CHILD_CHARS:
                add(LegalNode(an_id, "primary", pdf_path.name, "annex", an_cite, an_id, an_hdr, an_title, an_body, None, True, pg, 0, an_xrefs))
            else:
                add(LegalNode(an_id, "primary", pdf_path.name, "annex", an_cite, an_id, an_hdr, an_title, an_body, None, False, pg, 0, an_xrefs))
                for ci, piece in enumerate(_split_long_text(an_body), 1):
                    add(LegalNode(f"{an_id}:c{ci}", "primary", pdf_path.name, "annex", an_cite, an_id, f"{an_hdr} (part {ci})", an_title, piece, an_id, True, pg, 0, an_xrefs))

    stats = {
        "recitals": rec_count,
        "articles": len(art_nums_found),
        "article_range": [min(art_nums_found), max(art_nums_found)] if art_nums_found else [],
        "annexes": len(annex_romans),
        "total_nodes": len(nodes),
        "leaf_nodes": sum(1 for n in nodes if n.is_leaf),
        "has_10_pow_25_in_art51_2": any(n.cite_key == "art:51:2" and "10^25" in n.text for n in nodes),
    }
    return nodes, stats


def parse_magnifica_humanitas(pdf_path: Path) -> tuple[list[LegalNode], dict]:
    """Parse fallback_doc.pdf (Pope Leo XIV encyclical) into exact numbered paragraphs 1..245."""
    doc = pymupdf.open(pdf_path)
    page_texts: list[str] = []
    page_offsets: list[tuple[int, int]] = []
    cursor = 0
    for pg_no, pg in enumerate(doc, 1):
        raw_lines = pg.get_text("text").splitlines()
        cleaned = []
        for ln in raw_lines:
            s = ln.replace("\xa0", " ").strip()
            if not s or _VATICAN_CHROME_RE.match(s):
                continue
            cleaned.append(s)
        pt = "\n".join(cleaned)
        page_offsets.append((cursor, pg_no))
        page_texts.append(pt)
        cursor += len(pt) + 1
    doc.close()
    full_text = "\n".join(page_texts)

    def offset_to_page(pos: int) -> int:
        res = 1
        for off, pno in page_offsets:
            if off <= pos:
                res = pno
            else:
                break
        return res

    # Track major chapter headings inside the body (after paragraph 1 begins or right before it)
    p_matches = list(re.finditer(r"(?m)^(\d{1,3})\.\s+(?=\S)", full_text))
    seq_paras: list[tuple[int, int]] = []
    expected = 1
    for m in p_matches:
        num = int(m.group(1))
        if num == expected:
            seq_paras.append((num, m.start()))
            expected += 1
    if not seq_paras:
        raise RuntimeError("Could not locate numbered body paragraphs in Magnifica Humanitas.")

    body_start = max(0, seq_paras[0][1] - 400)
    chapter_events: list[tuple[int, str]] = []
    for m in re.finditer(
        r"(?m)^(INTRODUCTION|CHAPTER\s+(?:ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN)|CONCLUSION)\s*(?:\n([^\n]{3,90}))?",
        full_text[body_start:],
    ):
        lbl = m.group(1).strip().title()
        sub = (m.group(2) or "").strip()
        if sub and not re.match(r"^\d+\.\s", sub) and not sub.startswith("["):
            lbl = f"{lbl}: {sub}"
        chapter_events.append((body_start + m.start(), lbl))

    def chapter_at(pos: int) -> str:
        cur = "Introduction"
        for epos, lbl in chapter_events:
            if epos <= pos:
                cur = lbl
            else:
                break
        return cur

    nodes: list[LegalNode] = []
    order = 0
    for idx, (num, st) in enumerate(seq_paras):
        if idx + 1 < len(seq_paras):
            end = seq_paras[idx + 1][1]
        else:
            # Stop right before endnotes "[1]" or "Given in Rome..." + endnotes
            tail = full_text[st:]
            m_notes = re.search(r"(?m)^\[1\]\s+", tail)
            end = st + m_notes.start() if m_notes else len(full_text)
        raw_p = full_text[st:end]
        # Strip trailing next chapter heading belonging to the next paragraph
        m_next_ch = re.search(
            r"(?m)^(?:CHAPTER\s+(?:ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN)|CONCLUSION)\s*$",
            raw_p,
        )
        if m_next_ch:
            raw_p = raw_p[: m_next_ch.start()]
        # Remove inline footnote bracket spacing artifacts gently while keeping text faithful
        text = _clean_whitespace(raw_p)
        chap = chapter_at(st)
        cite = f"Magnifica Humanitas, paragraph {num}"
        nid = f"mh:{num}"
        hdr = f"Magnifica Humanitas (Pope Leo XIV) | {chap} | Paragraph {num}"
        pg = offset_to_page(st)
        if len(text) <= MAX_CHILD_CHARS:
            nodes.append(LegalNode(nid, "fallback", pdf_path.name, "paragraph", cite, nid, hdr, f"Paragraph {num}", text, None, True, pg, order))
            order += 1
        else:
            nodes.append(LegalNode(nid, "fallback", pdf_path.name, "paragraph", cite, nid, hdr, f"Paragraph {num}", text, None, False, pg, order))
            order += 1
            for ci, piece in enumerate(_split_long_text(text), 1):
                nodes.append(LegalNode(f"{nid}:c{ci}", "fallback", pdf_path.name, "paragraph", cite, nid, f"{hdr} (part {ci})", f"Paragraph {num}", piece, nid, True, pg, order))
                order += 1

    stats = {
        "paragraphs": len(seq_paras),
        "para_range": [seq_paras[0][0], seq_paras[-1][0]],
        "total_nodes": len(nodes),
        "leaf_nodes": sum(1 for n in nodes if n.is_leaf),
        "has_178_rare_earths": any(n.cite_key == "mh:178" and "rare earths" in n.text.lower() for n in nodes),
    }
    return nodes, stats


def parse_course_script(pdf_path: Path) -> tuple[list[LegalNode], dict]:
    """Parse script.pdf (text only) using its 100 native PDF outline/TOC bookmarks."""
    doc = pymupdf.open(pdf_path)
    toc = doc.get_toc()  # list of [level, title, page_1based]
    # Build page -> (chapter, section) map
    page_toc: dict[int, tuple[str, str]] = {}
    cur_l1, cur_l2 = "Course Script", ""
    toc_by_page: dict[int, list[tuple[int, str]]] = {}
    for lvl, title, pno in toc:
        clean_t = re.sub(r"\s+", " ", (title or "").strip())
        if clean_t:
            toc_by_page.setdefault(int(pno), []).append((int(lvl), clean_t))
    for pno in range(1, len(doc) + 1):
        for lvl, clean_t in toc_by_page.get(pno, []):
            if lvl == 1:
                cur_l1 = clean_t
                cur_l2 = ""
            elif lvl == 2:
                cur_l2 = clean_t
        page_toc[pno] = (cur_l1, cur_l2)

    nodes: list[LegalNode] = []
    order = 0
    skipped = 0
    for pno, pg in enumerate(doc, 1):
        raw = pg.get_text("text")
        text = _clean_whitespace(raw)
        # Skip front-matter Table of Contents / sparse divider pages
        if len(text) < 80 or text.count(" . . . ") >= 5 or text.count(".....") >= 5:
            skipped += 1
            continue
        l1, l2 = page_toc.get(pno, ("Course Script", ""))
        sec_label = f"{l1} > {l2}" if l2 else l1
        short_sec = l2 or l1
        cite = f"Course Script, {short_sec}, p. {pno}"
        pid = f"script:p{pno}"
        hdr = f"ATAI Course Script | {sec_label} | p. {pno}"
        if len(text) <= MAX_CHILD_CHARS:
            nodes.append(LegalNode(pid, "complementary", pdf_path.name, "script", cite, pid, hdr, short_sec, text, None, True, pno, order))
            order += 1
        else:
            nodes.append(LegalNode(pid, "complementary", pdf_path.name, "script", cite, pid, hdr, short_sec, text, None, False, pno, order))
            order += 1
            for ci, piece in enumerate(_split_long_text(text, max_chars=1300, overlap=160), 1):
                nodes.append(LegalNode(f"{pid}:c{ci}", "complementary", pdf_path.name, "script", cite, pid, f"{hdr} (part {ci})", short_sec, piece, pid, True, pno, order))
                order += 1
    total_pages = len(doc)
    doc.close()
    stats = {
        "pages": total_pages,
        "skipped_pages": skipped,
        "toc_entries": len(toc),
        "total_nodes": len(nodes),
        "leaf_nodes": sum(1 for n in nodes if n.is_leaf),
    }
    return nodes, stats


def parse_all_documents(docs_dir: Path) -> tuple[list[LegalNode], dict]:
    p_nodes, p_stats = parse_eu_ai_act(docs_dir / "primary_doc.pdf")
    f_nodes, f_stats = parse_magnifica_humanitas(docs_dir / "fallback_doc.pdf")
    s_nodes, s_stats = parse_course_script(docs_dir / "script.pdf")
    all_nodes = p_nodes + f_nodes + s_nodes
    return all_nodes, {
        "primary_doc.pdf": p_stats,
        "fallback_doc.pdf": f_stats,
        "script.pdf": s_stats,
        "total_nodes": len(all_nodes),
        "total_leaf_nodes": sum(1 for n in all_nodes if n.is_leaf),
    }
