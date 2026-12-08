"""
eval_rag.py — measures how well the RAG retrieval works on a small set of test questions.

For every question we know (from reading the PDFs) which file + page holds the answer
and a few keywords the answer must contain. The script checks:

  page hit@k   – is the correct file+page among the retrieved chunks?
  rank / MRR   – how high up is the first correct chunk? (1 = best)
  keyword hit  – does the retrieved text actually contain the answer words?
                 (a page can be right but the chunk may miss the sentence)
  negatives    – out-of-scope questions should return NO context (score < MIN_SCORE)

Run from the project root:
    python additional_files/eval_rag.py
    python additional_files/eval_rag.py --top-k 5 --min-score 0.3 --show
"""

import argparse
import os
import sys

# Make "import rag" work no matter where the script is started from.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag import RAG  # noqa: E402

# ----------------------------------------------------------------------------
# Test set: question → where the answer is + words that must appear
# keywords are matched case-insensitively; ALL of them must be in the retrieved text.
# ----------------------------------------------------------------------------
TEST_CASES = [
    {
        "question": "If an Annex III AI system would otherwise not be high-risk, when must it still be treated as high-risk?",
        "source": "primary_doc.pdf",
        "page": 4,  # Article 6(3)
        "keywords": ["profiling of natural persons"],
    },
    {
        "question": "When is a general-purpose AI model presumed to have high-impact capabilities under the AI Act?",
        "source": "primary_doc.pdf",
        "page": 5,  # Article 51(2) — pypdf turns 10^25 into "1025", so don't test for "10^25"
        "keywords": ["presumed to have high impact capabilities", "floating point operations"],
    },
    {
        "question": "What kinds of population data are compared to “rare earths” in a new extractive colonialism?",
        "source": "fallback_doc.pdf",
        "page": 3,
        "keywords": ["health data", "genetic maps", "demographic"],
    },
]

# Questions the documents can't answer, RAG should return nothing.
NEGATIVE_QUESTIONS = [
    "Who directed the movie Inception?",
    "What is a good recipe for pancakes?",
]


def evaluate(rag: RAG, show: bool = False) -> None:
    """Run every test case through rag.retrieve() and print per-question results + summary."""
    page_hits, keyword_hits, reciprocal_ranks = 0, 0, []

    for i, case in enumerate(TEST_CASES, 1):
        hits = rag.retrieve(case["question"])  # list[RetrievedChunk], best first

        # rank (1-based) of the first chunk from the right file + page, or None
        rank = next(
            (r for r, h in enumerate(hits, 1)
             if h.chunk.source == case["source"] and h.chunk.page == case["page"]),
            None,
        )
        # all retrieved text joined, to check whether the answer words are in there
        text = " ".join(h.chunk.text for h in hits).lower()
        missing = [k for k in case["keywords"] if k.lower() not in text]

        page_hits += rank is not None
        keyword_hits += not missing
        reciprocal_ranks.append(1 / rank if rank else 0.0)

        status = "PASS" if rank and not missing else "FAIL"
        print(f"\n[{status}] Q{i}: {case['question']}")
        print(f"   expected: {case['source']} p.{case['page']}  |  correct rank: {rank or '-'}"
              f"  |  missing keywords: {missing or 'none'}")
        for r, h in enumerate(hits, 1):
            print(f"   {r}. {h.chunk.source} p.{h.chunk.page}  score={h.score:.3f}")
            if show:
                print("      " + h.chunk.text[:300].replace("\n", " ") + " ...")
        if not hits:
            print("   (nothing above min_score — try lowering MIN_SCORE)")

    # negatives: anything returned here is a false positive
    false_pos = 0
    print("\n--- out-of-scope questions (should return nothing) ---")
    for q in NEGATIVE_QUESTIONS:
        hits = rag.retrieve(q)
        best = f"{hits[0].score:.3f}" if hits else "-"
        false_pos += bool(hits)
        print(f"   [{'FAIL' if hits else 'PASS'}] {q}  (best score: {best})")

    n = len(TEST_CASES)
    print("\n=== summary ===")
    print(f"page hit@{rag.retriever.top_k}:   {page_hits}/{n}")
    print(f"keyword hit:    {keyword_hits}/{n}")
    print(f"MRR:            {sum(reciprocal_ranks) / n:.3f}")
    print(f"false positives on out-of-scope: {false_pos}/{len(NEGATIVE_QUESTIONS)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=None, help="override TOP_K")
    ap.add_argument("--min-score", type=float, default=None, help="override MIN_SCORE")
    ap.add_argument("--show", action="store_true", help="print the retrieved chunk texts")
    args = ap.parse_args()

    rag = RAG()  # loads the cached index (builds it the first time)
    # Retrieval settings are read at query time, so we can override them without rebuilding.
    if args.top_k is not None:
        rag.retriever.top_k = args.top_k
    if args.min_score is not None:
        rag.retriever.min_score = args.min_score

    evaluate(rag, show=args.show)
