import hashlib
import json
import os
import re
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
from pypdf import PdfReader  # pip install pypdf — add to requirements.txt
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DOCS_DIR = os.path.join(BASE_DIR, "rag_docs")
DEFAULT_CACHE_DIR = os.path.join(BASE_DIR, "rag_cache")

EMBEDDINGS_FILE = "embeddings.npy"   # float32 matrix, shape (n_chunks, dim)
CHUNKS_FILE = "chunks.json"          # list of Chunk dicts, same order as matrix rows
MANIFEST_FILE = "manifest.json"      # model name + per-file fingerprints → detects stale cache

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 3 # how many chunks (sorted by similarity) to retrieve
MIN_SCORE = 0.4 # cosine similarity threshold below which a chunk is considered "not relevant"
DEFAULT_MODEL_NAME = "all-mpnet-base-v2"

DOC_PRIORITY = {"primary_doc.pdf": 0, "fallback_doc.pdf": 1, "script.pdf": 2}
PRIORITY_PENALTY = 0.02  # ranking penalty per priority level (only used for ordering, scores stay real)

@dataclass
class Chunk:
    """One retrievable piece of text plus the file it originates from."""
    chunk_id: int
    text: str
    source: str # file of origin
    page: Optional[int] = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        # Rebuild a Chunk from the dict stored in chunks.json (inverse of to_dict).
        return cls(
            # JSON keeps ints as ints, but int() makes it robust anyway.
            chunk_id=int(d["chunk_id"]),
            # The actual chunk text.
            text=d["text"],
            # File the chunk came from.
            source=d["source"],
            # Page may be missing/None, so use .get().
            page=d.get("page"),
            # Metadata may be missing or null in older caches → fall back to an empty dict.
            metadata=d.get("metadata") or {},
        )

@dataclass
class RetrievedChunk:
    """A Chunk together with its similarity score for a given query."""
    chunk: Chunk
    score: float

class DocumentLoader:
    """Reads the PDFs in rag_docs/ into raw text page by page."""

    def __init__(self, docs_dir: str = DEFAULT_DOCS_DIR):
        self.docs_dir = docs_dir

    def list_documents(self) -> list[str]:
        """Return absolute paths of all .pdf files in docs_dir (sorted)."""
        if not os.path.isdir(self.docs_dir):
            return []
        # Keep only files ending in .pdf
        names = [n for n in os.listdir(self.docs_dir) if n.lower().endswith(".pdf") and not n.startswith(".")]
        # Sort so the order (and chunk ids) is the same on every run.
        return [os.path.join(self.docs_dir, n) for n in sorted(names)]

    def load_pdf(self, path: str) -> list[tuple[int, str]]:
        """Return [(page_number, page_text), ...] for one PDF."""
        # Open the PDF
        reader = PdfReader(path)
        # Collected (page_number, text) pairs.
        pages: list[tuple[int, str]] = []
        for page_no, page in enumerate(reader.pages, start=1):
            # treat image-only pages as empty
            raw = page.extract_text() or ""
            # normalize whitespace, line breaks, hyphenation in text
            text = self.clean_text(raw)
            # skip empty pages
            if text:
                pages.append((page_no, text))
        return pages

    def load_all(self) -> dict[str, list[tuple[int, str]]]:
        """Return {file_name: [(page, text), ...]} for every document."""
        docs: dict[str, list[tuple[int, str]]] = {}
        # go through every PDF
        for path in self.list_documents():
            # use the file name as the source label
            name = os.path.basename(path)
            # read and clean all pages of this file
            pages = self.load_pdf(path)
            if not pages:
                print(f"[RAG] warning: no extractable text in {name}")
            docs[name] = pages
        return docs

    @staticmethod
    def clean_text(text: str) -> str:
        """Clean the PDF text"""
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text) # join words split by a hyphen at a line end
        text = text.replace("\n", " ")
        text = re.sub(r"\s+", " ", text)
        return text.strip()

class TextChunker:
    """Splits page text into overlapping chunks sized for the embedder."""

    def __init__(self, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split_text(self, text: str) -> list[str]:
        """Split one string into overlapping windows."""
        text = text.strip()
        if not text:
            return []
        # short text fits into one chunk as it is
        if len(text) <= self.chunk_size:
            return [text]
    
        chunks: list[str] = []
        # start index of the current window
        start = 0
        # slide the window 
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            # try not to cut in the middle of a sentence/word
            if end < len(text):
                # look for a natural break in the second half, so chunks don't get too small
                min_end = start + self.chunk_size // 2
                # prefer the last sentence end (". ")
                cut = text.rfind(". ", min_end, end)
                if cut != -1:
                    end = cut + 1
                # otherwise fall back to the last space so no word is cut
                else:
                    cut = text.rfind(" ", min_end, end)
                    if cut != -1:
                        end = cut
            # trim spaces at windows edges
            piece = text[start:end].strip()
            
            if piece:
                chunks.append(piece)
            if end >= len(text):
                break

            # next window starts before this end - overlap context
            start = max(end - self.overlap, start + 1)
            next_space = text.find(" ", start, end)
            if next_space != -1:
                start = next_space + 1
        return chunks # all chunks of this text

    def chunk_documents(self, docs: dict[str, list[tuple[int, str]]]) -> list[Chunk]:
        """Turn the loader output into a flat list of Chunk objects with ids."""
        # Flat list of all chunks from all documents.
        chunks: list[Chunk] = []
        # for each document
        for source, pages in docs.items():
            # each page
            for page_no, page_text in pages:
                # each window of the page
                for piece in self.split_text(page_text):
                    # chunk_id = position in the list = row in the embedding matrix.
                    chunks.append(Chunk(chunk_id=len(chunks), text=piece, source=source, page=page_no))
        return chunks

class VectorStore:
    """
    Holds the chunk embedding matrix and the chunk list (row i <-> chunks[i]).
    Responsible for building, saving, loading and cosine-similarity search.
    """

    def __init__(self, embedder, cache_dir: str = DEFAULT_CACHE_DIR):
        self.embedder = embedder
        self.cache_dir = cache_dir
        self.embeddings: Optional[np.ndarray] = None # (n_chunks, dim), L2-normalized
        self.chunks: list[Chunk] = []

    # build
    def build(self, chunks: list[Chunk]) -> None:
        """Embed every chunk text (batched) and store normalized vectors."""
        self.chunks = chunks
        texts = [c.text for c in chunks]
        # embed all texts in batches and normalize so each vector has length 1; we care more about the meaning of the text not its length
        vectors = self.embedder.encode(
            texts,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        self.embeddings = vectors.astype(np.float32)

    def save(self, manifest: dict) -> None:
        """Write embeddings.npy, chunks.json and manifest.json to cache_dir."""
        # create cache directory for rag if it does not exist
        os.makedirs(self.cache_dir, exist_ok=True)
        # save the matrix in numpy's binary format, so it is fast to load
        np.save(os.path.join(self.cache_dir, EMBEDDINGS_FILE), self.embeddings)
        # save the chunks as JSON in the same order as the matrix rows
        with open(os.path.join(self.cache_dir, CHUNKS_FILE), "w", encoding="utf-8") as f:
            json.dump([c.to_dict() for c in self.chunks], f, ensure_ascii=False)
        # save the manifest LAST: if saving crashes halfway, there's no valid manifest and we rebuild next time
        with open(os.path.join(self.cache_dir, MANIFEST_FILE), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    def load(self) -> bool:
        """Load cache from disk. Return True on success, False if missing/corrupt."""
        emb_path = os.path.join(self.cache_dir, EMBEDDINGS_FILE)
        chunks_path = os.path.join(self.cache_dir, CHUNKS_FILE)
        if not (os.path.exists(emb_path) and os.path.exists(chunks_path)):
            return False
        
        try:
            embeddings = np.load(emb_path)
            with open(chunks_path, encoding="utf-8") as f:
                chunks = [Chunk.from_dict(d) for d in json.load(f)]
        except (OSError, ValueError, KeyError, TypeError):
            return False
        
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            return False
        
        self.embeddings = embeddings
        self.chunks = chunks
        return True

    def is_cache_valid(self, current_manifest: dict) -> bool:
        """Compare stored manifest with current one (model name, file hashes, chunk params)."""

        path = os.path.join(self.cache_dir, MANIFEST_FILE)
        # if there is no manifest, we can't trust the current cache
        if not os.path.exists(path):
            return False
        try:
            with open(path, encoding="utf-8") as f:
                stored = json.load(f)
        # if manifest is unreadable, we rebuild
        except (OSError, ValueError):
            return False

        if stored != current_manifest:
            return False
        
        return self.embeddings is not None and self.embeddings.shape[1] == current_manifest.get("dim")

    # search
    def embed_query(self, query: str) -> np.ndarray:
        """Encode the query into a normalized 1-D vector in the same embedding space as the chunks."""

        vec = self.embedder.encode(query, convert_to_numpy=True, normalize_embeddings=True)
        # match the matrix's dtype
        return vec.astype(np.float32)

    @staticmethod
    def cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        """Return a 1-D array of cosine similarity scores between query_vec and every row."""
        dots = matrix @ query_vec # dot product of the query with every row
        row_norms = np.linalg.norm(matrix, axis=1) # length of each row vector
        q_norm = np.linalg.norm(query_vec) # length of the query vector
        return dots / np.maximum(row_norms * q_norm, 1e-12)

    def search(self, query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
        """Return [(chunk_index, score), ...] sorted by score, length ≤ top_k."""
        if self.embeddings is None or len(self.chunks) == 0:
            return []
        # turn the question into a vector
        q = self.embed_query(query)
        # calculate imilarity of the question to every chunk
        scores = self.cosine_similarity(q, self.embeddings)
        # can't return more results than there are chunks
        k = min(top_k, len(scores))
        best = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in best]

class Retriever:
    """Turns similarity hits into actual chunk text, filtered and ordered."""

    def __init__(self, store: VectorStore, top_k: int = TOP_K, min_score: float = MIN_SCORE):
        self.store = store
        self.top_k = top_k
        self.min_score = min_score

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """Search the store, drop hits below min_score, return RetrievedChunk list."""
        # ask for more than top_k chunks, because filtering and de-duplication can remove some
        hits = self.store.search(query, top_k=self.top_k * 3)
        results = [
            RetrievedChunk(chunk=self.store.chunks[i], score=score)
            for i, score in hits
            if score >= self.min_score
        ]
        # apply document priority and remove near-duplicates
        results = self.rerank(results)
        return results[: self.top_k]

    def rerank(self, hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Optional: re-order by DOC_PRIORITY, dedupe overlapping chunks, etc."""
        # sort by score minus a small penalty per priority level (primary 0, fallback 1, script 2)
        # a fallback chunk only outranks a primary one if it is clearly more similar

        ordered = sorted(
            hits,
            key=lambda h: h.score - PRIORITY_PENALTY * DOC_PRIORITY.get(h.chunk.source, len(DOC_PRIORITY)),
            reverse=True,
        )

        kept_ids: set[int] = set()
        # final list
        result: list[RetrievedChunk] = []
        for h in ordered:
            cid = h.chunk.chunk_id
            if cid - 1 in kept_ids or cid + 1 in kept_ids:
                continue
            kept_ids.add(cid)
            result.append(h)
        return result

# public class used by the main bot
class RAG:
    """
    Single entry point for main.py.
    On init: loads the cached index, or builds it if it is missing.
    Per query: input str -> return context.
    """

    def __init__(
        self,
        docs_dir: str = DEFAULT_DOCS_DIR,
        cache_dir: str = DEFAULT_CACHE_DIR,
        top_k: int = TOP_K,
        min_score: float = MIN_SCORE,
        force_rebuild: bool = False,
    ):
        self.docs_dir = docs_dir
        self.cache_dir = cache_dir
        self.model_name = DEFAULT_MODEL_NAME
        self.embedder = SentenceTransformer(self.model_name) # same embedder used for document chunks and user query
        self.loader = DocumentLoader(docs_dir)
        self.chunker = TextChunker()
        self.store = VectorStore(self.embedder, cache_dir)
        self.retriever = Retriever(self.store, top_k, min_score)
        self._ensure_index(force_rebuild)

    # index lifecycle
    def _ensure_index(self, force_rebuild: bool) -> None:
        """Load the cache if valid; otherwise call _build_index()."""
        current_manifest = self._make_manifest()
        # Only try the cache when the caller didn't ask for a forced rebuild
        if not force_rebuild:
            loaded = self.store.load()
            # Reuse the cache only if it loaded AND it was built from the same model, settings and PDFs.
            if loaded and self.store.is_cache_valid(current_manifest):
                return
        self._build_index(current_manifest)

    def _build_index(self, manifest: Optional[dict] = None) -> None:
        """Load, chunk, embed, save. Runs only on first start or when model/settings/documents change."""
        docs = self.loader.load_all()
        chunks = self.chunker.chunk_documents(docs)
        if not chunks:
            raise RuntimeError(f"No text could be extracted from the PDFs in {self.docs_dir}")
        self.store.build(chunks) # embed every chunk and store the vectors
        if manifest is None:
            manifest = self._make_manifest()
        self.store.save(manifest)

    def _make_manifest(self) -> dict:
        """Model name, chunk params, and a fingerprint per PDF."""
        # Absolute paths of all PDFs currently in rag_docs/.
        paths = self.loader.list_documents()
        # Everything that, if changed, means the saved embeddings are no longer valid.
        return {
            "model": self.model_name,
            "dim": self.embedder.get_sentence_embedding_dimension(),
            "chunk_size": self.chunker.chunk_size,
            "chunk_overlap": self.chunker.overlap,
            "files": {os.path.basename(p): self._file_fingerprint(p) for p in paths},
        }

    @staticmethod
    def _file_fingerprint(path: str) -> str:
        """File identity for cache invalidation."""
        st = os.stat(path)
        raw = f"{st.st_size}-{st.st_mtime_ns}" # combine size and last-modified time into one string
        return hashlib.sha1(raw.encode("utf-8")).hexdigest() # hash it to get a short, fixed-length id

    # query API
    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """Main call: user query -> relevant chunks (they may be empty)"""
        # ignore empty messages
        if not query or not query.strip():
            return []
        # delegate retrieval to the retriever
        return self.retriever.retrieve(query.strip())

    def format_context(self, hits: list[RetrievedChunk], max_chars: int = 2000) -> str:
        """Join chosen chunks into one context string (with source tags) for the main bot."""
        parts: list[str] = []
        # starting character count so the context stays within max_chars
        total = 0
        for hit in hits:
            c = hit.chunk
            page = f", p. {c.page}" if c.page is not None else ""
            block = f"[{c.source}{page} | score {hit.score:.2f}]\n{c.text.strip()}"
            if total + len(block) > max_chars:
                # Always return at least the best chunk, cut to fit.
                if not parts:
                    parts.append(block[:max_chars])
                # Stop adding further (weaker) chunks.
                break
            parts.append(block) # save the block
            total += len(block) + 2 # Count the block's length plus the two newlines used as separator
        # Return with blank lines between different chunks for readability.
        return "\n\n".join(parts)

    def answer_context(self, query: str) -> Optional[str]:
        """retrieve + format_context; return None if no relevant chunks are found"""
        hits = self.retrieve(query) # retrieve the relevant chunks
        if not hits:
            return None
        return self.format_context(hits)

    def has_relevant_context(self, query: str) -> bool:
        """Lets the Agent decide whether to route a message to RAG at all."""
        # True if at least one chunk scored above min_score.
        return len(self.retrieve(query)) > 0

# ----------------------------------------------------------------------------
# CLI: build the index ahead of time / quick manual test
#   python rag.py --build
#   python rag.py --query "..."
# ----------------------------------------------------------------------------
