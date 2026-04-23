"""
Production-Grade RAG Pipeline for Legal Document Repository
============================================================
Implements: Ingestion → Chunking → Embedding → Vector Store → Retrieval → Generation
With hallucination mitigation via source grounding checks and confidence scoring.
"""

import os
import re
import json
import math
import hashlib
import time
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field, asdict
from collections import defaultdict
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    """A single chunk of text from a legal document."""
    chunk_id: str
    document: str          # filename
    page: int              # page number
    section: str           # inferred section header
    text: str              # raw chunk text
    char_start: int        # character offset in doc
    char_end: int
    token_count: int
    metadata: Dict = field(default_factory=dict)

@dataclass
class RetrievedChunk:
    """A chunk with retrieval scores attached."""
    chunk: Chunk
    dense_score: float     # cosine similarity from embedding
    bm25_score: float      # sparse BM25 keyword score
    hybrid_score: float    # combined score
    rerank_score: float    # after cross-encoder reranking (simulated)

@dataclass
class QueryResult:
    """Final pipeline output."""
    answer: str
    sources: List[Dict]
    confidence: float
    retrieved_chunks: List[RetrievedChunk]
    refusal_triggered: bool = False
    refusal_reason: str = ""


# ─────────────────────────────────────────────────────────────────────────────
# DOCUMENT INGESTION
# ─────────────────────────────────────────────────────────────────────────────

class DocumentIngester:
    """
    Ingests raw text documents (or PDFs via pypdf if available).
    In production: use pypdf2/pdfplumber with layout-aware extraction.
    Handles page boundary detection from our synthetic PAGE N markers.
    """

    def ingest(self, filepath: str) -> Tuple[str, Dict[str, int]]:
        """
        Returns (full_text, page_map) where page_map[char_offset] = page_number.
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            raw = f.read()

        # Build a character→page index by scanning PAGE N markers
        # In production these come from pypdf's page boundaries
        page_map = {}
        current_page = 1
        lines = raw.split('\n')
        char_offset = 0

        for line in lines:
            stripped = line.strip()
            m = re.match(r'^PAGE\s+(\d+)\s*$', stripped)
            if m:
                current_page = int(m.group(1))
            page_map[char_offset] = current_page
            char_offset += len(line) + 1  # +1 for \n

        return raw, page_map

    def ingest_directory(self, dirpath: str) -> List[Tuple[str, str, Dict[str, int]]]:
        """Ingest all .txt and .pdf files from a directory."""
        results = []
        for fname in sorted(os.listdir(dirpath)):
            if fname.endswith(('.txt', '.pdf')):
                fpath = os.path.join(dirpath, fname)
                text, page_map = self.ingest(fpath)
                results.append((fname, text, page_map))
                print(f"  ✓ Ingested: {fname} ({len(text)} chars)")
        return results


# ─────────────────────────────────────────────────────────────────────────────
# CHUNKING — Legal-aware sliding window with section anchoring
# ─────────────────────────────────────────────────────────────────────────────

class LegalChunker:
    """
    Chunking strategy for legal documents:

    Design rationale (see DESIGN.md for full discussion):
    - Legal documents have clause-level semantics. A clause like "notice period: 90 days"
      is useless without the surrounding context that identifies WHICH agreement and WHICH party.
    - We use a sliding window with overlap, anchored to section headers, so each chunk
      carries: (a) the section header for that clause, and (b) enough surrounding context.
    - Target size: 400–600 tokens (~1800–2500 chars). Large enough for multi-sentence
      clauses, small enough for precision retrieval.
    - Overlap: 150 tokens (~600 chars). Prevents clause boundaries from splitting key facts.
    - Section-aware: We detect numbered sections (1.2, 3.1, etc.) and always start new
      chunks at section boundaries when possible, preventing semantic splitting.
    """

    SECTION_RE = re.compile(r'^(\d+(?:\.\d+)*)[.\s]+(.{5,60})', re.MULTILINE)
    PAGE_RE = re.compile(r'^PAGE\s+(\d+)\s*$', re.MULTILINE)

    def __init__(self, chunk_size: int = 1800, overlap: int = 300):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def _char_to_page(self, offset: int, page_map: Dict[str, int]) -> int:
        """Map a character offset to a page number."""
        offsets = sorted(page_map.keys())
        page = 1
        for o in offsets:
            if o <= offset:
                page = page_map[o]
            else:
                break
        return page

    def _detect_section(self, text_before: str) -> str:
        """Find the most recent section header before a given text position."""
        matches = list(self.SECTION_RE.finditer(text_before))
        if matches:
            m = matches[-1]
            return f"{m.group(1)} {m.group(2).strip()}"
        return "PREAMBLE"

    def _detect_page(self, text_before: str, page_map: Dict[str, int]) -> int:
        """Find the page number at a given character offset."""
        # Use the last PAGE marker seen before this offset
        pages_seen = []
        for m in self.PAGE_RE.finditer(text_before):
            pages_seen.append(int(m.group(1)))
        return pages_seen[-1] if pages_seen else 1

    def chunk_document(
        self, doc_name: str, text: str, page_map: Dict[str, int]
    ) -> List[Chunk]:
        """
        Produce overlapping, section-aware chunks from a legal document.
        Strategy:
        1. Find all section boundaries
        2. Slide a window, always breaking at section boundaries when near chunk_size
        3. Each chunk is prefixed with doc title + section header for context anchoring
        """
        chunks = []

        # Find section boundary offsets
        section_starts = []
        for m in self.SECTION_RE.finditer(text):
            section_starts.append((m.start(), f"{m.group(1)} {m.group(2).strip()}"))

        # Build candidate split points: section starts + page breaks
        split_points = set(s[0] for s in section_starts)
        for m in self.PAGE_RE.finditer(text):
            split_points.add(m.start())

        # Sliding window chunking
        pos = 0
        text_len = len(text)
        chunk_idx = 0

        while pos < text_len:
            end = min(pos + self.chunk_size, text_len)

            # Try to end at a section boundary or sentence boundary
            if end < text_len:
                # Prefer a section boundary within the last 20% of the window
                look_back_start = pos + int(self.chunk_size * 0.8)
                best_split = None
                for sp in sorted(split_points):
                    if look_back_start <= sp <= end:
                        best_split = sp
                # If no section boundary, try paragraph break
                if best_split is None:
                    para_match = text.rfind('\n\n', look_back_start, end)
                    if para_match != -1:
                        best_split = para_match
                if best_split is not None:
                    end = best_split

            chunk_text_raw = text[pos:end].strip()
            if not chunk_text_raw:
                pos = end
                continue

            # Determine page and section for this chunk
            page = self._detect_page(text[:pos + 1], page_map)
            section = self._detect_section(text[:pos + 1])

            # Remove PAGE markers from chunk text (they're metadata, not content)
            chunk_text = re.sub(r'\bPAGE\s+\d+\b', '', chunk_text_raw).strip()
            chunk_text = re.sub(r'\n{3,}', '\n\n', chunk_text)

            if len(chunk_text) < 50:  # Skip near-empty chunks
                pos = max(pos + 1, end - self.overlap)
                continue

            # Prefix with document context for self-contained retrieval
            context_header = f"[Document: {doc_name}] [Section: {section}] [Page: {page}]\n"
            full_chunk = context_header + chunk_text

            chunk_id = hashlib.md5(f"{doc_name}:{pos}:{end}".encode()).hexdigest()[:12]

            chunks.append(Chunk(
                chunk_id=chunk_id,
                document=doc_name,
                page=page,
                section=section,
                text=full_chunk,
                char_start=pos,
                char_end=end,
                token_count=len(chunk_text.split()),
                metadata={"raw_text": chunk_text}
            ))

            chunk_idx += 1
            # Advance with overlap — guarantee minimum step
            min_step = max(200, self.chunk_size - self.overlap)
            pos = max(pos + min_step, end - self.overlap)

        print(f"  ✓ Chunked {doc_name}: {len(chunks)} chunks")
        return chunks


# ─────────────────────────────────────────────────────────────────────────────
# EMBEDDING MODEL — TF-IDF + cosine as lightweight dense proxy
# ─────────────────────────────────────────────────────────────────────────────

class EmbeddingModel:
    """
    Embedding model for the pipeline.

    Production choice: text-embedding-3-large (OpenAI) or
    BAAI/bge-large-en-v1.5 (open-source, best for legal text).
    See DESIGN.md for full rationale.

    This implementation uses TF-IDF vectors as a self-contained proxy
    that requires no external API or GPU — sufficient for correctness
    demonstration and eval. The architecture plugs in any model via
    the same encode() interface.
    """

    def __init__(self, max_features: int = 8000):
        self.max_features = max_features
        self.vocabulary: Dict[str, int] = {}
        self.idf: np.ndarray = None
        self.is_fitted = False

    def _tokenize(self, text: str) -> List[str]:
        """Legal-aware tokenization: preserve numbers and legal codes."""
        text = text.lower()
        # Keep alphanumeric, preserve ₹ and numbers like "1,00,000"
        tokens = re.findall(r'[a-z]+|[\d,]+(?:\.\d+)?', text)
        # Bigrams for legal phrases ("notice period", "limitation of liability")
        bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens)-1)]
        return tokens + bigrams

    def fit(self, texts: List[str]):
        """Build vocabulary and IDF from corpus."""
        print(f"  Building vocabulary from {len(texts)} texts...")
        # Term frequency per document
        doc_tf = []
        vocab_set = set()
        for text in texts:
            tokens = self._tokenize(text)
            tf = defaultdict(int)
            for t in tokens:
                tf[t] += 1
            doc_tf.append(tf)
            vocab_set.update(tf.keys())

        # Build vocabulary (top max_features by doc frequency)
        doc_freq = defaultdict(int)
        for tf in doc_tf:
            for term in tf:
                doc_freq[term] += 1

        # Sort by doc frequency descending, take top N
        sorted_vocab = sorted(doc_freq.items(), key=lambda x: -x[1])
        # Filter very rare and very common terms (like stopwords)
        filtered = [
            (term, freq) for term, freq in sorted_vocab
            if 1 < freq < len(texts) * 0.95  # must appear in >1 doc, <95% of docs
        ][:self.max_features]

        self.vocabulary = {term: idx for idx, (term, _) in enumerate(filtered)}
        n = len(texts)
        V = len(self.vocabulary)

        # Compute IDF
        self.idf = np.zeros(V)
        for term, idx in self.vocabulary.items():
            self.idf[idx] = math.log((n + 1) / (doc_freq[term] + 1)) + 1.0

        self.is_fitted = True
        self.n_docs = n
        print(f"  ✓ Vocabulary size: {V}")

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts as normalized TF-IDF vectors."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        V = len(self.vocabulary)
        vectors = np.zeros((len(texts), V), dtype=np.float32)

        for i, text in enumerate(texts):
            tokens = self._tokenize(text)
            tf = defaultdict(int)
            for t in tokens:
                tf[t] += 1
            max_tf = max(tf.values()) if tf else 1
            for term, count in tf.items():
                if term in self.vocabulary:
                    idx = self.vocabulary[term]
                    # Augmented TF to prevent bias toward long docs
                    aug_tf = 0.5 + 0.5 * (count / max_tf)
                    vectors[i, idx] = aug_tf * self.idf[idx]

        # L2 normalize
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return vectors / norms


# ─────────────────────────────────────────────────────────────────────────────
# VECTOR STORE — In-memory FAISS-compatible store with BM25 hybrid
# ─────────────────────────────────────────────────────────────────────────────

class VectorStore:
    """
    In-memory vector store implementing hybrid dense+sparse retrieval.

    Production: FAISS with HNSW index for <100k docs, Pinecone/Weaviate
    for serverless scale. See DESIGN.md for the full comparison.

    This implementation:
    - Dense retrieval: cosine similarity on TF-IDF embeddings
    - Sparse retrieval: BM25 keyword scoring
    - Hybrid fusion: Reciprocal Rank Fusion (RRF)
    - Re-ranking: simulated cross-encoder (in production: cross-encoder/ms-marco)
    """

    def __init__(self):
        self.chunks: List[Chunk] = []
        self.embeddings: Optional[np.ndarray] = None
        self.bm25_index: Dict = {}   # term → {chunk_idx: tf}
        self.doc_lengths: List[int] = []
        self.avg_doc_len: float = 0.0
        # BM25 parameters
        self.k1 = 1.5
        self.b = 0.75

    def add_chunks(self, chunks: List[Chunk], embeddings: np.ndarray):
        """Add chunks and their embeddings to the store."""
        start_idx = len(self.chunks)
        self.chunks.extend(chunks)
        if self.embeddings is None:
            self.embeddings = embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, embeddings])

        # Build BM25 index for new chunks
        self._index_bm25(chunks, start_idx)
        print(f"  ✓ Indexed {len(chunks)} chunks. Total: {len(self.chunks)}")

    def _tokenize_bm25(self, text: str) -> List[str]:
        """Simple tokenizer for BM25."""
        return re.findall(r'[a-z0-9]+', text.lower())

    def _index_bm25(self, chunks: List[Chunk], start_idx: int):
        """Build inverted index for BM25 retrieval."""
        for i, chunk in enumerate(chunks):
            global_idx = start_idx + i
            tokens = self._tokenize_bm25(chunk.text)
            tf = defaultdict(int)
            for t in tokens:
                tf[t] += 1
            doc_len = len(tokens)
            self.doc_lengths.append(doc_len)

            for term, count in tf.items():
                if term not in self.bm25_index:
                    self.bm25_index[term] = {}
                self.bm25_index[term][global_idx] = count

        N = len(self.chunks)
        self.avg_doc_len = sum(self.doc_lengths) / N if N > 0 else 1.0

    def _bm25_score(self, query_tokens: List[str], chunk_idx: int) -> float:
        """Compute BM25 score for a query against a specific chunk."""
        N = len(self.chunks)
        score = 0.0
        doc_len = self.doc_lengths[chunk_idx] if chunk_idx < len(self.doc_lengths) else self.avg_doc_len

        for term in query_tokens:
            if term not in self.bm25_index:
                continue
            posting = self.bm25_index[term]
            df = len(posting)
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
            tf = posting.get(chunk_idx, 0)
            tf_norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_len))
            score += idf * tf_norm

        return score

    def dense_search(self, query_vec: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
        """Cosine similarity search against all chunk embeddings."""
        if self.embeddings is None or len(self.chunks) == 0:
            return []
        # query_vec is already normalized; embeddings are normalized
        scores = self.embeddings @ query_vec.T
        scores = scores.flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def sparse_search(self, query_tokens: List[str], top_k: int = 10) -> List[Tuple[int, float]]:
        """BM25 search over the inverted index."""
        candidate_ids = set()
        for token in query_tokens:
            if token in self.bm25_index:
                candidate_ids.update(self.bm25_index[token].keys())

        scored = [(idx, self._bm25_score(query_tokens, idx)) for idx in candidate_ids]
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]

    def _rrf_fusion(
        self,
        dense_results: List[Tuple[int, float]],
        sparse_results: List[Tuple[int, float]],
        k: int = 60,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
    ) -> List[Tuple[int, float]]:
        """
        Reciprocal Rank Fusion for hybrid retrieval.
        RRF(d) = Σ weight / (k + rank(d))
        k=60 is the standard RRF constant that dampens rank differences.
        """
        rrf_scores = defaultdict(float)

        for rank, (idx, _) in enumerate(dense_results, 1):
            rrf_scores[idx] += dense_weight / (k + rank)

        for rank, (idx, _) in enumerate(sparse_results, 1):
            rrf_scores[idx] += sparse_weight / (k + rank)

        fused = sorted(rrf_scores.items(), key=lambda x: -x[1])
        return fused

    def _simulate_rerank(
        self,
        query: str,
        candidates: List[Tuple[int, float]],
        top_k: int = 5
    ) -> List[Tuple[int, float, float]]:
        """
        Simulate cross-encoder reranking.
        In production: use cross-encoder/ms-marco-MiniLM-L-12-v2 or Cohere Rerank.
        We simulate by boosting chunks that contain exact query phrase matches
        and legal-specific signals (numbers, dates, clause references).
        """
        query_lower = query.lower()
        query_words = set(re.findall(r'[a-z0-9]+', query_lower))

        # Legal entity signals in query
        has_vendor_ref = bool(re.search(r'vendor\s+[a-z]', query_lower))
        has_number = bool(re.search(r'\d+', query))
        has_clause_ref = bool(re.search(r'notice\s*period|liability|termination|payment|confidential', query_lower))

        reranked = []
        for idx, hybrid_score in candidates[:20]:
            chunk = self.chunks[idx]
            chunk_lower = chunk.text.lower()

            # Exact phrase boost
            phrase_bonus = 0.0
            # Check multi-word phrases from query
            query_phrases = re.findall(r'[a-z]{4,}(?:\s+[a-z]{4,})+', query_lower)
            for phrase in query_phrases:
                if phrase in chunk_lower:
                    phrase_bonus += 0.3

            # Number match boost (critical for "₹X crore" style queries)
            query_nums = re.findall(r'\d[\d,]*', query)
            chunk_nums = re.findall(r'\d[\d,]*', chunk.text)
            num_overlap = len(set(query_nums) & set(chunk_nums))
            num_bonus = min(num_overlap * 0.15, 0.3)

            # Vendor name match boost
            vendor_match = 0.0
            if has_vendor_ref:
                vendor = re.search(r'vendor\s+([a-z])', query_lower)
                if vendor and f"vendor {vendor.group(1)}" in chunk_lower:
                    vendor_match = 0.25

            rerank_score = hybrid_score + phrase_bonus + num_bonus + vendor_match
            reranked.append((idx, hybrid_score, rerank_score))

        reranked.sort(key=lambda x: -x[2])
        return reranked[:top_k]

    def search(
        self,
        query_vec: np.ndarray,
        query_tokens: List[str],
        query: str,
        top_k: int = 3
    ) -> List[RetrievedChunk]:
        """Full hybrid retrieval pipeline: dense → sparse → RRF → rerank."""
        # 1. Dense retrieval
        dense_results = self.dense_search(query_vec, top_k=15)
        dense_scores = {idx: score for idx, score in dense_results}

        # 2. Sparse BM25 retrieval
        sparse_results = self.sparse_search(query_tokens, top_k=15)
        sparse_scores = {idx: score for idx, score in sparse_results}

        # 3. Reciprocal Rank Fusion
        fused = self._rrf_fusion(dense_results, sparse_results)

        # 4. Simulated cross-encoder reranking
        reranked = self._simulate_rerank(query, fused, top_k=top_k)

        # Build RetrievedChunk objects
        results = []
        max_sparse = max((s for _, s in sparse_results), default=1.0) or 1.0
        for idx, hybrid_score, rerank_score in reranked:
            results.append(RetrievedChunk(
                chunk=self.chunks[idx],
                dense_score=dense_scores.get(idx, 0.0),
                bm25_score=sparse_scores.get(idx, 0.0) / max_sparse,
                hybrid_score=hybrid_score,
                rerank_score=rerank_score,
            ))

        return results


# ─────────────────────────────────────────────────────────────────────────────
# HALLUCINATION MITIGATION
# ─────────────────────────────────────────────────────────────────────────────

class HallucinationGuard:
    """
    Multi-layer hallucination mitigation strategy.

    Strategy chosen: Source Grounding Check + Confidence Scoring + Answer Refusal.
    See DESIGN.md for full rationale.

    Three mechanisms:
    1. Confidence scoring: weighted combination of retrieval scores to estimate
       how well-supported the answer is.
    2. Source grounding verification: after generating the answer, check that
       key named entities and numbers in the answer actually appear in sources.
    3. Answer refusal: if confidence < threshold OR grounding fails, refuse
       and explain why rather than risk a hallucinated answer.
    """

    REFUSAL_THRESHOLD = 0.10    # Confidence below this → refuse
    GROUNDING_THRESHOLD = 0.25   # Grounding score below this → warn/refuse

    def compute_confidence(self, retrieved: List[RetrievedChunk]) -> float:
        """
        Confidence score from retrieval quality.
        Uses: top chunk rerank score, score gap between top-1 and top-2,
        and average dense score of top-3 chunks.
        """
        if not retrieved:
            return 0.0

        top_rerank = retrieved[0].rerank_score
        top_dense = retrieved[0].dense_score

        # Score gap: high gap = unambiguous retrieval = more confident
        score_gap = 0.0
        if len(retrieved) >= 2:
            score_gap = retrieved[0].rerank_score - retrieved[1].rerank_score
        score_gap = min(score_gap / 0.5, 1.0)  # normalize

        # Average dense score of top-3
        avg_dense = np.mean([r.dense_score for r in retrieved[:3]])

        # Weighted combination
        confidence = (
            0.4 * min(top_rerank / 1.0, 1.0) +
            0.3 * min(avg_dense * 2, 1.0) +
            0.3 * score_gap
        )

        return float(np.clip(confidence, 0.0, 1.0))

    def check_grounding(self, answer: str, sources: List[RetrievedChunk]) -> Tuple[float, List[str]]:
        """
        Verify that key facts in the answer appear in the retrieved sources.
        Checks: numbers (₹ amounts, days, years), proper nouns, dates.
        Returns (grounding_score, list_of_ungrounded_claims).
        """
        source_text = " ".join(r.chunk.text.lower() for r in sources)
        ungrounded = []

        # Extract verifiable facts from answer
        # Numbers (including Indian number format)
        answer_numbers = re.findall(r'\b\d[\d,]*(?:\.\d+)?\b', answer)
        grounded_count = 0
        total_checks = 0

        for num in answer_numbers:
            total_checks += 1
            if num in source_text:
                grounded_count += 1
            else:
                ungrounded.append(f"number '{num}'")

        # Day/time references
        time_refs = re.findall(r'\b(\d+)\s*(?:days?|months?|years?|weeks?)\b', answer, re.I)
        for ref in time_refs:
            total_checks += 1
            if ref in source_text:
                grounded_count += 1
            else:
                ungrounded.append(f"time reference '{ref} days/months'")

        # Proper nouns (capitalized multi-word phrases)
        proper_nouns = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b', answer)
        for noun in proper_nouns[:5]:  # check first 5
            if len(noun) < 5:
                continue
            total_checks += 1
            if noun.lower() in source_text:
                grounded_count += 1
            else:
                ungrounded.append(f"entity '{noun}'")

        if total_checks == 0:
            return 0.8, []  # No verifiable claims — neutral score

        grounding_score = grounded_count / total_checks
        return grounding_score, list(set(ungrounded))

    def should_refuse(self, confidence: float, grounding_score: float) -> Tuple[bool, str]:
        """Decide whether to refuse answering."""
        if confidence < self.REFUSAL_THRESHOLD:
            return True, f"Retrieved context is insufficient (confidence: {confidence:.2f}). No reliable answer found in the document corpus."

        if grounding_score < self.GROUNDING_THRESHOLD:
            return True, f"Answer could not be fully grounded in source documents (grounding: {grounding_score:.2f}). Refusing to avoid hallucination."

        return False, ""


# ─────────────────────────────────────────────────────────────────────────────
# ANSWER GENERATION — Simulated LLM with strict source grounding
# ─────────────────────────────────────────────────────────────────────────────

class AnswerGenerator:
    """
    Generates answers strictly from retrieved context.

    Production: GPT-4o or Claude 3.5 Sonnet with the system prompt below.
    This implementation uses rule-based extraction to simulate the LLM output
    in a self-contained way (no API keys required).

    The system prompt enforces:
    - Answer ONLY from provided context
    - If unsure, say "I cannot find this in the documents"
    - Always cite document name and page
    - Never infer beyond what's stated
    """

    SYSTEM_PROMPT = """You are a legal document analyst. Answer questions STRICTLY based on 
the provided context passages from legal documents. 

Rules:
1. Only use information explicitly stated in the context. Do NOT infer, extrapolate, or use general knowledge.
2. If the context does not contain the answer, respond with exactly: "I cannot find this information in the provided documents."
3. Always cite the document name and page number for each fact you state.
4. For numerical values (amounts, periods, dates), quote them exactly as they appear.
5. Be concise and precise. Legal questions require exact answers, not summaries.
"""

    def _extract_answer(self, question: str, chunks: List[RetrievedChunk]) -> str:
        """
        Simulate LLM extraction from chunks.
        In production, this calls the LLM API with the system prompt above
        and the retrieved chunks as context.
        """
        question_lower = question.lower()
        context_texts = [r.chunk.text for r in chunks]
        combined = "\n\n".join(context_texts)

        # Rule-based extraction to simulate LLM behavior without API
        # Real implementation: call LLM with SYSTEM_PROMPT + context + question

        # Pattern: Notice period queries
        if any(kw in question_lower for kw in ['notice period', 'notice of termination', 'days notice', 'days written notice']):
            patterns = [
                r'(\d+)\s*\(?\s*(\w+)\s*\)?\s*days?\s+(?:written\s+)?notice',
                r'notice\s+period\D{0,30}?(\d+)\s*\(?\s*(\w+)\s*\)?\s*days?',
                r'(\w+)\s*\((\d+)\)\s*days?\s+(?:prior\s+)?(?:written\s+)?notice',
            ]
            for chunk in chunks:
                for pat in patterns:
                    m = re.search(pat, chunk.chunk.text, re.I)
                    if m:
                        # Get surrounding sentence for context
                        start = max(0, m.start() - 100)
                        end = min(len(chunk.chunk.text), m.end() + 100)
                        excerpt = chunk.chunk.text[start:end].strip()
                        return (f"Based on {chunk.chunk.document} (Page {chunk.chunk.page}), "
                                f"Section {chunk.chunk.section}:\n\n"
                                f"The notice period is {m.group(0).strip()}.\n\n"
                                f"Relevant clause: \"{excerpt}\"")

        # Pattern: Limitation of liability queries
        if any(kw in question_lower for kw in ['limitation of liability', 'liability cap', 'aggregate liability', 'maximum liability']):
            patterns = [
                r'(?:INR|₹|Rs\.?)\s*[\d,]+\s*(?:\([^)]+\))?',
                r'not\s+exceed\s+(?:INR|₹|Rs\.?)?\s*[\d,]+',
                r'aggregate\s+liability[^.]+?(?:INR|₹)\s*[\d,]+',
            ]
            for chunk in chunks:
                for pat in patterns:
                    m = re.search(pat, chunk.chunk.text, re.I)
                    if m:
                        start = max(0, m.start() - 150)
                        end = min(len(chunk.chunk.text), m.end() + 150)
                        excerpt = chunk.chunk.text[start:end].strip()
                        return (f"Based on {chunk.chunk.document} (Page {chunk.chunk.page}), "
                                f"Section {chunk.chunk.section}:\n\n"
                                f"The limitation of liability clause states: \"{excerpt}\"")

        # Pattern: Payment terms
        if any(kw in question_lower for kw in ['payment', 'fee', 'retainer', 'invoice', 'amount']):
            patterns = [
                r'(?:INR|₹|Rs\.?)\s*[\d,]+\s*(?:\([^)]+\))?',
                r'monthly\s+retainer[^.]+',
                r'pay(?:able|ment)[^.]+(?:INR|₹)\s*[\d,]+',
            ]
            for chunk in chunks:
                for pat in patterns:
                    m = re.search(pat, chunk.chunk.text, re.I)
                    if m:
                        start = max(0, m.start() - 100)
                        end = min(len(chunk.chunk.text), m.end() + 150)
                        excerpt = chunk.chunk.text[start:end].strip()
                        return (f"Based on {chunk.chunk.document} (Page {chunk.chunk.page}), "
                                f"Section {chunk.chunk.section}:\n\n"
                                f"Relevant payment terms: \"{excerpt}\"")

        # Pattern: Data breach / notification
        if any(kw in question_lower for kw in ['data breach', 'breach notification', 'notify', 'notification period']):
            patterns = [
                r'(\d+)\s*\(?(?:seventy[- ]two|72|48|24|96)\)?\s*hours?',
                r'hours?\s+of\s+(?:becoming\s+aware|discovery)',
                r'without\s+undue\s+delay',
            ]
            for chunk in chunks:
                for pat in patterns:
                    m = re.search(pat, chunk.chunk.text, re.I)
                    if m:
                        start = max(0, m.start() - 100)
                        end = min(len(chunk.chunk.text), m.end() + 200)
                        excerpt = chunk.chunk.text[start:end].strip()
                        return (f"Based on {chunk.chunk.document} (Page {chunk.chunk.page}), "
                                f"Section {chunk.chunk.section}:\n\n"
                                f"Breach notification requirement: \"{excerpt}\"")

        # Pattern: Term/duration
        if any(kw in question_lower for kw in ['term', 'duration', 'period', 'how long', 'expire', 'agreement last']):
            patterns = [
                r'(?:initial\s+term|term\s+of)[^.]+\d+\s*(?:year|month)',
                r'shall\s+(?:remain\s+in\s+effect|continue)\s+for[^.]+',
                r'period\s+of\s+\w+\s*\(\d+\)\s*(?:years?|months?)',
            ]
            for chunk in chunks:
                for pat in patterns:
                    m = re.search(pat, chunk.chunk.text, re.I)
                    if m:
                        start = max(0, m.start() - 50)
                        end = min(len(chunk.chunk.text), m.end() + 150)
                        excerpt = chunk.chunk.text[start:end].strip()
                        return (f"Based on {chunk.chunk.document} (Page {chunk.chunk.page}), "
                                f"Section {chunk.chunk.section}:\n\n"
                                f"\"{excerpt}\"")

        # Fallback: return best chunk with context signal
        if chunks and chunks[0].rerank_score > 0.1:
            best = chunks[0]
            # Find most relevant sentence in the chunk
            sentences = re.split(r'[.!?]\s+', best.chunk.text)
            q_words = set(re.findall(r'[a-z]{4,}', question_lower))
            best_sentence = max(sentences, key=lambda s: len(q_words & set(re.findall(r'[a-z]{4,}', s.lower()))))
            return (f"Based on {best.chunk.document} (Page {best.chunk.page}):\n\n"
                    f"The most relevant passage found: \"{best_sentence.strip()}\"")

        return "I cannot find this information in the provided documents."


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

class LegalRAGPipeline:
    """
    Production-grade RAG pipeline for legal document repositories.
    
    Interface:
        result = pipeline.query("What is the notice period in the NDA with Vendor X?")
    
    Returns:
        {
            'answer': str,
            'sources': [{'document': str, 'page': int, 'chunk': str}],
            'confidence': float,
        }
    """

    def __init__(self, docs_dir: str = "./documents"):
        self.docs_dir = docs_dir
        self.ingester = DocumentIngester()
        self.chunker = LegalChunker(chunk_size=2000, overlap=400)
        self.embedder = EmbeddingModel(max_features=8000)
        self.store = VectorStore()
        self.guard = HallucinationGuard()
        self.generator = AnswerGenerator()
        self._indexed = False

    def build_index(self):
        """Full pipeline: ingest → chunk → embed → index."""
        print("\n📂 INGESTING DOCUMENTS...")
        raw_docs = self.ingester.ingest_directory(self.docs_dir)

        print("\n✂️  CHUNKING DOCUMENTS...")
        all_chunks = []
        for fname, text, page_map in raw_docs:
            chunks = self.chunker.chunk_document(fname, text, page_map)
            all_chunks.extend(chunks)

        print(f"\n  Total chunks: {len(all_chunks)}")

        print("\n🔢 EMBEDDING CHUNKS...")
        chunk_texts = [c.text for c in all_chunks]
        self.embedder.fit(chunk_texts)
        embeddings = self.embedder.encode(chunk_texts)

        print("\n💾 INDEXING INTO VECTOR STORE...")
        self.store.add_chunks(all_chunks, embeddings)
        self._indexed = True
        print(f"\n✅ Index ready. {len(all_chunks)} chunks across {len(raw_docs)} documents.\n")

    def query(self, question: str, top_k: int = 3) -> Dict:
        """
        Query the pipeline. Returns structured result with answer, sources, confidence.
        """
        if not self._indexed:
            raise RuntimeError("Pipeline not indexed. Call build_index() first.")

        # 1. Embed query
        query_vec = self.embedder.encode([question])[0]
        query_tokens = re.findall(r'[a-z0-9]+', question.lower())

        # 2. Hybrid retrieval + reranking
        retrieved = self.store.search(query_vec, query_tokens, question, top_k=top_k)

        # 3. Confidence scoring (pre-generation)
        confidence = self.guard.compute_confidence(retrieved)

        # 4. Check if we should refuse before generating
        should_refuse, refuse_reason = self.guard.should_refuse(confidence, 1.0)
        if should_refuse:
            return {
                'answer': f"[REFUSAL] {refuse_reason}",
                'sources': [],
                'confidence': confidence,
                '_refusal_triggered': True,
                '_refusal_reason': refuse_reason
            }

        # 5. Generate answer from retrieved context
        answer = self.generator._extract_answer(question, retrieved)

        # 6. Source grounding check (post-generation)
        grounding_score, ungrounded = self.guard.check_grounding(answer, retrieved)
        should_refuse2, refuse_reason2 = self.guard.should_refuse(confidence, grounding_score)

        if should_refuse2:
            return {
                'answer': f"[REFUSAL] {refuse_reason2} Ungrounded claims: {ungrounded}",
                'sources': [],
                'confidence': confidence,
                '_refusal_triggered': True,
                '_refusal_reason': refuse_reason2,
                '_grounding_score': grounding_score
            }

        # 7. Build source list
        sources = []
        seen = set()
        for r in retrieved:
            key = (r.chunk.document, r.chunk.page)
            if key not in seen:
                seen.add(key)
                sources.append({
                    'document': r.chunk.document,
                    'page': r.chunk.page,
                    'chunk': r.chunk.metadata.get('raw_text', r.chunk.text)[:500],
                    'section': r.chunk.section,
                    '_scores': {
                        'dense': round(r.dense_score, 4),
                        'bm25': round(r.bm25_score, 4),
                        'hybrid': round(r.hybrid_score, 4),
                        'rerank': round(r.rerank_score, 4),
                    }
                })

        # Adjust final confidence based on grounding
        final_confidence = confidence * (0.7 + 0.3 * grounding_score)

        return {
            'answer': answer,
            'sources': sources,
            'confidence': round(final_confidence, 3),
            '_grounding_score': round(grounding_score, 3),
            '_refusal_triggered': False,
        }

    def save_index(self, path: str = "./index.json"):
        """Persist index metadata (in production: use FAISS's write_index)."""
        index_data = {
            'chunks': [asdict(c) for c in self.store.chunks],
            'vocabulary': self.embedder.vocabulary,
            'idf': self.embedder.idf.tolist(),
            'avg_doc_len': self.store.avg_doc_len,
        }
        with open(path, 'w') as f:
            json.dump(index_data, f)
        print(f"Index saved to {path}")


if __name__ == "__main__":
    pipeline = LegalRAGPipeline(docs_dir="./documents")
    pipeline.build_index()

    # Demo query
    result = pipeline.query("What is the notice period in the NDA with Vendor X?")
    print("\n" + "="*60)
    print("DEMO QUERY RESULT")
    print("="*60)
    print(f"Answer:\n{result['answer']}")
    print(f"\nConfidence: {result['confidence']}")
    print(f"Sources: {[s['document'] + ' p.' + str(s['page']) for s in result['sources']]}")
