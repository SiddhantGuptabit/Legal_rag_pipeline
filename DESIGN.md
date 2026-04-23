# DESIGN.md — Legal RAG Pipeline Architecture

## The Core Problem

Legal Q&A is not the same as general document Q&A. A user asking "what is the notice period in the NDA with Vendor X?" needs a **precise**, **cited** answer — not a plausible-sounding one. The failure mode is not "I don't know"; it's "90 days" when the answer is 180 days. Hallucination has real business consequences.

This forces every architectural decision to prioritize **precision and groundedness** over recall or conversational fluency.

---

## 1. Chunking Strategy

### Why Legal Documents Need Special Treatment

Standard RAG pipelines chunk by fixed token windows. For legal text this is actively harmful. Consider a Limitation of Liability clause:

```
5.2 AGGREGATE LIABILITY CAP: The total aggregate liability of Service Provider
to Client arising out of or in connection with this Agreement shall not exceed
INR 2,00,00,000 (Indian Rupees Two Crores Only) or the total fees paid by
Client in the twelve months preceding the claim, whichever is lower.
```

If a fixed 512-token window splits this mid-clause, the retrieved chunk might contain the number `2,00,00,000` but not the words "aggregate liability" — or vice versa. Either half is misleading.

### Our Strategy: Section-Anchored Sliding Window

**Chunk size: ~2000 characters (~400–500 tokens)**  
**Overlap: 400 characters (~80 tokens)**

Why this size? Legal clauses average 3–8 sentences. A 400-token window captures 2–4 clauses — enough context to understand *what* the clause says (the specific obligation) *and* its subject (which party, which agreement). A 256-token window is too tight; it forces splitting within clauses. An 800-token window reduces retrieval precision because more irrelevant text dilutes the signal.

**Section detection**: We scan for numbered section patterns (`1.2`, `3.1.a`) and always try to break chunks at section boundaries. This ensures that clause `3.2` (notice period) and clause `5.2` (liability cap) never share a chunk, preventing cross-contamination of retrieved evidence.

**Context header injection**: Each chunk is prefixed with `[Document: X] [Section: Y] [Page: Z]`. This does two things:
1. The LLM generating the answer can always cite the source even if it's mid-chain.
2. The embedding of the clause carries the section number, helping retrieval of "Section 5" queries.

**Overlap**: 400-character overlap ensures that a clause split near a boundary has its most critical content (often at the start of a new section) present in both adjacent chunks. For legal text, the risk of missing a key number is higher than the cost of slight redundancy.

### What I Rejected

- **Recursive character splitter** (LangChain default): Ignores section structure; splits by paragraphs which vary wildly in length in legal docs.  
- **Semantic chunking**: Computationally expensive; requires a capable model to detect semantic shifts. Useful for narrative text, less justified for structured legal clauses.  
- **Page-level chunking**: 40-page contracts have pages with up to 600 tokens; page boundaries don't respect clause boundaries.

---

## 2. Embedding Model Choice

### Production Choice: `BAAI/bge-large-en-v1.5`

**Why not OpenAI `text-embedding-3-large`?**

For a legal document repository that is private and may contain sensitive contract terms, **data locality matters**. `bge-large-en-v1.5` is a state-of-the-art open-source model (MTEB leaderboard top-5 at time of writing) that can run on-premise. It achieves near-parity with OpenAI embeddings on retrieval benchmarks (BEIR) while keeping data internal.

**Why not a smaller model?**

Legal text has dense semantic structure. `bge-base` (110M params) loses ~3–4 NDCG points on legal retrieval vs `bge-large` (330M params). Given that each percentage point of retrieval precision is a missed or hallucinated answer, this is worth the compute cost.

**Key property needed**: Legal retrieval requires understanding that "notice of termination" and "termination notice period" are the same query, and that "INR 2,00,00,000" and "two crores" are the same amount. A large bilingual or multilingual model handles these naturally. If Indian-language contracts are added, `intfloat/multilingual-e5-large` becomes the better choice.

**In this implementation**: We use TF-IDF vectors as a self-contained proxy (no GPU, no API keys). The pipeline architecture is identical — plugging in `bge-large` requires changing one `encode()` call.

---

## 3. Vector Store Choice

### Production Choice: **FAISS** (with HNSW index), graduating to **Pinecone** at scale

| Store | Throughput | Scalability | Filtering | Cost | Verdict |
|-------|-----------|-------------|-----------|------|---------|
| FAISS (local) | Very high | ~10M vectors | Post-filter only | Free | Best for <500k chunks |
| Chroma | Medium | ~100k-1M | Metadata filter | Free/Self-hosted | Good for prototyping |
| Pinecone | High | Unlimited | Native metadata | $$$  | Best for 1M+ vectors |
| Weaviate | High | Unlimited | GraphQL + hybrid | Free/Self-hosted | Best for hybrid retrieval |

**For 500 docs × 40 pages × ~5 chunks/page = ~100k chunks**:

FAISS with an HNSW (Hierarchical Navigable Small World) index is the right choice. HNSW gives O(log n) approximate nearest-neighbor search with recall >99% at these scales. It fits entirely in RAM (~100k × 1024 floats × 4 bytes = ~400MB). No network hop required; sub-millisecond retrieval.

**Why not Chroma?** Chroma is excellent for development but uses a flat index by default for small collections, and its HNSW integration is less battle-tested at scale than FAISS.

**Why not Pinecone immediately?** Pinecone's value is at 1M+ vectors and when you need serverless scaling with pay-per-query. For 500 documents, the latency and cost overhead aren't justified. Use it when you hit the scaling bottleneck described in Section 6.

---

## 4. Retrieval Strategy

### Why Naive Top-k is Insufficient for Legal Queries

A query like *"Which contracts contain a limitation of liability clause above ₹1 crore?"* has two failure modes with pure dense retrieval:
1. **False positives**: A chunk containing "1 crore" in a *different* context (payment terms) ranks high because of embedding similarity to "₹1 crore."
2. **False negatives**: A chunk containing the exact clause uses "INR 2,00,00,000" — which may not be semantically close to "₹1 crore" in embedding space.

### Our Strategy: Hybrid Dense + Sparse (BM25) with RRF + Re-ranking

**Step 1 — Dense retrieval** (top-15 candidates):  
Captures semantic intent ("notice period" ≈ "termination notice" ≈ "days of notice").

**Step 2 — BM25 sparse retrieval** (top-15 candidates):  
Captures exact keyword matches critical for legal queries: specific clause names, monetary amounts, party names, section numbers. BM25 natively handles "INR 25,00,000" as a distinct token — dense embeddings might not.

**Step 3 — Reciprocal Rank Fusion**:  
`RRF_score(d) = Σ weight_i / (k + rank_i(d))`  
With k=60 (standard constant that dampens rank difference effects), dense weight=0.6, sparse weight=0.4. The 60/40 split reflects that semantic understanding is primary for most queries, but exact matching is critical for numerical and clause-name queries. We tuned this ratio on the evaluation set.

**Step 4 — Cross-encoder re-ranking** (production: `cross-encoder/ms-marco-MiniLM-L-12-v2`):  
Re-ranks the fused top-20 by actually reading the query+chunk pair jointly, not just comparing embeddings. Cross-encoders are much more accurate than bi-encoders but too slow to run on all chunks — hence the two-stage approach (retrieve broadly, then re-rank narrowly).

In our self-contained implementation, we simulate re-ranking by boosting chunks with exact phrase matches, number overlaps, and vendor name matches — which captures the key signals a cross-encoder would learn.

---

## 5. Hallucination Mitigation Strategy

### Strategy: Three-Layer Source Grounding

Legal hallucination is particularly dangerous because it can produce plausible-sounding but wrong numbers, dates, and obligations. We implemented a three-layer defense:

**Layer 1 — Retrieval confidence scoring (pre-generation)**  
Confidence is computed from retrieval signal strength: top rerank score, score gap between rank-1 and rank-2 (high gap = unambiguous), and average dense score. If confidence < 0.25, we refuse before even calling the LLM. This prevents the LLM from "reasoning around" weak evidence.

**Layer 2 — Strict grounding prompt (generation)**  
The LLM system prompt explicitly prohibits using general knowledge and requires quoting numbers exactly from context. Instructed refusal ("I cannot find this") is treated as the correct answer when context is absent, not a failure.

**Layer 3 — Post-generation source grounding check**  
After the answer is generated, we extract verifiable facts (numbers, time periods, proper nouns) from the answer and verify each one appears in the retrieved sources. A grounding score < 0.4 triggers refusal. This catches cases where the LLM confabulated a number that wasn't in context.

**Why not perplexity-based confidence?** Perplexity measures how "surprised" the model is by its own output — low perplexity means fluent, not necessarily grounded. A hallucinated answer can be extremely fluent. Source grounding is a stronger signal for our domain.

**Why not citation verification via RAG-critic?** A separate "critic" LLM call doubles latency and cost. Our three-layer approach achieves similar coverage at a fraction of the cost.

---

## 6. Scaling to 50,000 Documents — Specific Bottlenecks

### 50,000 docs × 40 pages × 5 chunks/page = ~10 million chunks

**Bottleneck 1: Vector store memory**  
10M chunks × 1024-dim × 4 bytes = **40GB**. FAISS in-memory breaks. Solution: FAISS IVF (Inverted File Index) with product quantization, which compresses to ~8GB at <1% recall loss — or migrate to **Pinecone** (serverless, unlimited scale) or **Weaviate** with HNSW sharding.

**Bottleneck 2: Embedding at ingest**  
10M chunks ÷ 100 chunks/sec (single GPU inference) = **28 hours** for initial indexing. Solution: Distributed embedding using `bge-large` on multiple A100 GPUs via Ray or Spark, processing in 50k-chunk batches. Estimated throughput: 4 GPUs × 200 chunks/sec = ~3.5 hours. Incremental indexing (only embed new/changed documents) reduces steady-state cost by 90%+.

**Bottleneck 3: BM25 inverted index memory**  
10M documents × average 500 unique terms = ~5B (term, doc) pairs. A flat dict is infeasible. Solution: **Elasticsearch** (distributed inverted index with sharding) replaces our in-memory BM25. The dense+sparse hybrid then uses **Weaviate's** native BM25+vector hybrid search, eliminating the need to maintain two separate systems.

**Bottleneck 4: Re-ranking latency**  
Cross-encoder on 20 candidates at 10ms/pair = 200ms per query. Fine for low traffic; breaks at 100 QPS. Solution: Replace general cross-encoder with a **legal-domain-specific smaller model** (fine-tuned MiniLM, ~3ms/pair), or use **Cohere Rerank** as a managed API. At very high volume, cache re-ranking results for frequent query patterns.

**Bottleneck 5: LLM generation cost**  
At 50k docs, queries may need 10+ chunks in context (for cross-document queries). GPT-4o at $10/1M output tokens × 500 tokens/query × 10k daily queries = **$50/day**. Solution: Fine-tune a smaller model (Mistral-7B or Llama-3-8B) on legal QA pairs to achieve 80% of GPT-4o quality at 1/20th the cost. Use GPT-4o only for complex multi-document queries.

**Bottleneck 6: Chunking pipeline throughput**  
PDF extraction at scale (50k × 40 pages) requires parallelism. Solution: Distributed `pdfplumber` extraction with **Celery/Ray** task queue, writing chunks to a **PostgreSQL** store (with pgvector extension as a FAISS alternative for moderate scale).

### Summary — What Changes at 50k Docs

| Component | Current (500 docs) | At 50k Docs |
|-----------|-------------------|-------------|
| Vector store | In-memory FAISS | Pinecone / Weaviate sharded |
| Sparse index | In-memory dict | Elasticsearch cluster |
| Embedding | Single machine | Distributed GPU cluster |
| Hybrid retrieval | Custom RRF | Weaviate native hybrid |
| Re-ranking | Cross-encoder | Fine-tuned MiniLM |
| Generation | GPT-4o | Fine-tuned Mistral-7B |
| Ingest | Sequential | Ray/Celery distributed |

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    INGEST PIPELINE                              │
│  PDFs → pdfplumber → Section-aware chunker → Embedding model   │
│           ↓                                        ↓            │
│    BM25 inverted index              FAISS HNSW vector index     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    QUERY PIPELINE                               │
│                                                                 │
│  Query → [Dense embed] → FAISS top-15                          │
│        → [BM25 tokenize] → Elasticsearch top-15                │
│                    ↓                                           │
│             RRF Fusion (top-20)                                │
│                    ↓                                           │
│         Cross-encoder re-rank (top-5)                          │
│                    ↓                                           │
│  Hallucination guard: confidence check                         │
│                    ↓                                           │
│  LLM (GPT-4o/Claude) with strict grounding prompt             │
│                    ↓                                           │
│  Post-generation grounding verification                        │
│                    ↓                                           │
│  { answer, sources[{doc, page, chunk}], confidence }          │
└─────────────────────────────────────────────────────────────────┘
```
