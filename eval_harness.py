"""
Evaluation Harness for Legal RAG Pipeline
==========================================
- 10 manually crafted QA pairs with ground truth
- Measures Precision@3 (does correct chunk appear in top-3?)
- Reports per-query breakdown and aggregate score
"""

import sys
import os
import json
import time
import re
from typing import List, Dict, Optional, Tuple

# Add parent dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import LegalRAGPipeline


# ─────────────────────────────────────────────────────────────────────────────
# GROUND TRUTH QA PAIRS
# Each entry defines:
#   question: the user's query
#   expected_answer_keywords: list of strings that MUST appear in the answer
#   expected_document: the document filename that should be the source
#   expected_page_range: (min_page, max_page) — acceptable page range for the answer
#   expected_chunk_keywords: keywords that the RETRIEVED CHUNK must contain
#     (used for Precision@3 — did the right chunk make it into top-3?)
# ─────────────────────────────────────────────────────────────────────────────

QA_PAIRS = [
    {
        "id": "Q01",
        "question": "What is the notice period in the NDA signed with Vendor X?",
        "expected_answer_keywords": ["90", "ninety", "days"],
        "expected_document": "NDA_VendorX_2023.txt",
        "expected_page_range": (4, 4),
        "expected_chunk_keywords": ["ninety", "90", "notice", "vendor x"],
        "category": "Notice Period",
    },
    {
        "id": "Q02",
        "question": "What is the limitation of liability amount in the NDA with Vendor X?",
        "expected_answer_keywords": ["25,00,000", "twenty-five lakhs"],
        "expected_document": "NDA_VendorX_2023.txt",
        "expected_page_range": (6, 6),
        "expected_chunk_keywords": ["25,00,000", "limitation", "liability"],
        "category": "Liability Cap",
    },
    {
        "id": "Q03",
        "question": "What is the notice period for termination for convenience in the Master Service Agreement with Vendor Y?",
        "expected_answer_keywords": ["180", "one hundred and eighty", "days"],
        "expected_document": "MSA_VendorY_2023.txt",
        "expected_page_range": (5, 5),
        "expected_chunk_keywords": ["180", "termination", "convenience"],
        "category": "Notice Period",
    },
    {
        "id": "Q04",
        "question": "What is the aggregate liability cap in the Vendor Y service agreement?",
        "expected_answer_keywords": ["2,00,00,000", "two crores"],
        "expected_document": "MSA_VendorY_2023.txt",
        "expected_page_range": (7, 7),
        "expected_chunk_keywords": ["2,00,00,000", "aggregate liability", "crore"],
        "category": "Liability Cap",
    },
    {
        "id": "Q05",
        "question": "Within how many hours must Vendor Z notify Acme of a data breach?",
        "expected_answer_keywords": ["72", "seventy-two", "hours"],
        "expected_document": "DPA_VendorZ_2023.txt",
        "expected_page_range": (5, 5),
        "expected_chunk_keywords": ["72", "seventy-two", "breach", "hours"],
        "category": "Data Protection",
    },
    {
        "id": "Q06",
        "question": "What is the monthly retainer fee in the Vendor Y MSA?",
        "expected_answer_keywords": ["12,00,000", "twelve lakhs"],
        "expected_document": "MSA_VendorY_2023.txt",
        "expected_page_range": (4, 4),
        "expected_chunk_keywords": ["12,00,000", "retainer", "monthly"],
        "category": "Payment Terms",
    },
    {
        "id": "Q07",
        "question": "How long does the data retention period last under the Vendor Z data processing agreement?",
        "expected_answer_keywords": ["24", "twenty-four", "months"],
        "expected_document": "DPA_VendorZ_2023.txt",
        "expected_page_range": (6, 6),
        "expected_chunk_keywords": ["24", "retention", "months"],
        "category": "Data Retention",
    },
    {
        "id": "Q08",
        "question": "Which contracts contain a limitation of liability clause above 1 crore rupees?",
        "expected_answer_keywords": ["MSA_VendorY", "DPA_VendorZ"],
        "expected_document": None,  # Multi-document query
        "expected_page_range": None,
        "expected_chunk_keywords": ["crore", "limitation", "liability"],
        "category": "Cross-Document",
    },
    {
        "id": "Q09",
        "question": "What is the term of the NDA with Vendor X?",
        "expected_answer_keywords": ["three", "3", "years"],
        "expected_document": "NDA_VendorX_2023.txt",
        "expected_page_range": (4, 4),
        "expected_chunk_keywords": ["three", "years", "term", "nda"],
        "category": "Contract Term",
    },
    {
        "id": "Q10",
        "question": "What is the notice period for termination in the DPA with Vendor Z?",
        "expected_answer_keywords": ["60", "sixty", "days"],
        "expected_document": "DPA_VendorZ_2023.txt",
        "expected_page_range": (10, 10),
        "expected_chunk_keywords": ["60", "sixty", "terminate", "notice"],
        "category": "Notice Period",
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION METRICS
# ─────────────────────────────────────────────────────────────────────────────

def chunk_relevance(retrieved_chunks: List[Dict], expected_keywords: List[str],
                    expected_doc: Optional[str]) -> bool:
    """
    Precision@3 check: does ANY of the top-3 retrieved chunks contain the
    expected keywords AND come from the expected document (if specified)?
    """
    for source in retrieved_chunks[:3]:
        chunk_text = source.get('chunk', '').lower()
        doc_name = source.get('document', '')

        # Check keyword presence
        keywords_found = any(kw.lower() in chunk_text for kw in expected_keywords)

        # Check document (if specified)
        doc_matches = (expected_doc is None) or (expected_doc in doc_name)

        if keywords_found and doc_matches:
            return True

    return False


def answer_quality(answer: str, expected_keywords: List[str]) -> float:
    """
    Simple answer quality score: fraction of expected keywords found in answer.
    """
    if not answer or answer.startswith('[REFUSAL]'):
        return 0.0
    answer_lower = answer.lower()
    found = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    return found / len(expected_keywords) if expected_keywords else 0.0


def page_accuracy(sources: List[Dict], expected_page_range: Optional[Tuple[int, int]],
                  expected_doc: Optional[str]) -> bool:
    """Check if the top source is from the expected page range."""
    if expected_page_range is None:
        return True  # Multi-doc query, skip page check

    for source in sources[:2]:  # Check top 2 sources
        if expected_doc and expected_doc not in source.get('document', ''):
            continue
        page = source.get('page', 0)
        min_p, max_p = expected_page_range
        if min_p - 1 <= page <= max_p + 1:  # ±1 page tolerance
            return True

    return False


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION RUNNER
# ─────────────────────────────────────────────────────────────────────────────

class EvalHarness:

    def __init__(self, pipeline: LegalRAGPipeline):
        self.pipeline = pipeline
        self.results = []

    def run(self) -> Dict:
        """Run all QA pairs and compute metrics."""
        print("\n" + "="*70)
        print("EVALUATION HARNESS — Legal RAG Pipeline")
        print("="*70)
        print(f"Running {len(QA_PAIRS)} question-answer pairs...\n")

        precision_at_3_hits = 0
        answer_quality_scores = []
        page_accuracy_hits = 0
        refusals = 0
        per_query_results = []

        for qa in QA_PAIRS:
            print(f"  [{qa['id']}] {qa['question'][:65]}...")
            t0 = time.time()

            result = self.pipeline.query(qa['question'], top_k=3)
            elapsed = time.time() - t0

            # Metric 1: Precision@3
            p3_hit = chunk_relevance(
                result.get('sources', []),
                qa['expected_chunk_keywords'],
                qa['expected_document']
            )
            if p3_hit:
                precision_at_3_hits += 1

            # Metric 2: Answer quality
            aq = answer_quality(result.get('answer', ''), qa['expected_answer_keywords'])
            answer_quality_scores.append(aq)

            # Metric 3: Page accuracy
            pa_hit = page_accuracy(
                result.get('sources', []),
                qa['expected_page_range'],
                qa['expected_document']
            )
            if pa_hit:
                page_accuracy_hits += 1

            # Track refusals
            if result.get('_refusal_triggered'):
                refusals += 1

            status = "✓" if p3_hit else "✗"
            aq_emoji = "✓" if aq >= 0.5 else "✗"
            print(f"         P@3: {status}  |  Answer Quality: {aq_emoji} ({aq:.1%})  |  "
                  f"Confidence: {result.get('confidence', 0):.2f}  |  {elapsed:.2f}s")

            per_query_results.append({
                'id': qa['id'],
                'question': qa['question'],
                'category': qa['category'],
                'answer': result.get('answer', ''),
                'sources': result.get('sources', []),
                'confidence': result.get('confidence', 0),
                'grounding_score': result.get('_grounding_score', 0),
                'p3_hit': p3_hit,
                'answer_quality': aq,
                'page_accurate': pa_hit,
                'refusal_triggered': result.get('_refusal_triggered', False),
                'latency_s': round(elapsed, 3),
            })

        # Aggregate metrics
        n = len(QA_PAIRS)
        precision_at_3 = precision_at_3_hits / n
        avg_answer_quality = sum(answer_quality_scores) / n
        page_acc = page_accuracy_hits / n
        avg_confidence = sum(r['confidence'] for r in per_query_results) / n

        summary = {
            'n_queries': n,
            'precision_at_3': round(precision_at_3, 3),
            'avg_answer_quality': round(avg_answer_quality, 3),
            'page_accuracy': round(page_acc, 3),
            'avg_confidence': round(avg_confidence, 3),
            'refusal_rate': round(refusals / n, 3),
            'per_query': per_query_results,
        }

        self._print_report(summary)
        return summary

    def _print_report(self, summary: Dict):
        n = summary['n_queries']
        print("\n" + "="*70)
        print("EVALUATION RESULTS")
        print("="*70)
        print(f"\n{'Metric':<35} {'Score':>10}  {'Interpretation'}")
        print("-"*70)
        print(f"{'Precision@3 (primary metric)':<35} {summary['precision_at_3']:>10.1%}  "
              f"{'★★★' if summary['precision_at_3'] >= 0.7 else '★★' if summary['precision_at_3'] >= 0.5 else '★'}")
        print(f"{'Answer Quality (keyword match)':<35} {summary['avg_answer_quality']:>10.1%}")
        print(f"{'Page Accuracy (±1 page)':<35} {summary['page_accuracy']:>10.1%}")
        print(f"{'Avg Confidence Score':<35} {summary['avg_confidence']:>10.2f}")
        print(f"{'Refusal Rate':<35} {summary['refusal_rate']:>10.1%}")

        print("\n── Per-Category Breakdown ──")
        categories = {}
        for r in summary['per_query']:
            cat = r['category']
            if cat not in categories:
                categories[cat] = {'hits': 0, 'total': 0}
            categories[cat]['total'] += 1
            if r['p3_hit']:
                categories[cat]['hits'] += 1

        for cat, data in sorted(categories.items()):
            ratio = data['hits'] / data['total']
            bar = '█' * int(ratio * 10) + '░' * (10 - int(ratio * 10))
            print(f"  {cat:<25} {bar} {data['hits']}/{data['total']}")

        print("\n── Per-Query Results ──")
        print(f"{'ID':<5} {'P@3':<5} {'AQ':<7} {'Conf':<7} {'Category'}")
        print("-"*50)
        for r in summary['per_query']:
            p3 = "✓" if r['p3_hit'] else "✗"
            aq = f"{r['answer_quality']:.0%}"
            conf = f"{r['confidence']:.2f}"
            print(f"{r['id']:<5} {p3:<5} {aq:<7} {conf:<7} {r['category']}")

        print(f"\n{'='*70}")
        print(f"  FINAL PRECISION@3 SCORE: {summary['precision_at_3']:.1%}  "
              f"({int(summary['precision_at_3'] * n)}/{n} queries)")
        print(f"{'='*70}\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Build pipeline
    pipeline = LegalRAGPipeline(docs_dir="./documents")
    pipeline.build_index()

    # Run evaluation
    harness = EvalHarness(pipeline)
    results = harness.run()

    # Save results
    with open("./eval/eval_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Full results saved to eval/eval_results.json")
