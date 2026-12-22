import json
from pathlib import Path

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

DOCS = json.loads(Path("docs.json").read_text(encoding="utf-8"))
GOLDEN = json.loads(Path("golden_set.json").read_text(encoding="utf-8"))

DOC_IDS = [d["id"] for d in DOCS]
DOC_TEXTS = [d["text"] for d in DOCS]
ID_TO_IDX = {d["id"]: i for i, d in enumerate(DOCS)}

print("Loading embedding model & reranker (first run downloads ~150MB)...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Precompute embeddings once for all docs
doc_embs = embedder.encode(DOC_TEXTS, normalize_embeddings=True)

# 1. Scratch Cosine Search (M1-style NumPy dot product on normalized vectors)
def retrieve_scratch_cosine(query: str, k: int = 5) -> list[str]:
    q_emb = embedder.encode([query], normalize_embeddings=True)[0]
    scores = doc_embs @ q_emb  # cosine similarity
    top_idx = np.argsort(scores)[::-1][:k]
    return [DOC_IDS[i] for i in top_idx]

# 2. Chroma Vector Database
chroma_client = chromadb.Client()
collection = chroma_client.create_collection("handbook_docs")
collection.add(
    ids=DOC_IDS,
    documents=DOC_TEXTS,
    embeddings=doc_embs.tolist(),
    metadatas=[{"doc": d["doc"], "page": d["page"]} for d in DOCS],
)

def retrieve_chroma(query: str, k: int = 5) -> list[str]:
    q_emb = embedder.encode([query], normalize_embeddings=True)[0].tolist()
    res = collection.query(query_embeddings=[q_emb], n_results=k)
    return res["ids"][0]

# 3. Hybrid Search (BM25 + Dense RRF) + Cross-Encoder Reranker
tokenized_corpus = [t.lower().split() for t in DOC_TEXTS]
bm25 = BM25Okapi(tokenized_corpus)

def retrieve_hybrid_rerank(query: str, k: int = 5, candidates: int = 10) -> list[str]:
    # Dense top candidates from Chroma
    dense_ids = retrieve_chroma(query, k=candidates)

    # BM25 keyword top candidates
    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_top_idx = np.argsort(bm25_scores)[::-1][:candidates]
    bm25_ids = [DOC_IDS[i] for i in bm25_top_idx]

    # Reciprocal Rank Fusion (RRF)
    rrf = {}
    for rank, doc_id in enumerate(dense_ids, start=1):
        rrf[doc_id] = rrf.get(doc_id, 0.0) + 1.0 / (60 + rank)
    for rank, doc_id in enumerate(bm25_ids, start=1):
        rrf[doc_id] = rrf.get(doc_id, 0.0) + 1.0 / (60 + rank)

    fused_ids = sorted(rrf.keys(), key=lambda x: rrf[x], reverse=True)[:candidates]

    # Rerank fused candidates with Cross-Encoder
    pairs = [[query, DOC_TEXTS[ID_TO_IDX[doc_id]]] for doc_id in fused_ids]
    ce_scores = reranker.predict(pairs)
    reranked = sorted(zip(fused_ids, ce_scores), key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, _ in reranked[:k]]

def evaluate(name: str, fn) -> dict:
    hits_at_1 = 0
    hits_at_5 = 0
    mrr_sum = 0.0

    for item in GOLDEN:
        preds = fn(item["q"], k=5)
        gold = item["gold_id"]
        if preds and preds[0] == gold:
            hits_at_1 += 1
        if gold in preds:
            hits_at_5 += 1
            rank = preds.index(gold) + 1
            mrr_sum += 1.0 / rank

    n = len(GOLDEN)
    return {
        "method": name,
        "recall@1": (hits_at_1 / n) * 100,
        "recall@5": (hits_at_5 / n) * 100,
        "mrr": mrr_sum / n,
    }

def main():
    results = [
        evaluate("1. Scratch Cosine (NumPy)", retrieve_scratch_cosine),
        evaluate("2. Chroma Vector DB", retrieve_chroma),
        evaluate("3. Hybrid (BM25 + Dense) + Reranker", retrieve_hybrid_rerank),
    ]

    print("\n=== RETRIEVAL BENCHMARK (Copy into README.md) ===")
    print("| Method | Recall@1 | Recall@5 | MRR |")
    print("| :--- | :---: | :---: | :---: |")
    for r in results:
        print(f"| {r['method']} | {r['recall@1']:.1f}% | **{r['recall@5']:.1f}%** | {r['mrr']:.3f} |")

    Path("eval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved results to eval_results.json")

if __name__ == "__main__":
    main()