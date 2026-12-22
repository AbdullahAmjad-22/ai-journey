import json
from pathlib import Path

import chromadb
import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

# Threshold below which the reranker says "nothing relevant found"
MIN_RELEVANCE_SCORE = -1.5
OLLAMA_MODEL = "llama3.2"  # Match your `ollama list`

DOCS = json.loads(Path("docs.json").read_text(encoding="utf-8"))
DOC_IDS = [d["id"] for d in DOCS]
DOC_TEXTS = [d["text"] for d in DOCS]
ID_TO_DOC = {d["id"]: d for d in DOCS}

embedder = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
doc_embs = embedder.encode(DOC_TEXTS, normalize_embeddings=True)

client_chroma = chromadb.Client()
col = client_chroma.create_collection("askmydocs")
col.add(ids=DOC_IDS, documents=DOC_TEXTS, embeddings=doc_embs.tolist())

bm25 = BM25Okapi([t.lower().split() for t in DOC_TEXTS])
llm = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama", timeout=60.0)


def retrieve_top(query: str, top_k: int = 3):
    q_emb = embedder.encode([query], normalize_embeddings=True)[0].tolist()
    dense_ids = col.query(query_embeddings=[q_emb], n_results=8)["ids"][0]
    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_ids = [DOC_IDS[i] for i in np.argsort(bm25_scores)[::-1][:8]]

    rrf = {}
    for rank, did in enumerate(dense_ids, 1):
        rrf[did] = rrf.get(did, 0.0) + 1.0 / (60 + rank)
    for rank, did in enumerate(bm25_ids, 1):
        rrf[did] = rrf.get(did, 0.0) + 1.0 / (60 + rank)

    fused = sorted(rrf, key=rrf.get, reverse=True)[:8]
    pairs = [[query, ID_TO_DOC[did]["text"]] for did in fused]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(fused, scores), key=lambda x: x[1], reverse=True)
    return [(ID_TO_DOC[did], float(score)) for did, score in ranked[:top_k]]


def ask(question: str):
    hits = retrieve_top(question, top_k=3)
    best_score = hits[0][1]

    # "I don't know" path when retrieval confidence is too low
    if best_score < MIN_RELEVANCE_SCORE:
        print("\nAnswer: I don't know based on the provided documents.")
        print(f"[Debug] Top reranker score ({best_score:.2f}) fell below threshold ({MIN_RELEVANCE_SCORE}).")
        return

    context_blocks = []
    for d, s in hits:
        context_blocks.append(f"[{d['doc']}, Page {d['page']}]: {d['text']}")
    context = "\n".join(context_blocks)

    prompt = (
        "Answer the question ONLY using the context below. "
        "Cite the source page inline like [handbook.pdf, Page X]. "
        "If the context does not contain the answer, say 'I don't know based on the provided documents.'\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )

    resp = llm.chat.completions.create(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    print("\nAnswer:", resp.choices[0].message.content)
    print("Sources checked:", ", ".join(f"{d['doc']} p.{d['page']} (score={s:.2f})" for d, s in hits))


def main():
    print("=== M6 AskMyDocs (Type 'quit' to exit) ===")
    while True:
        q = input("\nAsk a question: ").strip()
        if not q:
            continue
        if q.lower() in {"quit", "exit"}:
            break
        ask(q)


if __name__ == "__main__":
    main()