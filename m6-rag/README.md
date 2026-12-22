# M6: Embeddings & RAG — AskMyDocs

A local Retrieval-Augmented Generation (RAG) benchmark and cited document Q&A chatbot (`AskMyDocs`) evaluated on a 30-question golden set.

## Evaluation Table (`recall@1`, `recall@5`, `MRR`)
| Method | Recall@1 | Recall@5 | MRR |
| :--- | :---: | :---: | :---: |
| 1. Scratch Cosine (NumPy) | 96.7% | **100.0%** | 0.983 |
| 2. Chroma Vector DB | 96.7% | **100.0%** | 0.983 |
| 3. Hybrid (BM25 + Dense) + Reranker | 100.0% | **100.0%** | 1.000 |

## Features
- **3 Retrieval Pipelines:** NumPy cosine search, Chroma vector DB, and Hybrid (BM25 + Dense RRF) + Cross-Encoder reranker
- **Grounded Citations:** Every answer cites the exact document and page (`[handbook.pdf, Page X]`)
- **"I don't know" Path:** Rejects out-of-scope questions when reranker confidence falls below threshold

## How to Run
```powershell
uv venv
.venv\Scripts\activate
uv pip install numpy chromadb rank-bm25 sentence-transformers openai python-dotenv
python rag_eval.py
python ask_my_docs.py
```