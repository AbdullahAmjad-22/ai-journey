# M5: Document Extractor — Prompting & Structured Output

A validated job-ad extractor (raw text in, Pydantic-validated JSON out) benchmarked across **2 prompt versions × 2 models** on 20 labeled examples.

## Benchmark Results (Accuracy per Field)
| Model | Prompt | role | company | location | remote | salary_min | salary_max | Avg | Retries | Invalid |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ollama (llama3.2) | v1_basic | 95% | 95% | 60% | 95% | 85% | 85% | **85.8%** | 11 | 1 |
| Ollama (llama3.2) | v2_fewshot | 100% | 100% | 100% | 100% | 90% | 90% | **96.7%** | 0 | 0 |
| Gemini (gemini-2.5-flash) | v1_basic | 65% | 70% | 60% | 70% | 70% | 70% | **67.5%** | 3 | 6 |
| Gemini (gemini-2.5-flash) | v2_fewshot | 70% | 70% | 70% | 70% | 70% | 70% | **70.0%** | 0 | 6 |

## Cheapest Setup That Is Good Enough
-**Winner:** Ollama (`llama3.2`) + `v2_fewshot`

-**Why:** It achieved **96.7% average accuracy** with **0 retries**, **0 failures**, **$0 API cost**, and no rate limits. While Gemini (`gemini-2.5-flash`) with `v2_fewshot` scored **100% on the 14 calls that went through** (0 retries), the free tier returned `429` rate-limit errors on 6/20 consecutive requests in each run—bringing its effective success rate down to **70.0%** without throttling/backoff.

## Key Takeaways
- Adding delimiters (`<job_ad>`), explicit rules, and 2 few-shot examples (`v2_fewshot`) reduced formatting errors and improved accuracy on edge cases like `unpaid -> 0` and flat salaries.
- Pydantic validation with an automatic retry loop feeding the exact error message back ensures the caller never receives invalid JSON.

## How to Run
```powershell
uv venv
.venv\Scripts\activate
uv pip install openai pydantic python-dotenv
python extractor.py
```