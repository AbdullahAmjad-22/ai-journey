import json
import os
import re
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

PROVIDERS = {
    "ollama": {
        "name": "Ollama (llama3.2)",
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",
        "model": "llama3.2",  # Change if your `ollama list` shows a different model
    },
    "gemini": {
        "name": "Gemini (gemini-2.5-flash)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key": os.getenv("GEMINI_API_KEY", ""),
        "model": "gemini-2.5-flash",
    },
}

FIELDS = ["role", "company", "location", "remote", "salary_min", "salary_max"]


class JobAd(BaseModel):
    role: str = Field(..., description="Job title without extra parenthetical tech stack if avoidable")
    company: str = Field(..., description="Hiring company name")
    location: str = Field(..., description="City name, or 'Remote' if fully remote")
    remote: bool = Field(..., description="True if fully remote or WFH option explicitly stated, else False")
    salary_min: Optional[int] = Field(None, description="Minimum annual salary as integer, or null if unlisted")
    salary_max: Optional[int] = Field(None, description="Maximum annual salary as integer, or null if unlisted")


PROMPTS = {
    "v1_basic": (
        "Extract role, company, location, remote (true/false), salary_min (int or null), "
        "and salary_max (int or null) from the job ad. Return ONLY valid JSON."
    ),
    "v2_fewshot": """You are a strict information extraction engine.
Extract the following JSON fields from the job ad inside <job_ad> tags:
- role (string): Job title only (drop extra parenthetical stack notes like "(Next.js)" or "(Flutter)").
- company (string): Exact hiring company name.
- location (string): City name if specified (even for hybrid/WFH), otherwise "Remote".
- remote (boolean): true if fully remote, remote-first, work from anywhere, or WFH option is mentioned; false for onsite or hybrid only.
- salary_min (integer or null): Annual minimum as plain integer (e.g. $90k -> 90000). Use 0 for "unpaid". Use null if not listed or undisclosed.
- salary_max (integer or null): Annual maximum as plain integer. If flat salary (e.g. $80,000 flat), set both min and max to 80000. Use 0 for "unpaid". Use null if unlisted.

Examples:
<job_ad>Junior Dev at AlphaCo. Remote. $50k-$70k.</job_ad>
{"role": "Junior Dev", "company": "AlphaCo", "location": "Remote", "remote": true, "salary_min": 50000, "salary_max": 70000}

<job_ad>ML Intern (PyTorch) at BetaAI, Austin onsite. Unpaid.</job_ad>
{"role": "ML Intern", "company": "BetaAI", "location": "Austin", "remote": false, "salary_min": 0, "salary_max": 0}

Return ONLY raw JSON matching this schema. No markdown fences or extra text.""",
}


def strip_code_fences(text: str) -> str:
    text = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    return match.group(1).strip() if match else text


def extract_with_retry(
    client: OpenAI, model: str, system_prompt: str, ad_text: str, max_retries: int = 3
) -> tuple[Optional[JobAd], int]:
    """Returns (validated JobAd or None, retries_used)."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"<job_ad>{ad_text}</job_ad>"},
    ]

    for attempt in range(max_retries):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0,
        )
        raw = resp.choices[0].message.content or ""
        cleaned = strip_code_fences(raw)

        try:
            data = json.loads(cleaned)
            validated = JobAd.model_validate(data)
            return validated, attempt
        except (json.JSONDecodeError, ValidationError) as err:
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your output failed validation:\n{err}\n"
                        f"Fix the issue and return ONLY valid JSON matching the JobAd schema."
                    ),
                }
            )
    return None, max_retries


def is_field_match(field: str, pred_val, gold_val) -> bool:
    if isinstance(gold_val, str) and isinstance(pred_val, str):
        return pred_val.strip().lower() == gold_val.strip().lower()
    return pred_val == gold_val


def run_eval():
    dataset = json.loads(Path("dataset.json").read_text(encoding="utf-8"))
    summary_rows = []

    for provider_key, cfg in PROVIDERS.items():
        if provider_key == "gemini" and not cfg["api_key"]:
            print("Skipping Gemini: GEMINI_API_KEY not found in .env")
            continue

        client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=30.0)

        for prompt_name, system_prompt in PROMPTS.items():
            print(f"\nRunning {cfg['name']} | {prompt_name} on {len(dataset)} examples...")
            correct = {f: 0 for f in FIELDS}
            total_retries = 0
            failures = 0

            for item in dataset:
                try:
                    pred, retries = extract_with_retry(
                        client, cfg["model"], system_prompt, item["text"]
                    )
                    total_retries += retries
                except Exception as err:
                    print(f"  [Example {item['id']}] API error: {err}")
                    failures += 1
                    continue

                if pred is None:
                    failures += 1
                    continue

                pred_dict = pred.model_dump()
                for f in FIELDS:
                    if is_field_match(f, pred_dict[f], item["label"][f]):
                        correct[f] += 1

            n = len(dataset)
            field_accs = {f: (correct[f] / n) * 100 for f in FIELDS}
            avg_acc = sum(field_accs.values()) / len(FIELDS)

            summary_rows.append(
                {
                    "model": cfg["name"],
                    "prompt": prompt_name,
                    "accs": field_accs,
                    "avg": avg_acc,
                    "retries": total_retries,
                    "failures": failures,
                }
            )
            print(
                f"  Done | Avg Acc: {avg_acc:.1f}% | Retries: {total_retries} | Invalid/Failed: {failures}"
            )

    print("\n=== ACCURACY PER FIELD (Copy into README.md) ===")
    header = "| Model | Prompt | " + " | ".join(FIELDS) + " | Avg | Retries | Invalid |"
    sep = "| :--- | :--- | " + " | ".join([":---:"] * (len(FIELDS) + 3)) + " |"
    print(header)
    print(sep)
    for r in summary_rows:
        scores = " | ".join(f"{r['accs'][f]:.0f}%" for f in FIELDS)
        print(
            f"| {r['model']} | {r['prompt']} | {scores} | **{r['avg']:.1f}%** | {r['retries']} | {r['failures']} |"
        )

    Path("results.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print("\nSaved raw benchmark results to results.json")


if __name__ == "__main__":
    run_eval()