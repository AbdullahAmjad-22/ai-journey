import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError

load_dotenv()

# ============================================================
# Provider Configs (Both use the OpenAI-compatible API format)
# Update model names / published prices as needed
# ============================================================
PROVIDERS = {
    "local": {
        "name": "Ollama (Local)",
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",  # Ollama ignores this, but the SDK requires a string
        "model": "llama3.2",  # Change to match your `ollama list` output
        "input_price_per_1m": 0.00,
        "output_price_per_1m": 0.00,
    },
    "hosted": {
        "name": "Gemini (Google AI Studio Free/Published Ref)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key": os.getenv("GEMINI_API_KEY", ""),
        "model": "gemini-2.5-flash",
        # Example published reference rate ($/1M tokens) for cost estimation
        "input_price_per_1m": 0.30,
        "output_price_per_1m": 2.50,
    },
}

HISTORY_FILE = Path("chat_history.json")
SYSTEM_PROMPT = "You are a concise, helpful AI engineering assistant."


def make_client(provider_key: str) -> tuple[OpenAI, dict]:
    cfg = PROVIDERS[provider_key]
    if provider_key == "hosted" and not cfg["api_key"]:
        raise ValueError("Missing GEMINI_API_KEY in .env file.")
    client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=30.0)
    return client, cfg


def estimate_tokens(text: str) -> int:
    """Rough fallback estimate (~4 chars per token) if a server omits stream usage."""
    return max(1, len(text) // 4)


def calc_cost(tokens_in: int, tokens_out: int, cfg: dict) -> float:
    return (
        (tokens_in / 1_000_000) * cfg["input_price_per_1m"]
        + (tokens_out / 1_000_000) * cfg["output_price_per_1m"]
    )


def save_history(messages: list[dict], totals: dict) -> None:
    payload = {"totals": totals, "messages": messages}
    HISTORY_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def stream_chat(
    provider_key: str,
    messages: list[dict],
    temperature: float = 0.7,
    max_tokens: int = 512,
    max_retries: int = 3,
) -> tuple[str, int, int, float]:
    """Unified streaming chat function with exponential backoff retries."""
    client, cfg = make_client(provider_key)

    for attempt in range(1, max_retries + 1):
        try:
            stream = client.chat.completions.create(
                model=cfg["model"],
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                stream_options={"include_usage": True},
            )

            full_reply = ""
            tokens_in = None
            tokens_out = None

            print(f"\n[{cfg['name']} | {cfg['model']}]: ", end="", flush=True)
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    piece = chunk.choices[0].delta.content
                    print(piece, end="", flush=True)
                    full_reply += piece
                if getattr(chunk, "usage", None):
                    tokens_in = chunk.usage.prompt_tokens
                    tokens_out = chunk.usage.completion_tokens
            print()

            # Fallback token estimate if provider didn't return usage in stream
            if tokens_in is None:
                joined_in = " ".join(m["content"] for m in messages)
                tokens_in = estimate_tokens(joined_in)
            if tokens_out is None:
                tokens_out = estimate_tokens(full_reply)

            cost = calc_cost(tokens_in, tokens_out, cfg)
            return full_reply, tokens_in, tokens_out, cost

        except (RateLimitError, APITimeoutError, APIConnectionError) as err:
            if attempt == max_retries:
                raise RuntimeError(f"Failed after {max_retries} retries: {err}") from err
            wait = 2 ** attempt
            print(f"\n[Warning] {type(err).__name__} — retrying in {wait}s (attempt {attempt}/{max_retries})...")
            time.sleep(wait)
        except APIStatusError as err:
            raise RuntimeError(f"API error ({err.status_code}): {err.message}") from err


def print_cost_report(totals: dict, current_provider: str) -> None:
    calls = totals["calls"]
    if calls == 0:
        print("\nNo calls logged yet.")
        return

    avg_in = totals["tokens_in"] / calls
    avg_out = totals["tokens_out"] / calls
    hosted_cfg = PROVIDERS["hosted"]
    est_per_conv = calc_cost(int(avg_in), int(avg_out), hosted_cfg)
    est_1000_convs = est_per_conv * 1000

    print("\n--- Token & Cost Summary ---")
    print(f"Active provider   : {PROVIDERS[current_provider]['name']}")
    print(f"Total turns logged: {calls}")
    print(f"Total tokens in   : {totals['tokens_in']}")
    print(f"Total tokens out  : {totals['tokens_out']}")
    print(f"Session cost ($)  : ${totals['cost']:.6f}")
    print(
        f"Projected cost for 1,000 single-turn calls on hosted ref rate "
        f"(${hosted_cfg['input_price_per_1m']}/${hosted_cfg['output_price_per_1m']} per 1M): "
        f"${est_1000_convs:.4f}"
    )
    print("----------------------------")


def main() -> None:
    current_provider = "local"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    totals = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost": 0.0}

    print("=== M4 Model-Switching Chatbot ===")
    print("Commands: /switch (local <-> hosted) | /cost | /quit")

    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue
        if user_input == "/quit":
            save_history(messages, totals)
            print_cost_report(totals, current_provider)
            print(f"Saved conversation history to {HISTORY_FILE.resolve()}")
            break
        if user_input == "/switch":
            current_provider = "hosted" if current_provider == "local" else "local"
            print(f"Switched to: {PROVIDERS[current_provider]['name']} ({PROVIDERS[current_provider]['model']})")
            continue
        if user_input == "/cost":
            print_cost_report(totals, current_provider)
            continue

        messages.append({"role": "user", "content": user_input})
        try:
            reply, t_in, t_out, cost = stream_chat(current_provider, messages)
            messages.append({"role": "assistant", "content": reply})

            totals["calls"] += 1
            totals["tokens_in"] += t_in
            totals["tokens_out"] += t_out
            totals["cost"] += cost

            print(f"[Log] tokens_in={t_in} | tokens_out={t_out} | call_cost=${cost:.6f}")
            save_history(messages, totals)
        except Exception as err:
            # Remove the failed user turn so history stays clean
            messages.pop()
            print(f"\n[Error] Request did not complete (app still running): {err}")


if __name__ == "__main__":
    main()