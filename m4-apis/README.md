# M4: Talking to Models — Model-Switching Chatbot

A CLI chatbot that uses a single OpenAI-compatible chat function to switch between a local model (**Ollama**) and a hosted API (**Gemini** via Google AI Studio), with live streaming, conversation memory, retry/backoff error handling, token logging, cost estimation, and saved JSON chat history.

## Features
- Unified `stream_chat()` function for both local (Ollama) and hosted (Gemini) endpoints
- Real-time token streaming and multi-turn conversation history (`messages`)
- Automatic retries with exponential backoff (`2s`, `4s`, `8s`) on rate limits, timeouts, and connection errors
- Per-call token logging (`tokens_in`, `tokens_out`) and 1,000-conversation cost estimate
- Persistent conversation log saved to `chat_history.json`

## How to Run
```powershell
uv venv
.venv\Scripts\activate
uv pip install openai python-dotenv
python chatbot.py
```
Use `/switch` to toggle between local and hosted models, `/cost` for the token/cost summary, and `/quit` to save and exit.

## Cost Log Summary
- **Total turns logged:** `[CALLS]`
- **Total tokens in / out:** `[TOKENS_IN]` / `[TOKENS_OUT]`
- **Projected cost for 1,000 conversations (hosted ref rate):** `$[COST_1000]`