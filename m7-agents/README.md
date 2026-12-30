# M7: Agent from Scratch — Tool Calling & the Agent Loop

A framework-free Python agent using Ollama (`llama3.2`) with three tools (`calculator`, `web_search`, `read_file`), step-by-step execution traces, safe error handling, and a hard `max_steps=6` stopping limit.

## Evaluation on 10 Multi-Step Tasks

### Before vs. After Fixing Parallel Tool Calling & Grader

| Run | Configuration | Success Rate | Key Observations |
| :--- | :--- | :---: | :--- |
| Before fix (`USE_VAGUE_DESC=True`) | Parallel calls allowed + substring grader | 6/10 (60%) | Model guessed calculator inputs before reading `notes.txt` |
| Before fix (`USE_VAGUE_DESC=False`) | Parallel calls allowed + substring grader | 7/10 (70%) | Parallel call bug (`'monthly * 12'`); Task 2 false pass (`18000` inside `180000`); Task 9 false fail |
| After fix (`USE_VAGUE_DESC=False`) | 1 tool/step (`[:1]`) + regex word-boundary grader | **10/10 (100%)** | Clean Step 1 tool calls; zero errors or hallucinations |
| After fix (`USE_VAGUE_DESC=True`) | 1 tool/step (`[:1]`) + regex word-boundary grader | **10/10 (100%)** | Tool name alone (`calculator`) remained enough when explicitly named in the task |

## Key Findings from the Trace
- **Parallel tool calling was the main failure mode:** Restricting execution to one tool call per step (`msg.tool_calls[:1]`) and instructing the model to wait for results eliminated premature/hallucinated tool inputs.
- **Model shortcutting with mental math:** Once `notes.txt` was read on Step 1, `llama3.2` solved Tasks 1, 2, 3, and 10 directly in Step 2 without making a second `calculator` call. It passed all four here because the arithmetic was simple.
- **Tool names matter alongside descriptions:** Even with a vague calculator description (`"Does stuff with text or data."`), explicit prompts mentioning *"the calculator tool"* still routed correctly—showing tool naming is a strong cue for LLMs.
- **Grader bugs hide real behavior:** Exact substring checks caused both a false fail (`"cannot be found"` vs. `"not found"`) and a false pass (`"18000"` matching `"180000"`). Switching to regex word boundaries (`\b...\b`) fixed evaluation accuracy.
- **Safety stop worked:** Invalid tool inputs and missing files returned clean error strings back to the model without crashing the loop, and `max_steps=6` guarantees termination.

## How to Run
```powershell
uv venv
.venv\Scripts\activate
uv pip install openai ddgs python-dotenv
python agent.py
```