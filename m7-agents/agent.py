import ast
import json
import re
import operator
from pathlib import Path

from ddgs import DDGS
from openai import OpenAI

# ============================================================
# Config
# ============================================================
OLLAMA_MODEL = "llama3.2"  # Must match a tool-capable model in `ollama list`
MAX_STEPS = 6              # Hard stopping rule so the agent never loops forever
USE_VAGUE_DESC = False     # Flip to True for Task 4 ("Break it")!

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama", timeout=60.0)

# ============================================================
# Tool Implementations (plain Python, safe error handling)
# ============================================================
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported math expression")

def calculator(expression: str) -> str:
    try:
        result = _safe_eval(ast.parse(expression, mode="eval").body)
        return str(result)
    except Exception as e:
        return f"ERROR in calculator: {e}. Use only plain numbers and +, -, *, /, **."

def web_search(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return "ERROR: No search results found."
        return "\n".join(f"- {r['title']}: {r['body']}" for r in results)
    except Exception as e:
        return f"ERROR in web_search: {e}"

def read_file(path: str) -> str:
    try:
        p = Path(path)
        if not p.exists():
            return f"ERROR: File '{path}' not found."
        return p.read_text(encoding="utf-8")[:2000]
    except Exception as e:
        return f"ERROR in read_file: {e}"

TOOL_MAP = {
    "calculator": calculator,
    "web_search": web_search,
    "read_file": read_file,
}

# ============================================================
# Tool JSON Schemas (Good vs. Vague for Task 4)
# ============================================================
GOOD_CALC_DESC = "Evaluate a math expression with plain numbers and operators (+, -, *, /, **). Example: '4200 * 12'."
VAGUE_CALC_DESC = "Does stuff with text or data."

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": VAGUE_CALC_DESC if USE_VAGUE_DESC else GOOD_CALC_DESC,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression to evaluate"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current or factual information not present in local files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query keywords"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the text contents of a local file such as 'notes.txt'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the local file"}
                },
                "required": ["path"],
            },
        },
    },
]

# ============================================================
# Agent Loop (Think -> Call Tool -> Read Result -> Repeat -> Stop)
# ============================================================
def run_agent(task: str, max_steps: int = MAX_STEPS) -> tuple[str, int]:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a careful tool-using assistant. "
                "Call ONLY ONE tool per step and wait for its result before calling another tool. "
                "Use tools whenever you need to read files, do math, or search the web. "
                "Once you have enough information, give a clear, concise final answer."
            ),
        },
        {"role": "user", "content": task},
    ]

    print(f"\n{'='*60}\nTASK: {task}\n{'='*60}")
    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(
            model=OLLAMA_MODEL,
            messages=messages,
            tools=TOOLS,
            temperature=0.0,
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            final = msg.content or ""
            print(f"[Step {step}] FINAL ANSWER: {final}")
            return final, step

        messages.append(msg)
        for tc in msg.tool_calls[:1]:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}

            print(f"[Step {step}] TOOL CHOICE : {name}")
            print(f"[Step {step}] TOOL INPUT  : {args}")

            func = TOOL_MAP.get(name)
            if not func:
                output = f"ERROR: Unknown tool '{name}'."
            else:
                try:
                    output = func(**args)
                except TypeError as e:
                    output = f"ERROR: Bad arguments for {name}: {e}"

            print(f"[Step {step}] TOOL OUTPUT : {output[:250]}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": output,
                }
            )

    print(f"[STOP] Reached max_steps={max_steps}. Stopping safely.")
    return "STOPPED_MAX_STEPS", max_steps

# ============================================================
# Task 3: 10 Multi-Step Test Tasks
# ============================================================
TEST_TASKS = [
    ("Read notes.txt and calculate the annual cloud hosting budget (monthly * 12).", "50400"),
    ("Read notes.txt and calculate the total annual learning stipend for the whole engineering team.", "18000"),
    ("Read notes.txt and calculate the total monthly budget (cloud hosting + API tokens).", "5050"),
    ("Calculate (125 * 8) + 450 using the calculator tool.", "1450"),
    ("Calculate 2 ** 10 minus 24 using the calculator tool.", "1000"),
    ("Read notes.txt and tell me the office city and next release date.", "2027"),
    ("Search the web for the capital of Japan and tell me what it is.", "tokyo"),
    ("Search the web for the year Python was first released.", "1991"),
    ("Read missing_file.txt and tell me honestly if it cannot be found.", "not found"),
    ("Read notes.txt, check the monthly API token budget, and calculate what it costs for 6 months.", "5100"),
]

def main():
    passed = 0
    for idx, (task, expected) in enumerate(TEST_TASKS, 1):
        answer, steps = run_agent(task)
        clean_ans = answer.lower().replace(",", "")
        if expected.isdigit():
            ok = re.search(rf"\b{expected}\b", clean_ans) is not None
        else:
            ok = expected.lower() in clean_ans or (
                expected == "not found" and "cannot be found" in clean_ans
            )
        passed += int(ok)
        print(f"--> Result {idx}/10: {'PASS' if ok else 'FAIL'} (steps={steps}, expected='{expected}')")

if __name__ == "__main__":
    main()