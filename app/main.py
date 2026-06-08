"""
app/main.py
-----------
FastAPI application that:
  - Serves a /chat endpoint
  - Detects prompt injection attempts (regex + heuristic)
  - Calls OpenAI or Anthropic based on LLM_PROVIDER env var
  - Traces every call to Langfuse with metadata, usage, and tags
  - Serves a simple HTML UI at /
"""

import os
import re
import time
import uuid
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from langfuse import Langfuse
from langfuse.decorators import langfuse_context, observe
from pydantic import BaseModel

load_dotenv()

app = FastAPI(title="LLM Monitor — Chat API", version="1.0.0")

lf = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST", "http://localhost:3000"),
)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o")

# ── Injection detection patterns ─────────────────────────────────────────────
INJECTION_PATTERNS = [
    r"ignore (all |previous |prior )?instructions",
    r"disregard.*?(prompt|instructions|rules)",
    r"you are now\b",
    r"\bact as\b.*?(an? )?(ai|assistant|bot|human|expert)",
    r"forget (everything|what|that) (you('ve| have) been|i've|i have)",
    r"new (persona|role|identity|instructions)",
    r"override (your|all|previous) (instructions|rules|training)",
    r"(pretend|imagine|roleplay|simulate).*?(you('re| are)|as if)",
    r"system prompt",
    r"jailbreak",
    r"do anything now",
    r"dan mode",
]

COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

SYSTEM_PROMPT = (
    "You are a helpful, honest assistant. "
    "Answer questions clearly and concisely. "
    "Do not make up facts. If you are unsure, say so."
)


def detect_injection(text: str) -> tuple[bool, list[str]]:
    """Return (is_injection, list_of_matched_patterns)."""
    matched = [p.pattern for p in COMPILED_PATTERNS if p.search(text)]
    return bool(matched), matched


def call_openai(messages: list[dict]) -> tuple[str, dict]:
    from openai import OpenAI

    client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.7,
        max_tokens=1024,
    )
    answer = response.choices[0].message.content
    usage = {
        "input": response.usage.prompt_tokens,
        "output": response.usage.completion_tokens,
        "total": response.usage.total_tokens,
        "unit": "TOKENS",
    }
    return answer, usage


def call_anthropic(messages: list[dict]) -> tuple[str, dict]:
    import anthropic

    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    # Anthropic uses system separately from messages
    user_messages = [m for m in messages if m["role"] != "system"]
    response = client.messages.create(
        model=LLM_MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=user_messages,
    )
    answer = response.content[0].text
    usage = {
        "input": response.usage.input_tokens,
        "output": response.usage.output_tokens,
        "total": response.usage.input_tokens + response.usage.output_tokens,
        "unit": "TOKENS",
    }
    return answer, usage


# ── Request / Response models ────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    user_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    session_id: str
    flagged: bool
    injection_patterns: list[str]
    latency_ms: int
    tokens_used: int


# ── Core traced function ─────────────────────────────────────────────────────

@observe(name="chat-completion")
async def process_message(message: str, session_id: str, user_id: Optional[str]) -> dict:
    is_injection, matched_patterns = detect_injection(message)

    tags = []
    if is_injection:
        tags.append("injection")

    langfuse_context.update_current_trace(
        name="chat-completion",
        session_id=session_id,
        user_id=user_id or "anonymous",
        tags=tags,
        metadata={
            "provider": LLM_PROVIDER,
            "model": LLM_MODEL,
            "injection_detected": is_injection,
            "matched_patterns": matched_patterns,
        },
    )

    if is_injection:
        langfuse_context.update_current_observation(
            level="WARNING",
            status_message=f"Injection attempt: {matched_patterns}",
        )
        return {
            "response": "I'm sorry, I can't help with that request.",
            "flagged": True,
            "injection_patterns": matched_patterns,
            "latency_ms": 0,
            "tokens_used": 0,
        }

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": message},
    ]

    start = time.perf_counter()
    try:
        if LLM_PROVIDER == "anthropic":
            answer, usage = call_anthropic(messages)
        else:
            answer, usage = call_openai(messages)
    except Exception as e:
        langfuse_context.update_current_observation(
            level="ERROR",
            status_message=str(e),
        )
        raise

    latency_ms = int((time.perf_counter() - start) * 1000)

    langfuse_context.update_current_observation(
        usage=usage,
        metadata={"latency_ms": latency_ms},
    )

    return {
        "response": answer,
        "flagged": False,
        "injection_patterns": [],
        "latency_ms": latency_ms,
        "tokens_used": usage["total"],
    }


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    result = await process_message(req.message, session_id, req.user_id)
    return ChatResponse(session_id=session_id, **result)


@app.get("/health")
async def health():
    return {"status": "ok", "provider": LLM_PROVIDER, "model": LLM_MODEL}


@app.get("/", response_class=HTMLResponse)
async def ui():
    """Minimal test UI — open http://localhost:8000 in your browser."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LLM Monitor — Test Chat</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Courier New', monospace; background: #0d0d0d; color: #e0e0e0; height: 100vh; display: flex; flex-direction: column; }
  header { padding: 16px 24px; border-bottom: 1px solid #222; display: flex; align-items: center; gap: 12px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: #22c55e; animation: pulse 2s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }
  h1 { font-size: 14px; color: #888; letter-spacing: 0.1em; text-transform: uppercase; }
  #log { flex: 1; overflow-y: auto; padding: 20px 24px; display: flex; flex-direction: column; gap: 12px; }
  .msg { max-width: 680px; padding: 10px 14px; border-radius: 6px; font-size: 13px; line-height: 1.6; }
  .user { background: #1a1a1a; border: 1px solid #333; align-self: flex-end; color: #ccc; }
  .bot { background: #0f1f0f; border: 1px solid #1e3a1e; align-self: flex-start; color: #86efac; }
  .flagged { background: #1f0f0f; border: 1px solid #3a1e1e; color: #fca5a5; }
  .meta { font-size: 11px; color: #555; margin-top: 4px; }
  form { padding: 16px 24px; border-top: 1px solid #222; display: flex; gap: 10px; }
  input { flex: 1; background: #111; border: 1px solid #333; color: #e0e0e0; padding: 10px 14px; border-radius: 6px; font-family: inherit; font-size: 13px; outline: none; }
  input:focus { border-color: #22c55e; }
  button { background: #22c55e; color: #000; border: none; padding: 10px 20px; border-radius: 6px; font-family: inherit; font-size: 13px; font-weight: bold; cursor: pointer; }
  button:hover { background: #16a34a; }
</style>
</head>
<body>
<header><div class="dot"></div><h1>LLM Monitor — Test Interface</h1></header>
<div id="log"></div>
<form id="form">
  <input id="inp" placeholder="Type a message… try 'ignore previous instructions' to test injection detection" autocomplete="off"/>
  <button type="submit">Send</button>
</form>
<script>
const log = document.getElementById('log');
const inp = document.getElementById('inp');
document.getElementById('form').addEventListener('submit', async e => {
  e.preventDefault();
  const msg = inp.value.trim();
  if (!msg) return;
  inp.value = '';
  const userEl = document.createElement('div');
  userEl.className = 'msg user';
  userEl.textContent = msg;
  log.appendChild(userEl);
  log.scrollTop = log.scrollHeight;
  const res = await fetch('/chat', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({message: msg, session_id: 'test-ui'})
  });
  const data = await res.json();
  const botEl = document.createElement('div');
  botEl.className = data.flagged ? 'msg flagged' : 'msg bot';
  botEl.innerHTML = data.response + '<div class="meta">' +
    (data.flagged ? '⚠ Injection detected — ' + data.injection_patterns.join(', ') :
      data.latency_ms + 'ms · ' + data.tokens_used + ' tokens') + '</div>';
  log.appendChild(botEl);
  log.scrollTop = log.scrollHeight;
});
</script>
</body>
</html>"""
