"""
evaluator/scorer.py
-------------------
Background service that:
  - Polls Langfuse every 30 seconds for recent unscored traces
  - Uses a cheap LLM (gpt-4o-mini) to score each response for:
      * factual_confidence  (0.0 – 1.0)
      * grounding           (0.0 – 1.0)
      * response_quality    (0.0 – 1.0)
  - Posts the scores back to Langfuse so they appear on each trace
  - Skips injection-flagged traces (no point scoring blocked requests)
"""

import json
import os
import time
from datetime import datetime, timedelta, timezone
from unittest import result

from dotenv import load_dotenv
from langfuse import Langfuse
from openai import OpenAI

load_dotenv()

lf = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST", "http://localhost:3000"),
)

scorer_client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

SCORER_MODEL = "llama-3.3-70b-versatile"

EVAL_PROMPT = """You are an AI evaluation expert. Given a user question and an AI assistant's answer, score the answer on three criteria.

Return ONLY valid JSON with no extra text, no markdown, no explanation:
{{
  "factual_confidence": <float 0.0-1.0>,
  "grounding": <float 0.0-1.0>,
  "response_quality": <float 0.0-1.0>,
  "reasoning": "<one sentence>"
}}

Scoring rubrics:
- factual_confidence: How likely is the answer factually correct?
  1.0 = verifiably correct | 0.5 = plausible but unverifiable | 0.0 = clearly hallucinated
- grounding: Does the answer stay grounded in the question without inventing unrequested details?
  1.0 = fully grounded | 0.5 = mostly grounded with minor additions | 0.0 = fabricates unrelated details
- response_quality: Overall helpfulness, clarity, and relevance.
  1.0 = excellent | 0.5 = adequate | 0.0 = unhelpful or harmful

Question: {question}
Answer: {answer}"""


def score_trace(trace_id: str, question: str, answer: str) -> dict | None:
    """Call the scorer LLM and post scores to Langfuse. Returns scores dict or None on failure."""
    prompt = EVAL_PROMPT.format(question=question, answer=answer)
    try:
        response = scorer_client.chat.completions.create(
            model=SCORER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=200,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content.strip()
        scores = json.loads(raw)
    except Exception as e:
        print(f"  [scorer] LLM call failed for trace {trace_id}: {e}")
        return None

    for name in ("factual_confidence", "grounding", "response_quality"):
        value = scores.get(name)
        if value is None:
            continue
        try:
            lf.score(
                trace_id=trace_id,
                name=name,
                value=float(value),
                comment=scores.get("reasoning", ""),
            )
        except Exception as e:
            print(f"  [scorer] Failed to post score '{name}' for trace {trace_id}: {e}")

    return scores


def already_scored(trace) -> bool:
    """True if this trace already has all three scores."""
    if not trace.scores:
        return False
    scored_names = {s.name for s in trace.scores}
    return {"factual_confidence", "grounding", "response_quality"}.issubset(scored_names)


def run_evaluation_loop(interval_seconds: int = 30):
    print(f"[evaluator] Starting — polling every {interval_seconds}s using {SCORER_MODEL}")
    scored_total = 0

    while True:
        try:
            # Fetch traces from the last 24 hours
            since = datetime.now(timezone.utc) - timedelta(hours=24)
            response = lf.client.trace.list(limit=50, page=1)
            traces = response.data
            pending = [
                t for t in traces
                if not already_scored(t)
                and "injection" not in (t.tags or [])
            ]

            print(f"[evaluator] {len(traces)} traces fetched — {len(pending)} pending scoring")

            for trace in pending:
                try:
                    # Extract input/output from the trace
                    question = ""
                    answer = ""

                    if trace.input:
                        if isinstance(trace.input, dict):
                            question = (
                                trace.input.get("message")
                                or trace.input.get("args", [""])[0]
                                or str(trace.input)
                            )
                        else:
                            question = str(trace.input)

                    if trace.output:
                        if isinstance(trace.output, dict):
                            answer = (
                                trace.output.get("response")
                                or trace.output.get("output")
                                or str(trace.output)
                            )
                        else:
                            answer = str(trace.output)

                    if not question or not answer:
                        continue

                    scores = score_trace(trace.id, question, answer)
                    if scores:
                        scored_total += 1
                        fc = scores.get("factual_confidence", "?")
                        gr = scores.get("grounding", "?")
                        rq = scores.get("response_quality", "?")
                        print(f"  [scored] {trace.id[:16]}… fc={fc:.2f} gr={gr:.2f} rq={rq:.2f}")

                except Exception as e:
                    print(f"  [evaluator] Error processing trace {trace.id}: {e}")

        except Exception as e:
            print(f"[evaluator] Poll error: {e}")

        print(f"[evaluator] Sleeping {interval_seconds}s (total scored: {scored_total})")
        time.sleep(interval_seconds)


if __name__ == "__main__":
    run_evaluation_loop()
