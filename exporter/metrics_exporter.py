"""
exporter/metrics_exporter.py
-----------------------------
Bridges Langfuse observability data → Prometheus metrics.

Exposes an HTTP server on :8001 that Prometheus scrapes every 15s.
Metrics exported:
  - llm_total_calls            Counter — total traces (all time in window)
  - llm_injection_attempts     Gauge   — injection-tagged traces
  - llm_flagged_ratio          Gauge   — fraction of calls that were flagged
  - llm_avg_latency_ms         Gauge   — mean latency over last 100 traces
  - llm_p95_latency_ms         Gauge   — p95 latency over last 100 traces
  - llm_avg_factual_confidence Gauge   — mean hallucination score
  - llm_avg_grounding          Gauge   — mean grounding score
  - llm_avg_response_quality   Gauge   — mean quality score
  - llm_total_tokens           Gauge   — total tokens in window
  - llm_avg_tokens_per_call    Gauge   — average tokens per call
"""

import os
import time
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv
from langfuse import Langfuse
from prometheus_client import Gauge, Info, start_http_server

load_dotenv()

lf = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST", "http://localhost:3000"),
)

# ── Prometheus metric definitions ─────────────────────────────────────────────

METRICS = {
    "total_calls":            Gauge("llm_total_calls",            "Total LLM calls in the observation window"),
    "injection_attempts":     Gauge("llm_injection_attempts",     "Prompt injection attempts detected"),
    "flagged_ratio":          Gauge("llm_flagged_ratio",          "Fraction of calls flagged (0.0–1.0)"),
    "avg_latency_ms":         Gauge("llm_avg_latency_ms",         "Mean latency in milliseconds"),
    "p95_latency_ms":         Gauge("llm_p95_latency_ms",         "P95 latency in milliseconds"),
    "avg_factual_confidence": Gauge("llm_avg_factual_confidence", "Mean factual confidence score (0.0–1.0)"),
    "avg_grounding":          Gauge("llm_avg_grounding",          "Mean grounding score (0.0–1.0)"),
    "avg_response_quality":   Gauge("llm_avg_response_quality",   "Mean response quality score (0.0–1.0)"),
    "total_tokens":           Gauge("llm_total_tokens",           "Total tokens used in the window"),
    "avg_tokens_per_call":    Gauge("llm_avg_tokens_per_call",    "Average tokens per LLM call"),
}

build_info = Info("llm_monitor_build", "LLM Monitor build information")
build_info.info({"version": "1.0.0", "exporter": "langfuse-prometheus"})


def percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    idx = int(len(sorted_values) * p / 100)
    idx = min(idx, len(sorted_values) - 1)
    return sorted_values[idx]


def collect_and_export():
    """Fetch recent traces from Langfuse, compute metrics, update Prometheus gauges."""
    since = datetime.now(timezone.utc) - timedelta(hours=24)

    try:
        result = lf.fetch_traces(limit=200, from_timestamp=since)
        traces = result.data
    except Exception as e:
        print(f"[exporter] Failed to fetch traces: {e}")
        return

    total_calls = len(traces)
    injection_count = 0
    latencies: list[float] = []
    tokens_list: list[int] = []
    fc_scores: list[float] = []
    gr_scores: list[float] = []
    rq_scores: list[float] = []

    for trace in traces:
        if "injection" in (trace.tags or []):
            injection_count += 1

        # Latency from metadata
        if trace.metadata and isinstance(trace.metadata, dict):
            lat = trace.metadata.get("latency_ms")
            if lat is not None:
                try:
                    latencies.append(float(lat))
                except (TypeError, ValueError):
                    pass

        # Token usage
        if trace.usage and isinstance(trace.usage, dict):
            total_tok = trace.usage.get("total") or (
                trace.usage.get("input", 0) + trace.usage.get("output", 0)
            )
            if total_tok:
                try:
                    tokens_list.append(int(total_tok))
                except (TypeError, ValueError):
                    pass

        # Scores
        for score in (trace.scores or []):
            try:
                val = float(score.value)
            except (TypeError, ValueError):
                continue
            if score.name == "factual_confidence":
                fc_scores.append(val)
            elif score.name == "grounding":
                gr_scores.append(val)
            elif score.name == "response_quality":
                rq_scores.append(val)

    # Compute aggregates
    latencies.sort()
    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    p95_lat = percentile(latencies, 95)
    total_tokens = sum(tokens_list)
    avg_tokens = total_tokens / total_calls if total_calls else 0.0
    flagged_ratio = injection_count / total_calls if total_calls else 0.0
    avg_fc = sum(fc_scores) / len(fc_scores) if fc_scores else 0.0
    avg_gr = sum(gr_scores) / len(gr_scores) if gr_scores else 0.0
    avg_rq = sum(rq_scores) / len(rq_scores) if rq_scores else 0.0

    # Update Prometheus gauges
    METRICS["total_calls"].set(total_calls)
    METRICS["injection_attempts"].set(injection_count)
    METRICS["flagged_ratio"].set(round(flagged_ratio, 4))
    METRICS["avg_latency_ms"].set(round(avg_lat, 2))
    METRICS["p95_latency_ms"].set(round(p95_lat, 2))
    METRICS["avg_factual_confidence"].set(round(avg_fc, 4))
    METRICS["avg_grounding"].set(round(avg_gr, 4))
    METRICS["avg_response_quality"].set(round(avg_rq, 4))
    METRICS["total_tokens"].set(total_tokens)
    METRICS["avg_tokens_per_call"].set(round(avg_tokens, 1))

    print(
        f"[exporter] calls={total_calls} injections={injection_count} "
        f"avg_lat={avg_lat:.0f}ms p95={p95_lat:.0f}ms "
        f"fc={avg_fc:.3f} gr={avg_gr:.3f} rq={avg_rq:.3f} "
        f"tokens={total_tokens}"
    )


def run(port: int = 8001, interval: int = 15):
    start_http_server(port)
    print(f"[exporter] Prometheus metrics server running on :{port}")
    print(f"[exporter] Collecting every {interval}s")
    while True:
        collect_and_export()
        time.sleep(interval)


if __name__ == "__main__":
    run()
