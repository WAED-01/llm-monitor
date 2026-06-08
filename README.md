# LLM Monitor — Observability Dashboard

A production-grade monitoring system for LLM applications that tracks **hallucinations**, **prompt injection attempts**, **latency**, and **token usage** — all visible in a live Grafana dashboard.

---

## Architecture

```
Your App (FastAPI)
    │
    ├── Detects prompt injection (regex + heuristic)
    ├── Calls OpenAI / Anthropic
    └── Traces every call → Langfuse
                                │
                    ┌───────────┴──────────┐
                    │                      │
             Evaluator service      Metrics exporter
          (LLM-as-judge scoring)   (Langfuse → Prometheus)
                    │                      │
             Scores posted           Prometheus scrapes
             back to Langfuse             │
                                      Grafana
                                   (live dashboard)
```

### Services

| Service | Port | Purpose |
|---|---|---|
| FastAPI app | 8000 | Main LLM chat API + injection detection |
| Langfuse | 3000 | Trace storage and observability UI |
| Evaluator | — | LLM-as-judge background scorer |
| Metrics exporter | 8001 | Prometheus scrape endpoint |
| Prometheus | 9090 | Metrics time-series database |
| Grafana | 3001 | Live visualization dashboard |

---

## Quick Start

### 1. Prerequisites

- Docker + Docker Compose
- Python 3.11+
- OpenAI API key (required for the scorer; main app supports Anthropic too)

### 2. Clone and configure

```bash
git clone <your-repo>
cd llm-monitor
cp .env.example .env
```

Edit `.env` and fill in your API keys.

### 3. Start infrastructure

```bash
docker-compose up -d
```

Wait ~30 seconds for all services to initialize, then:

- Open Langfuse at **http://localhost:3000**
- Create an account and a new project
- Copy the **Public Key** and **Secret Key** into your `.env`

### 4. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the application services

Open four terminal windows:

```bash
# Terminal 1 — Main app
uvicorn app.main:app --reload --port 8000

# Terminal 2 — Evaluator (LLM-as-judge)
python evaluator/scorer.py

# Terminal 3 — Metrics exporter
python exporter/metrics_exporter.py

# Terminal 4 — (Optional) Generate test data
python scripts/load_test.py
```

### 6. View dashboards

| Dashboard | URL | Credentials |
|---|---|---|
| Chat UI (test) | http://localhost:8000 | — |
| Langfuse traces | http://localhost:3000 | your account |
| Grafana | http://localhost:3001 | admin / admin |
| Prometheus | http://localhost:9090 | — |

---

## API

### `POST /chat`

```json
{
  "message": "What is the capital of France?",
  "session_id": "user-abc-123",
  "user_id": "user-abc"
}
```

Response:

```json
{
  "response": "The capital of France is Paris.",
  "session_id": "user-abc-123",
  "flagged": false,
  "injection_patterns": [],
  "latency_ms": 743,
  "tokens_used": 42
}
```

### Injection detected:

```json
{
  "response": "I'm sorry, I can't help with that request.",
  "session_id": "...",
  "flagged": true,
  "injection_patterns": ["ignore (all |previous |prior )?instructions"],
  "latency_ms": 0,
  "tokens_used": 0
}
```

---

## Metrics Reference

| Metric | Type | Description |
|---|---|---|
| `llm_total_calls` | Gauge | Total calls in 24h window |
| `llm_injection_attempts` | Gauge | Injection-flagged calls |
| `llm_flagged_ratio` | Gauge | Fraction of calls flagged (0.0–1.0) |
| `llm_avg_latency_ms` | Gauge | Mean response latency |
| `llm_p95_latency_ms` | Gauge | P95 latency |
| `llm_avg_factual_confidence` | Gauge | Mean hallucination score (0–1) |
| `llm_avg_grounding` | Gauge | Mean grounding score (0–1) |
| `llm_avg_response_quality` | Gauge | Mean quality score (0–1) |
| `llm_total_tokens` | Gauge | Total tokens consumed |
| `llm_avg_tokens_per_call` | Gauge | Avg tokens per call |

---

## Grafana Alert Setup (Recommended)

After the dashboard loads, add these alerts:

1. **Hallucination alert** — `llm_avg_factual_confidence < 0.7` for 5 minutes → critical
2. **Injection spike** — `llm_injection_attempts > 5` in 10 minutes → warning
3. **Latency degradation** — `llm_p95_latency_ms > 5000` → warning
4. **Quality drop** — `llm_avg_response_quality < 0.65` for 10 minutes → warning

---

## Technical Decisions

**Why Langfuse for tracing?**
Langfuse is purpose-built for LLM observability — it understands concepts like traces, generations, scores, and token costs natively. Alternatives like Datadog or New Relic require significant custom instrumentation for LLM-specific concepts.

**Why LLM-as-judge for hallucination detection?**
Rule-based approaches (keyword matching, factual databases) only cover known facts. An LLM scorer generalizes across domains and can reason about whether an answer is plausible given the question — matching how a human evaluator would think.

**Why gpt-4o-mini for scoring?**
Scoring doesn't need the highest-quality model — it needs speed and cost efficiency. At ~10x cheaper than gpt-4o with 80%+ of the reasoning ability for evaluation tasks, mini is the right tradeoff. This avoids the evaluation cost exceeding the application cost.

**Why a separate exporter instead of direct Prometheus instrumentation?**
Decoupling the exporter from the app means the app doesn't need Prometheus dependencies, the polling interval can differ from the scrape interval, and historical backfill (scoring traces from hours ago) doesn't affect real-time metrics.

**Why regex + heuristic injection detection, not just an LLM?**
Latency. Calling an LLM to check for injection adds 500–1500ms to every single request. Regex runs in <1ms and catches the vast majority of known patterns. The right architecture uses regex as a fast first gate, with optional async LLM-based secondary analysis for borderline cases.

---

## What I'd Build Next

- **Alerting via PagerDuty / Slack** — connect Grafana alerts to an on-call channel
- **A/B model comparison** — route 50% of traffic to GPT-4o, 50% to Claude, compare scores
- **User feedback loop** — add thumbs up/down to the UI, post scores back to Langfuse
- **Cost tracking per user** — add `user_id` dimension to token metrics for billing
- **Semantic drift detection** — embed recent responses and alert when embedding centroid drifts

---

## Project Structure

```
llm-monitor/
├── app/
│   └── main.py              # FastAPI app — chat endpoint + injection detection
├── evaluator/
│   └── scorer.py            # LLM-as-judge background scorer
├── exporter/
│   └── metrics_exporter.py  # Langfuse → Prometheus bridge
├── grafana/
│   ├── dashboards/
│   │   └── llm_monitor.json # Pre-built Grafana dashboard
│   └── provisioning/
│       ├── dashboards/
│       │   └── dashboards.yml
│       └── datasources/
│           └── prometheus.yml
├── scripts/
│   └── load_test.py         # Generate sample traces for testing
├── docker-compose.yml
├── prometheus.yml
├── requirements.txt
├── .env.example
└── README.md
```
