# Cedar Valley Community Bank — Dispute Resolution Assistant (Agentic RAG Demo)

A minimal, no-auth, localhost-only demo of an **agentic RAG** application for Cedar Valley
Community Bank's dispute-resolution team.

- **RAG**: a TF-IDF retriever searches a local knowledge base of bank policy documents
  (Regulation E, chargeback reason codes, fraud vs. friendly-fraud rules, merchant dispute
  rules, duplicate-billing rules, documentation requirements, escalation rules).
- **Agentic**: the LLM (Claude, via the Anthropic API) is given tools and decides on its
  own which to call, in what order, and how many times, before producing a final
  recommendation:
  - `search_policy_kb` — RAG lookup over the policy docs above
  - `lookup_transaction` — looks up a transaction in a mock transactions table
  - `get_customer_dispute_history` — looks up a customer's prior disputes
  - `check_regulatory_deadline` — computes Reg E notice/provisional-credit/investigation
    deadlines
- **UI**: Streamlit chat interface that also shows the agent's tool-call trace so you can
  see *why* it reached its recommendation — good for a demo audience.

No login, no database server, no external vector DB — everything runs from CSV/Markdown
files on disk, so it works entirely on `localhost`.

## 1. Install

```bash
cd bank_dispute_rag
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Set your Anthropic API key — or use Ollama instead (no key needed)

**Option A — Anthropic (cloud):**

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

...or just paste it into the sidebar text field once the app is running (it's never saved
to disk, only kept in the Streamlit session).

**Option B — Ollama (fully local, no API key):**

1. [Install Ollama](https://ollama.com/download) and make sure it's running (`ollama serve`,
   or just open the desktop app).
2. Pull a tool-calling-capable model:
   ```bash
   ollama pull llama3.1
   ```
   (`qwen2.5` and `mistral-nemo` also support tool calling if you want alternatives.)
3. In the app sidebar, switch **Model provider** to "Ollama (local, no API key)" and set
   the model field to whatever you pulled (default is `llama3.1`).

Note: local models are noticeably less reliable at tool calling than Claude — they may
occasionally skip a tool call, call the wrong one, or need a follow-up nudge. Fine for a
demo; keep that in mind if the audience asks about production readiness.

## 3. Run

```bash
streamlit run app.py
```

This opens the app at `http://localhost:8501`.

## 4. Demo it

Use the sample-dispute buttons in the sidebar, or type your own, e.g.:

> Customer Wei Chen (CUST005) doesn't recognize two charges, TXN1007 and TXN1008, from
> merchants he's never heard of. He filed this dispute on 2026-06-14.

Watch the response, then expand **"🔍 Agent reasoning trace"** under the answer to show the
audience exactly which tools the agent called (policy search, transaction lookup, dispute
history, deadline calculator) and what each one returned before it wrote the final
recommendation.

Good things to point out live:
- Ask a follow-up in the same chat (e.g. "what if he'd reported it after 90 days instead?")
  — the agent keeps context and re-calls tools as needed.
- Try the duplicate-charge sample, then look at the transaction table in the sidebar to
  show the "duplicate" was actually flagged by the tool itself, not guessed by the LLM.
- Point out the mandatory "Escalation Flag" and "recommendation, not final decision"
  framing in every answer — this is deliberately built so nothing is auto-approved without
  a human in the loop.

## Project structure

```
bank_dispute_rag/
├── app.py                 # Streamlit UI
├── agent.py               # Tool-use agent loop (Anthropic Messages API)
├── retriever.py            # TF-IDF RAG retriever over policy docs
├── tools.py                # Deterministic "core banking" tools (CSV-backed)
├── requirements.txt
├── data/
│   ├── policies/*.md       # Knowledge base documents
│   ├── transactions.csv    # Mock transaction data
│   └── dispute_history.csv # Mock prior-dispute data
└── README.md
```

## Notes / limitations (it's a demo)

- No authentication/authorization — do not point this at real customer data.
- The retriever is TF-IDF (fast, zero setup, no downloads) rather than a neural embedding
  model. For a production system you'd likely swap in a real embedding model + vector DB,
  but TF-IDF is genuinely fine for a knowledge base this size and keeps the demo 100%
  offline-capable except for the Claude API calls themselves.
- Regulatory deadline math is simplified (e.g. business-day counting ignores bank
  holidays) — good enough to demonstrate the pattern, not to run production compliance
  calculations.
- All "final recommendations" are explicitly framed as recommendations for human sign-off,
  never as auto-executed actions, since the app has no write-back to any real system.

## Extending it later

- Swap `retriever.py`'s TF-IDF index for a real vector store (e.g. Chroma) and an
  embeddings API if the policy corpus grows large.
- Add a tool that drafts a customer-facing letter/email once a recommendation is reached.
- Persist conversations and trace logs to a file or database for auditability.
- Add a second "supervisor" agent pass that reviews the first agent's recommendation
  against the escalation policy before showing it to the human reviewer.
