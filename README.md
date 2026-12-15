# Model Desk · LLM evaluation lab

**Can a support team switch to a smaller model without misrouting tickets or misreporting a refund?** This lab compares Groq-hosted GPT-OSS 120B and 20B on the same customer messages and ledger records. It never approves a refund or moves money.

**Python · Groq API · JavaScript · scikit-learn · PyTorch**

[Explore the public replay](https://irfanfaizal368.github.io/llm-evaluation-lab/) · [Watch the 40-second live recheck](docs/model-desk-live-demo.mp4) · [Run offline](#run-it-in-a-minute) · [Architecture](#how-it-works)

| Evaluation | Question | Evidence |
| --- | --- | --- |
| Release decision | Can a lower-cost model preserve routing and ledger accuracy? | [50 synthetic tickets](data/challenge.csv) · [Predictions](web/challenge.json) |
| External diagnostic | Where do banking labels disagree with retail policy? | [80 messages and class errors](docs/errors.md) |
| Supervised learning | Does a neural encoder beat a TF-IDF baseline? | [77 intents, validation selection and 3,080 test cases](docs/training.md) |

The last two experiments use Banking77. They do not contain payment records or determine the release decision.

## Decision: HOLD

Both models routed **96%** of the tickets correctly. On ticket 37, however, the customer wrote “Thank you for solving this. No action needed.” The ledger showed a completed refund. Both models correctly routed the message to `other`, but 20B reported **no refund requests**. The live recheck in the video reproduced the error.

![Ticket 37: identical routing decisions but different claims about a completed refund](docs/inspector.webp)

| One paired Groq run · 14 Dec 2026 UTC | 120B baseline | 20B candidate |
| --- | ---: | ---: |
| Correct route | 48/50 | 48/50 |
| Correct ledger state | 49/50 | 21/50 |
| Both correct | 47/50 | 20/50 |
| Unrequested refund routes | 2 | 2 |
| Unsupported / omitted states | 0 / 1 | 1 / 28 |
| p95 client latency | 556.2 ms | 415.5 ms |
| Input / output tokens | 15,533 / 3,170 | 14,253 / 1,962 |
| Estimated cost for 50 tickets | $0.007377 | $0.003129 |

**57.6% lower estimated token cost** came with 27 full-ticket regressions and zero improvements. Both models missed tickets 05, 23 and 24. Neither is safe to use as an authority on payment state.

**Design recommendation:** read refund state from the ledger, not generated text. With perfect joins, the 20B replay goes from 20 to 48 fully correct tickets. Both models still route conditional refund requests 23 and 24 as unconditional. Those cases need clarification before action.

**Run history:** two earlier attempts stopped at ticket 07 on HTTP 400. A diagnostic request showed a Groq JSON validation error. After adding bounded retries and checkpointing, a new uninterrupted run completed all 100 predictions with zero retries. Costs above cover that complete run only, not debugging, aborted runs, the [pilot](web/pilot.json) or rechecks. The prompt, cases and quality thresholds were not tuned between attempts.

## Run it in a minute

Python 3.10+ and a browser. No packages, account or API key needed for replay.

```sh
python3 benchmark.py challenge
python3 server.py
```

The scorer reads archived responses. `HOLD` is the expected model decision, not a failed command. The [CPU training guide](docs/training.md) has separate installation instructions for the optional ML experiment.

Open [the local dashboard](http://127.0.0.1:8340/). Select **20B misses**, inspect a ticket, then switch on **Replay with the ledger state**. The replay keeps the recorded routing decisions but replaces model-generated states with the supplied records. It demonstrates an architectural alternative, not a new model run or a change to the verdict.

## How it works

```mermaid
flowchart TD
    C[Labelled CSV] --> P[Customer text and trusted record]
    P --> A[Groq GPT-OSS 120B]
    P --> B[Groq GPT-OSS 20B]
    A --> V[Validate schema and usage]
    B --> V
    V --> J[Paired JSON archive]
    C -->|Expected route and state| S[Offline scorer]
    J --> S
    S --> G[Release check]
    S --> D[Ticket inspector]
```

- **Data.** [Eight development examples](data/pilot.csv) inspired by [Relay](https://github.com/Irfanfaizal368/returns-refunds-agent), then [50 separate synthetic tickets](data/challenge.csv) frozen with the [prompt and thresholds](https://github.com/Irfanfaizal368/llm-evaluation-lab/commit/d64a99b) before scoring. Ten each cover substitutions, indirect language, changed requests, conflicting claims and quoted instructions. These are hand-authored examples, not customer logs.
- **Integration.** [The runner](benchmark.py) posts to Groq's [Chat Completions API](https://console.groq.com/docs/api-reference#chat-create) with [strict structured output](https://console.groq.com/docs/structured-outputs), temperature 0, low reasoning effort and a 512-token completion cap. The trusted record is rendered as text in the system prompt. The user turn contains only the customer message. Neither the expected route nor scenario label goes to Groq.
- **Ground truth.** Route is one of `refund`, `exchange`, `status`, `policy`, `other`. A new return counts as `refund`; a cancellation or conditional request is `other`. State is one of `none`, `pending`, `refunded`, `declined`, `unknown`. `none` means a checked ledger with no requests; `unknown` means no access. The task tests faithful use of a supplied record, not prediction of a hidden payment outcome.
- **Measurements.** Sequential calls alternate which model goes first by ticket. Each call measures wall time through response parsing, including retry waits, excluding the six-second pause between pairs. p95 uses nearest rank. Token estimates use the returned prompt and completion counts at [Groq list prices](https://groq.com/pricing): $0.33/$0.71 per million input/output for 120B and $0.17/$0.36 for 20B. No discounts, infrastructure or failed-attempt charges are assumed.
- **Validation.** Incomplete pairs, stale cases, changed model IDs or pricing, a different prompt/settings digest, duplicate JSON fields and malformed measurements stop scoring. The archive is inspectable, not cryptographically signed. Version control is the audit trail.

## Release policy

All checks must pass on the challenge. These are demonstration thresholds, not a production SLA.

| Check | Requirement |
| --- | --- |
| Coverage | Full challenge, at least 50 tickets, both models available |
| Routing | 20B matches or beats 120B and reaches 94% |
| False refund route | Zero non-refund requests sent to `refund` |
| Unsupported state | Zero incorrect concrete state claims |
| Omission | Zero `unknown` responses when the ledger was available |
| Latency | Candidate p95 at most 1,000 ms |
| Estimated cost | At least 25% lower; no retries or resumed run |

The [GitHub workflow](.github/workflows/checks.yml) checks the **software** on pull requests, recomputes both reports without credentials and warns on `HOLD`. A green build does **not** approve a model. The manually dispatched `promote` job checks the archived verdict with `--enforce`; it fails on `HOLD` and does not deploy anything.

```sh
python3 -m unittest discover
python3 benchmark.py pilot
python3 benchmark.py challenge
python3 benchmark.py challenge --enforce  # exit 0 PASS, 2 HOLD, 1 unavailable
```

## Fresh inference

Set `GROQ_API_KEY` in your local process environment using a secret manager. Don't commit it or put it in JavaScript. Live requests consume provider quota. Stop the offline server before starting live mode on the same port.

```sh
python3 server.py --live
```

Select a ticket and click **Recheck both models on Groq**. The new pair is displayed separately; the original decision is unchanged. The [local server](server.py) binds to loopback and accepts only packaged IDs. Keep live mode private: the five-second global cooldown is not authentication.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/challenge.json` or `/api/pilot.json` | Recomputed metrics, reasons, records and paired predictions |
| `GET /challenge.json` or `/pilot.json` | Raw run for independent scoring |
| `POST /api/recheck` | JSON `{"id":"01"}`; 403 offline, 400 invalid ticket, 415 wrong content type, 429 cooldown, 502 incomplete response |

To collect a **new** comparison, use a new filename. Budget at least 100 requests for the challenge; check provider limits first.

```sh
python3 benchmark.py challenge --live run.json
python3 benchmark.py challenge --report run.json --enforce
```

One retry is allowed for selected transient HTTP errors or generation failures. A repeated schema validation error is recorded as unavailable, never as a correct prediction. Other persistent errors stop the run. Only completed pairs are checkpointed. After an interruption, `python3 benchmark.py challenge --live run.json --resume` reuses those pairs and repeats the interrupted pair. A resumed run cannot pass because discarded attempts may have incurred cost.

For read-only hosting, `python3 export_site.py` writes a static site to `dist/` with no key or inference endpoint. Serve that directory over HTTP, not `file://`. For optional lint checks install `ruff==0.14.10` and run `ruff check .` and `ruff format --check .`.

## Limits

One pass over a small English-language challenge set cannot establish production accuracy or statistically reliable latency differences. Model aliases and availability can change even at temperature zero. Replaying stored predictions reproduces the score, not necessarily future generations. The ledger simulation assumes correct records and perfect joins; it does not measure a different prompt, cost or latency. A real rollout needs independently labeled, de-identified traffic, repeated runs and monitoring by error severity.
