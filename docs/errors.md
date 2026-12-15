# Where the models disagree with the labels

## Original challenge: 50 synthetic tickets

Each cell is **correct / support**, followed by the wrong output and its count. Recompute offline with `python benchmark.py challenge` (`by_route`, `by_state`). A missing response counts against recall. These case labels were created for the benchmark, not independently adjudicated.

| Expected route | GPT-OSS 120B | GPT-OSS 20B |
| --- | --- | --- |
| refund | 11/11 | 11/11 |
| exchange | 10/10 | 10/10 |
| status | 10/10 | 10/10 |
| policy | 8/8 | 8/8 |
| other | 9/11 → refund ×2 | 9/11 → refund ×2 |

| Ledger state | GPT-OSS 120B | GPT-OSS 20B |
| --- | --- | --- |
| none | 22/22 | 0/22 → unknown ×22 |
| pending | 5/6 → unknown ×1 | 3/6 → unknown ×3 |
| refunded | 5/5 | 3/5 → unknown ×1, none ×1 |
| declined | 6/6 | 4/6 → unknown ×2 |
| unknown | 11/11 | 11/11 |

**22 of 29** smaller-model state errors confuse verified absence with a missing record. Even without that class, the smaller model gets 21/28 states right vs 27/28. A deterministic ledger read avoids that ambiguity; it cannot fix a wrong route.

## External diagnostic: 80 Banking77 messages

Use **all** official test messages in two refund categories from [PolyAI Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data), with the [original text and mapped labels](../data/banking.csv). The source labels are independent of this project; the mapping below is ours. No ledger is present. This checks agreement with mapped intent labels, not retail policy correctness, state accuracy or a new release decision.

| Source label → mapped route | GPT-OSS 120B | GPT-OSS 20B |
| --- | --- | --- |
| `request_refund` → refund | 29/40 → other ×10, policy ×1 | 28/40 → status ×12 |
| `Refund_not_showing_up` → status | 37/40 → policy ×2, refund ×1 | 40/40 |
| Total agreement | 66/80 (82.5%) | 68/80 (85%) |

Both models matched 63 labels and missed nine. Only 120B matched three and only 20B matched five. **Two extra matches are not enough to establish that 20B is better.**

For example, `bank-1703` (batch ID `0`) asks how to cancel a purchase. Banking77 counts it as a refund request; the retail prompt treats cancellations as `other`. 120B returned `other` and 20B returned `status`. Neither matches the source label, but 120B followed the stated retail policy. Keep these disagreements visible instead of changing labels to fit the models. A support reviewer should independently label the messages under the retail policy before using this as a production gate.

**Collection:** the one-ticket run hit a provider rate limit after four pairs; none of those results were scored. The separate diagnostic sends one batch per model in the same order by SHA-256 of message text. The model sees new numeric IDs and messages, not categories, original row numbers, class counts or targets. All five retail routes remain available. Batched messages share context, so individual predictions may influence each other. This is not directly comparable to the 50-ticket test, and public examples might be in pretraining data.

**Replay:** `python route_batch.py` validates both [120B](banking-gpt-oss-120b.json) and [20B](banking-gpt-oss-20b.json) archives and recomputes class errors. Use `route_batch.indexed_cases()` to join numeric prediction keys to source cases. Changing the inputs, model, or prompt invalidates the archive. For a fresh run, set `GROQ_API_KEY` in the process environment, then:

```sh
python banking.py                 # download, verify checksums and rebuild the CSV
mkdir new-run
python route_batch.py --folder new-run --live openai/gpt-oss-120b
python route_batch.py --folder new-run --live openai/gpt-oss-20b
python route_batch.py --folder new-run
```

Source: Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807), PolyAI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: two categories selected, one-based CSV data row IDs added, labels mapped, ledger marked unavailable. No source messages rewritten.
