# Can a local classifier route support messages?

An API outage should not require sending every ticket to the same queue. This experiment compares two **local intent classifiers** on [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data). It tests 77 banking intents, not the retail release gate. Neither classifier reads a ledger or takes action.

| Model | Validation macro F1 | Test macro F1 | Test accuracy |
| --- | ---: | ---: | ---: |
| TF-IDF + linear SVM, C=1 | 0.8946 | 0.8875 | 88.77% |
| Word CNN, epoch 15 | 0.8838 | 0.8783 | 87.82% |

**Select the SVM** by validation macro F1, which gives each intent equal weight. The simpler model won narrowly; one seed does not establish superiority. Both models struggled with broken virtual cards: out of 40 such test messages, the SVM sent six to `getting_virtual_card` and the CNN sent eight to `get_disposable_virtual_card`. Inspect [class metrics, error counts, validation history and split hashes](training.json) before considering any automation. Each confusion triple is `[expected, predicted, count]`.

## Protocol

1. [Verify the original files](../banking.py) by SHA-256. Case-fold and join word tokens. Preserve the official 3,080 test rows (3,076 distinct normalized messages, including a conflicting label). Use test **text** only for overlap removal before fitting. From 10,003 training rows, discard every repeated normalized input and any input also in test, removing 87 rows. This does not remove semantic paraphrases.
2. Stratify the remaining 9,916 rows by intent with seed 42: 7,932 training and 1,984 validation. Fit vocabularies and IDF only on training. No validation refit.
3. [Train](../train_intents.py) a word unigram/bigram TF-IDF SVM with C in {0.1, 1, 10}. Separately train a PyTorch encoder from scratch: 48 tokens, 64-dimensional embeddings, 96 filters per width (1, 2, 3), ReLU, global max pooling, dropout 0.3, then 77 logits. Optimize cross-entropy with AdamW, learning rate 0.003, batch size 64, up to 20 epochs. Restore the best validation weights after four epochs without improvement.
4. Select hyperparameters and model family before scoring either on test. Retain both test results, including the weaker one. This closed-set task assumes every input belongs to one class; real deployment needs out-of-scope detection and in-domain labels.

**Reproduction note:** An initial SVM run (test macro F1 0.8825) dropped one-character tokens even though the splitter retained them. After reviewing the split, we aligned the tokenizer and reran the same protocol twice on the same test set, not a new holdout. For example, `i prefer mastercard` and `i d prefer a mastercard` no longer collapse to identical features. The normalized texts are disjoint, but TF-IDF can still ignore unseen words: one test vector matches a training vector because `amounts` in `is there a limit to top up amounts` is out of vocabulary. No validation vector matched training after the correction.

## Reproduce on CPU

From the repository root, Python 3.10 on Linux. First use downloads the source CSVs. No model API, GPU or pretrained weights required.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-training.txt
python -m unittest tests.test_training
OPENBLAS_NUM_THREADS=1 python train_intents.py new-training.json
```

The runner will not overwrite an archive. Numerical results can vary across builds. The report stores metrics, not deployable weights.

Source: Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807), PolyAI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The separate LLM diagnostic uses 80 rows of this same test split; it is not an additional independent test set for these classifiers.
