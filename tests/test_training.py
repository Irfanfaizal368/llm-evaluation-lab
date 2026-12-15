import unittest
from importlib.util import find_spec

import benchmark as lab


class TrainingReportTests(unittest.TestCase):
    def test_metrics_and_confusions_reconcile(self):
        run = lab.read_report(lab.ROOT / "docs/training.json")
        self.assertEqual(run["splits"]["test"]["size"], 3080)
        for name in ("svm", "cnn"):
            metrics = run[name]["test"]
            rows = metrics["per_class"]
            self.assertEqual(len(rows), 77)
            self.assertEqual({r["support"] for r in rows.values()}, {40})
            self.assertAlmostEqual(
                metrics["macro_f1"],
                sum(r["f1-score"] for r in rows.values()) / len(rows),
            )
            errors = sum(count for _, _, count in metrics["confusions"])
            self.assertAlmostEqual(metrics["accuracy"], 1 - errors / 3080)


@unittest.skipUnless(
    find_spec("torch") and find_spec("sklearn"), "optional training dependencies"
)
class TrainingTests(unittest.TestCase):
    def test_svm_preserves_single_character_tokens_used_by_split(self):
        from train_intents import select_svm

        texts = ["charge 1 fee", "charge 2 fee", "a refund", "i refund"]
        labels = [0, 1, 0, 1]
        svm, _ = select_svm(texts, labels, texts, labels)
        self.assertEqual(
            svm[0].build_tokenizer()("charge 1 fee"), ["charge", "1", "fee"]
        )

    def test_split_removes_repeated_and_reserved_inputs(self):
        from train_intents import split_data

        rows = [{"text": f"example {i}", "category": str(i % 2)} for i in range(22)]
        rows.append({"text": "Example 0!", "category": "1"})
        fit, val, test = split_data(rows, [{"text": "EXAMPLE 1?", "category": "1"}])
        a, b, c = [{text for text, _ in part} for part in (fit, val, test)]
        self.assertFalse(a & b or a & c or b & c)
        self.assertNotIn("example 0", a | b)
        self.assertEqual(len(a | b), 20)

    def test_unseen_tokens_and_padding(self):
        from train_intents import encode, vocabulary

        vocab = vocabulary(["refund today"])
        row = encode(["refund tomorrow"], vocab)[0]
        self.assertEqual(row[:3].tolist(), [vocab["refund"], 1, 0])

    def test_encoder_learns_from_training_loss(self):
        import torch
        from train_intents import TextCNN, encode, vocabulary

        torch.manual_seed(42)
        texts = ["my refund", "new card"]
        vocab = vocabulary(texts)
        model = TextCNN(len(vocab) + 2, 2)
        logits = model(encode(texts, vocab))
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
        grad = model.embedding.weight.grad
        self.assertGreater(grad.abs().sum().item(), 0)
        self.assertEqual(grad[0].abs().sum().item(), 0)
