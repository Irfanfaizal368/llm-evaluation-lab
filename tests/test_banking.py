import json
import unittest
from collections import Counter
from unittest.mock import patch

import banking
import benchmark as lab
import route_batch as batch


class RoutingTests(unittest.TestCase):
    def test_external_labels(self):
        rows = lab.dataset("banking")
        self.assertEqual(
            Counter(r["group"] for r in rows), {k: 40 for k in banking.ROUTING}
        )
        for row in rows:
            self.assertEqual(banking.ROUTING[row["group"]], row["expected"])
            self.assertEqual(row["record"], "unknown")

    def test_input_excludes_original_ids_and_labels(self):
        cases = batch.indexed_cases()
        prompt = batch.payload(lab.BASE, cases)
        self.assertEqual(
            json.loads(prompt["messages"][1]["content"]),
            {k: v["message"] for k, v in cases.items()},
        )

    def test_repeated_message_is_not_a_holdout(self):
        row = {"text": "Refund please!", "category": "request_refund"}
        with patch.object(
            banking, "load", side_effect=[[row], [dict(row, text="refund PLEASE")]]
        ):
            with self.assertRaises(ValueError):
                list(banking.refund_cases())

    def test_archived_predictions(self):
        cases = batch.indexed_cases()
        for model in lab.RATES:
            path = lab.ROOT / "docs" / f"banking-{model.split('/')[-1]}.json"
            report = lab.read_report(path)
            rows = batch.score(report, model, cases)
            self.assertEqual(sum(r["support"] for r in rows.values()), 80)
            report["predictions"].pop("0")
            with self.assertRaises(ValueError):
                batch.score(report, model, cases)

    def test_rejects_changed_input(self):
        cases = batch.indexed_cases()
        report = lab.read_report(lab.ROOT / "docs/banking-gpt-oss-20b.json")
        cases["0"]["expected"] = "other"
        with self.assertRaises(ValueError):
            batch.score(report, lab.CANDIDATE, cases)

    def test_unavailable_counts_as_a_miss(self):
        row = lab.per_class(
            [("none", "none"), ("none", "unknown"), ("none", "unavailable")]
        )["none"]
        self.assertEqual(row["errors"], {"unknown": 1, "unavailable": 1})
        self.assertEqual(row["recall"], 0.3333)

    def test_archived_challenge_by_class(self):
        report = lab.read_report(lab.ROOT / "web/challenge.json")
        result = lab.evaluate(report, "challenge")
        self.assertEqual(result["decision"], "HOLD")
        self.assertEqual(
            result["scores"][lab.CANDIDATE]["by_state"]["none"]["errors"],
            {"unknown": 22},
        )
