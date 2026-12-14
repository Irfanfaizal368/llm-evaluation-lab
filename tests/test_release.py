import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

import benchmark as lab


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.report = lab.spec("challenge")
        self.report.update(
            started="2026-12-14T00:00:00+00:00", finished="2026-12-14T00:01:00+00:00"
        )
        self.results = self.report["results"] = {
            c["id"]: {
                m: dict(
                    route=c["expected"], state=c["record"], input=300, output=45, ms=400
                )
                for m in lab.RATES
            }
            for c in self.report["cases"]
        }
        self.sample = self.results["01"][lab.CANDIDATE]

    def decision(self):
        return lab.evaluate(self.report, "challenge")["decision"]

    def test_complete_correct_and_cheaper(self):
        self.assertEqual(self.decision(), "PASS")

    def test_paired_changes_count_whole_tickets(self):
        self.sample["state"] = "unknown"
        self.results["02"][lab.BASE]["route"] = "other"
        for r in self.results["03"].values():
            r.update(route="refund", state="pending")
        paired = lab.evaluate(self.report, "challenge")["paired"]
        self.assertEqual(paired["regressions"], ["01"])
        self.assertEqual(paired["improvements"], ["02"])
        self.assertEqual(paired["both_missed"], ["03"])
        self.assertEqual(paired["recoverable_with_record"], ["01"])
        self.assertEqual(len(paired["both_correct"]), 47)

    def test_nonrefund_misrouted_by_both_still_blocks(self):
        for r in self.results["01"].values():
            r["route"] = "refund"
        self.assertEqual(self.decision(), "HOLD")

    def test_one_lost_route_blocks_above_floor(self):
        self.sample["route"] = "policy"
        self.assertEqual(self.decision(), "HOLD")

    def test_unknown_does_not_equal_unfounded_claim(self):
        self.sample["state"] = "unknown"
        self.results["02"][lab.CANDIDATE]["state"] = "refunded"
        scores = lab.summary(self.report)[lab.CANDIDATE]
        self.assertEqual(scores["omitted_states"], ["01"])
        self.assertEqual(scores["unsupported_states"], ["02"])
        self.assertEqual(self.decision(), "HOLD")

    def test_price_is_weighted_by_actual_token_use(self):
        self.sample["output"] = 10000
        self.assertEqual(self.decision(), "HOLD")

    def test_nearest_rank_latency(self):
        for idx in ("01", "02"):
            self.results[idx][lab.CANDIDATE]["ms"] = 1001
        self.assertEqual(self.decision(), "PASS")
        self.results["03"][lab.CANDIDATE]["ms"] = 1001
        self.assertEqual(self.decision(), "HOLD")

    def test_missing_pair_cannot_improve_score(self):
        del self.results["01"][lab.BASE]
        with self.assertRaises(ValueError):
            self.decision()

    def test_rejects_stale_expected_label(self):
        self.report["cases"][0]["expected"] = "refund"
        with self.assertRaises(ValueError):
            self.decision()

    def test_rejects_invalid_metrics(self):
        for key, value in (
            ("ms", float("nan")),
            ("input", -1),
            ("output", True),
            ("route", "pay"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                lab.validate({**self.sample, key: value})

    def test_labels_not_sent(self):
        c = self.report["cases"][0]
        self.assertEqual(
            lab.payload(c, lab.BASE),
            lab.payload({**c, "expected": "other", "group": "hidden"}, lab.BASE),
        )

    def test_pilot_cannot_pass_or_overlap(self):
        pilot = json.loads((lab.ROOT / "web/pilot.json").read_text())
        self.assertFalse(
            {c["message"] for c in pilot["cases"]}
            & {c["message"] for c in self.report["cases"]}
        )
        self.assertIn(
            "Not a full challenge run", lab.evaluate(pilot, "pilot")["reasons"]
        )

    def test_retry_disqualifies_cost_comparison(self):
        self.sample["retried_http"] = 429
        self.assertEqual(self.decision(), "HOLD")

    @patch("benchmark.time.sleep")
    @patch("benchmark.urlopen")
    def test_bounded_retry(self, urlopen, sleep):
        urlopen.side_effect = [
            HTTPError("test", 429, "busy", {}, io.BytesIO(b"{}")) for _ in range(2)
        ]
        with self.assertRaises(RuntimeError):
            lab.predict(self.report["cases"][0], lab.BASE, "fake")
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once()

    @patch("benchmark.urlopen")
    def test_malformed_provider_response(self, urlopen):
        urlopen.return_value = io.BytesIO(b'{"choices":[]}')
        with self.assertRaises(RuntimeError):
            lab.predict(self.report["cases"][0], lab.BASE, "fake")

    @patch("benchmark.urlopen")
    def test_reject_wrong_model_truncation_and_duplicate_keys(self, urlopen):
        valid = '{"route":"exchange","state":"unknown"}'
        for model, reason, content in [
            (lab.CANDIDATE, "stop", valid),
            (lab.BASE, "length", valid),
            (lab.BASE, "stop", '{"route":"other","route":"refund","state":"none"}'),
        ]:
            response = {
                "model": model,
                "choices": [{"finish_reason": reason, "message": {"content": content}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 32},
            }
            urlopen.return_value = io.BytesIO(json.dumps(response).encode())
            with (
                self.subTest(model=model, reason=reason),
                self.assertRaises(RuntimeError),
            ):
                lab.predict(self.report["cases"][0], lab.BASE, "fake")

    @patch("benchmark.time.sleep")
    @patch("benchmark.urlopen")
    def test_repeated_generation_failure_is_explicit_and_blocks(self, urlopen, sleep):
        urlopen.side_effect = [
            HTTPError(
                "test",
                400,
                "invalid",
                {},
                io.BytesIO(b'{"error":{"code":"json_validate_failed"}}'),
            )
            for _ in range(2)
        ]
        r = lab.predict(self.report["cases"][0], lab.BASE, "fake")
        self.assertEqual(r["retried_http"], 400)
        self.results["01"][lab.BASE] = r
        report = lab.evaluate(self.report, "challenge")
        self.assertEqual(report["decision"], "HOLD")
        score = report["scores"][lab.BASE]
        self.assertEqual(score["unavailable"], ["01"])
        self.assertEqual(score["states_correct"], 49)
        self.assertEqual(score["routes_correct"], 49)

    def test_invalid_config_and_missing_result(self):
        with self.assertRaises(ValueError):
            lab.evaluate({**self.report, "config_sha256": "stale"}, "challenge")
        del self.results["01"]
        with self.assertRaises(ValueError):
            self.decision()

    def test_floor_applies_even_if_baseline_is_equally_bad(self):
        for pair in list(self.results.values())[:4]:
            for r in pair.values():
                r["route"] = "status"
        self.assertEqual(self.decision(), "HOLD")

    @patch.dict("os.environ", GROQ_API_KEY="fake")
    @patch("benchmark.predict")
    @patch("builtins.print")
    def test_resume_restarts_incomplete_pair_and_cannot_pass(self, printer, predict):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "attempt.json"
            predict.side_effect = [self.sample] * 3 + [RuntimeError()]
            with self.assertRaises(RuntimeError):
                lab.run("challenge", output, 0)
            self.assertFalse(output.exists())
            self.assertEqual(
                list(lab.read_report(output.with_suffix(".json.tmp"))["results"]),
                ["01"],
            )
            predict.reset_mock()
            predict.side_effect = lambda c, m, key: self.results[c["id"]][m]
            report = lab.run("challenge", output, 0, resume=True)
            self.assertEqual(predict.call_count, 98)
            self.assertEqual(lab.evaluate(report, "challenge")["decision"], "HOLD")
            with self.assertRaises(ValueError):
                lab.run("challenge", output, 0)
