import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

import benchmark
import server
from export_site import export


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = server.dashboard(0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def request(self, method, path, body=None, mime="application/json"):
        conn = HTTPConnection(*self.server.server_address, timeout=3)
        self.addCleanup(conn.close)
        conn.request(method, path, body, {"Content-Type": mime})
        response = conn.getresponse()
        return response.status, response.read()

    def test_archives_match_downloads(self):
        for name in ("pilot", "challenge"):
            status, data = self.request("GET", f"/api/{name}.json")
            self.assertEqual(status, 200)
            view = json.loads(data)
            raw = json.loads(self.request("GET", f"/{name}.json")[1])
            self.assertFalse(view["live"])
            self.assertEqual(view["scores"], benchmark.evaluate(raw, name)["scores"])
            self.assertEqual(view["results"], raw["results"])

    def test_offline_recheck_is_disabled(self):
        self.assertEqual(self.request("POST", "/api/recheck", '{"id":"01"}')[0], 403)

    def test_only_packaged_tickets_and_rate_limit(self):
        with (
            patch.object(self.server, "key", "testing"),
            patch.object(self.server, "next_request", 0),
            patch("server.predict") as predict,
        ):
            path = "/api/recheck"
            for body in (
                "{}",
                "null",
                '{"id":"bad"}',
                '{"id":"01","message":"extra"}',
                "x" * 257,
            ):
                self.assertEqual(self.request("POST", path, body)[0], 400)
            self.assertEqual(self.request("POST", path, "{}", "text/plain")[0], 415)
            predict.assert_not_called()
            predict.return_value = {
                "route": "status",
                "state": "unknown",
                "input": 10,
                "output": 20,
                "ms": 100,
            }
            before = self.request("GET", "/challenge.json")
            self.assertEqual(self.request("POST", path, '{"id":"01"}')[0], 200)
            self.assertEqual(self.request("POST", path, '{"id":"01"}')[0], 429)
            self.assertEqual(predict.call_count, 2)
            self.assertEqual(self.request("GET", "/challenge.json"), before)

    def test_provider_failure_has_no_partial_result(self):
        with (
            patch.object(self.server, "key", "testing"),
            patch.object(self.server, "next_request", 0),
            patch(
                "server.predict",
                side_effect=[{"route": "status"}, RuntimeError("private")],
            ),
        ):
            status, data = self.request("POST", "/api/recheck", '{"id":"01"}')
            self.assertEqual(status, 502)
            self.assertNotIn(b"private", data)
            self.assertEqual(list(json.loads(data)), ["error"])

    def test_static_site_only_includes_public_files(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            export(target)
            files = {
                str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()
            }
            self.assertEqual(
                files,
                {
                    "index.html",
                    "app.js",
                    "style.css",
                    "favicon.svg",
                    "challenge.json",
                    "pilot.json",
                    "api/challenge.json",
                    "api/pilot.json",
                },
            )
            self.assertFalse(
                benchmark.read_report(target / "api/challenge.json")["live"]
            )
