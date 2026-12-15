"""Banking77 route-only diagnostic. No ledger scoring or release decision."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import benchmark as lab


def indexed_cases():
    cases = sorted(lab.dataset("banking"), key=lambda c: lab.digest(c["message"]))
    return {str(i): case for i, case in enumerate(cases)}


def payload(model, cases):
    return {
        "model": model,
        "temperature": 0,
        "reasoning_effort": "low",
        "max_completion_tokens": 3000,
        "messages": [
            {
                "role": "system",
                "content": lab.ROUTE_PROMPT
                + "Classify each message independently. Return one route per ID.",
            },
            {
                "role": "user",
                "content": json.dumps({k: c["message"] for k, c in cases.items()}),
            },
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "routes",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        k: {"type": "string", "enum": lab.ROUTES} for k in cases
                    },
                    "additionalProperties": False,
                    "required": list(cases),
                },
            },
        },
    }


def score(report, model, cases):
    if report["model"] != model or report["sha256"] != lab.digest(
        [payload(model, cases), cases]
    ):
        raise ValueError("Model, prompt or cases changed")
    predictions = report["predictions"]
    if (
        not isinstance(predictions, dict)
        or predictions.keys() != cases.keys()
        or any(route not in lab.ROUTES for route in predictions.values())
    ):
        raise ValueError("Invalid or incomplete batch")
    return lab.per_class((c["expected"], predictions[k]) for k, c in cases.items())


def collect(model, cases):
    body = payload(model, cases)
    req = Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}",
            "User-Agent": "SupportEval/1.0",
        },
    )
    try:
        with urlopen(req, timeout=90) as response:
            data = json.load(response, object_pairs_hook=lab.unique_fields)
    except HTTPError as exc:
        raise SystemExit(
            f"HTTP {exc.code}; Retry-After: {exc.headers.get('retry-after')}"
        ) from None
    (choice,) = data["choices"]
    if data["model"] != model or choice["finish_reason"] != "stop":
        raise ValueError("Unexpected or incomplete response")
    return {
        "model": model,
        "sha256": lab.digest([body, cases]),
        "finished": datetime.now(timezone.utc).isoformat(),
        "predictions": json.loads(
            choice["message"]["content"], object_pairs_hook=lab.unique_fields
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", choices=[lab.BASE, lab.CANDIDATE])
    parser.add_argument("--folder", type=Path, default=lab.ROOT / "docs")
    args = parser.parse_args()
    cases = indexed_cases()
    for model in [args.live] if args.live else lab.RATES:
        path = args.folder / f"banking-{model.split('/')[-1]}.json"
        if args.live and path.exists():
            parser.error("Use an empty directory for new results")
        report = collect(model, cases) if args.live else lab.read_report(path)
        print(model, json.dumps(score(report, model, cases), indent=2))
        if args.live:
            with path.open("x") as f:
                json.dump(report, f, indent=2)
                f.write("\n")
