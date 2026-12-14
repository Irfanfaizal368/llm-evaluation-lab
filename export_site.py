"""Build a read-only dashboard for static hosting. No API key or live calls."""

import json
from pathlib import Path
from shutil import copyfile

from benchmark import read_report
from server import ASSETS, WEB, enrich


def export(destination):
    (destination / "api").mkdir(parents=True, exist_ok=True)
    for name, _ in ASSETS.values():
        copyfile(WEB / name, destination / name)
    for dataset in ("challenge", "pilot"):
        filename = dataset + ".json"
        report = read_report(WEB / filename)
        run = enrich(dataset, report)
        (destination / "api" / filename).write_text(json.dumps({**run, "live": False}))
        (destination / filename).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    export(Path("dist"))
