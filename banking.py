"""Rebuild the external routing slice from PolyAI's Banking77 (CC BY 4.0)."""

import csv
import hashlib
import io
import re
from pathlib import Path
from urllib.request import urlopen

DATA = Path(__file__).resolve().parent / "data"
REVISION = "57ec275d8078af65b7731c2a98be812d844a6d6b"
SOURCE = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{REVISION}/banking_data"
SHA256 = {
    "train": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}
ROUTING = {"request_refund": "refund", "Refund_not_showing_up": "status"}


def load(split):
    expected = SHA256[split]
    path = DATA / ".cache" / f"{split}.csv"
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(f"{SOURCE}/{split}.csv", timeout=30) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected Banking77 {split} digest")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
    return list(csv.DictReader(io.StringIO(raw.decode("utf8"), newline="")))


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def refund_cases():
    seen = {normalize(r["text"]) for r in load("train")}
    for i, row in enumerate(load("test"), 1):
        label = row["category"]
        if label in ROUTING:
            text = normalize(row["text"])
            if text in seen:
                raise ValueError(f"Repeated Banking77 text at test row {i}")
            seen.add(text)
            yield {
                "id": f"bank-{i}",
                "group": label,
                "record": "unknown",
                "expected": ROUTING[label],
                "message": row["text"],
            }


if __name__ == "__main__":
    cases = list(refund_cases())
    with (DATA / "banking.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cases[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
