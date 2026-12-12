"""Check training inputs and sealed development manifests without opening test data."""

import json

from src.data import METRICS, RAW
from src.data.archive import digest
from src.data.loaders import smoke
from src.data.split import read_partition
from src.utils.config import PROFILES


def check_data() -> None:
    for part in ("train", "validation"):
        rows = read_partition(part)
        for row in rows.itertuples():
            if digest(RAW / row.path) != row.sha256:
                raise ValueError(f"File changed: {row.path}")
        print(part, len(rows), "verified")
    checks = [smoke(profile) for profile in PROFILES]
    report = json.dumps(checks, indent=2)
    print(report)
    (METRICS / "loader_checks.json").write_text(report)


if __name__ == "__main__":
    check_data()
