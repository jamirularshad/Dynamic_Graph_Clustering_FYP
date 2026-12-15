"""Rerun a saved run from its manifest and compare every non-timing column.

python scripts/dev/rerun_saved.py results/<name>/<run_id> <scratch_dir>
"""

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from dgc.runner.run import run


def main() -> None:
    src, scratch = Path(sys.argv[1]), Path(sys.argv[2])
    manifest = json.loads((src / "manifest.json").read_text())
    cfg = dict(manifest.get("config") or manifest["resolved"])
    source = cfg.pop("data_source", "SyntheticConfig")
    kind = "synthetic" if source == "SyntheticConfig" else "birthdeath"
    cfg["data"] = dict(cfg["data"], source=kind)
    scratch.mkdir(parents=True, exist_ok=True)
    config = scratch / "rerun.yaml"
    config.write_text(yaml.safe_dump(cfg))
    new = run(config, scratch / "rerun")
    again = json.loads((new / "manifest.json").read_text())
    a, b = pd.read_csv(src / "per_snapshot.csv"), pd.read_csv(new / "per_snapshot.csv")
    cols = [c for c in a.columns if not c.startswith("time_")]
    same = a[cols].equals(b[cols])
    print(
        f"{src.parent.name}: dataset hash equal: "
        f"{manifest.get('dataset_hash') == again.get('dataset_hash')}; {len(a)} snapshots x "
        f"{len(cols)} non-timing columns identical: {same}; "
        f"new columns: {sorted(set(b.columns) - set(a.columns))}"
    )
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
