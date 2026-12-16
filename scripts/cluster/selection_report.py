"""Summarise existing DyG-MF per_snapshot.csv files without rerunning the model."""

import argparse
from pathlib import Path

import pandas as pd


def report(path: Path) -> pd.DataFrame:
    rows = pd.read_csv(path)
    # Older logs recorded recall but no hit count. Missing labels remain unknown.
    moved = rows["n_changed"]
    slots = rows["n_selected"]
    hits = (moved * rows["sel_recall"]).round().mask(moved == 0, 0)
    capacity = moved.clip(upper=slots)
    rows["n_missed_budget"] = moved - capacity
    rows["n_missed_ranking"] = capacity - hits
    rows["max_recall"] = capacity / moved
    rows["random_recall"] = (slots / (rows["n_active"] - rows["n_mandatory"])).where(moved > 0)
    columns = [
        "t",
        "nmi",
        "n_changed",
        "n_selected",
        "sel_precision",
        "sel_recall",
        "random_recall",
        "max_recall",
        "n_missed_budget",
        "n_missed_ranking",
        "anchor_fraction",
        "coord_cosine",
        "coord_cosine_matched",
        "edge_churn",
    ]
    return rows.filter(items=columns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    for path in parser.parse_args().files:
        print(path)
        print(report(path).round(4).to_string(index=False, na_rep="-"))
