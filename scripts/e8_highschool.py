"""Run the paired real graph pilot specified in docs/design_log.md (16 December 2026)."""

import hashlib
import json

import pandas as pd
from threadpoolctl import threadpool_limits

from dgc.runner.config import HighSchoolConfig, load_config
from dgc.runner.manifest import REPO_ROOT
from dgc.runner.run import run

CONFIG = REPO_ROOT / "configs/e8_highschool.yaml"
REPORTS = REPO_ROOT / "reports"
SOURCE_SHA256 = "ecf4a90312c8d72057f72e936c366b470e63876da7db846300044795f045e2ea"


def main() -> None:
    data = load_config(CONFIG).data
    assert isinstance(data, HighSchoolConfig)
    source = REPO_ROOT / data.path
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("HighSchool2013 file differs from the registered pilot dataset")
    tau = json.loads((REPORTS / "e4b_confirm_selection.json").read_text())["tau"]
    policies = {
        "profile16": ("dygmf_causal", {}),
        "random16": ("dygmf_causal", {"scorer": "random"}),
        "lookahead16": ("dygmf_lookahead", {"scorer": "eq14"}),
        "full": ("dygmf_causal", {"mu": 1.0}),
        "louvain": ("louvain", {}),
        "profile06": ("dygmf_causal", {"mu": 0.06}),
        "adaptive": ("dygmf_causal", {"budget": "absolute", "budget_tau": tau}),
    }
    rows = []
    with threadpool_limits(limits=1):
        for seed in range(101, 106):
            for policy, (method, params) in policies.items():
                folder = run(
                    CONFIG,
                    REPO_ROOT / "results",
                    algo_seed=seed,
                    name=f"e8_highschool/{policy}",
                    method=method,
                    clear_params=method == "louvain",
                    params=params,
                )
                raw = pd.read_csv(folder / "per_snapshot.csv")
                if raw.t.tolist() != list(range(5)):
                    raise ValueError(f"expected five daily outputs in {folder}")
                daily = raw[
                    [
                        "t",
                        "available_at",
                        "n_active",
                        "n_arrived",
                        "n_updated",
                        "update_fraction",
                        "nmi",
                        "ari",
                        "modularity",
                    ]
                ].copy()
                daily["policy"] = policy
                daily["seed"] = seed
                daily["at_upper_cap"] = False
                if policy == "adaptive":
                    daily["at_upper_cap"] = raw.n_selected == (0.6 * raw.n_active).astype(int)
                rows.append(daily)
                print(seed, policy, folder.name, flush=True)

    daily = pd.concat(rows, ignore_index=True)
    daily.to_csv(REPORTS / "e8_highschool_daily.csv", index=False)
    paired = pd.DataFrame(
        daily[daily.t > 0]
        .groupby(["policy", "seed"])
        .agg(
            nmi=("nmi", "mean"),
            ari=("ari", "mean"),
            modularity=("modularity", "mean"),
            update_fraction=("update_fraction", "mean"),
            rows=("n_updated", "sum"),
            cap_days=("at_upper_cap", "sum"),
        )
    )
    print(paired.groupby("policy").mean())
    print("Paired profile minus random NMI by seed:")
    by_seed = paired.reset_index().pivot(index="seed", columns="policy", values="nmi")
    print(by_seed["profile16"] - by_seed["random16"])


if __name__ == "__main__":
    main()
