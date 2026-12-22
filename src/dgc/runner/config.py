"""Experiment configuration loaded from YAML."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from dgc.data.loaders import load_birthdeath, load_highschool
from dgc.data.synthetic import ScheduledEvent, SyntheticConfig, generate
from dgc.data.types import EvalAnnotations, GraphSnapshot
from dgc.methods.base import OnlineClusterer
from dgc.methods.dygmf import CausalDyGMF, DyGMFConfig, DyGMFCore
from dgc.methods.lookahead import LookaheadAdapter
from dgc.methods.louvain import LouvainBaseline
from dgc.runner.manifest import REPO_ROOT

METHODS = ("louvain", "dygmf_lookahead", "dygmf_causal")


class _MoverOracle(DyGMFCore):
    """Lookahead diagnostic only. Prioritise labelled movers, then Eq. 14 and node ID."""

    def __init__(self, config: DyGMFConfig, seed: int, annotations: EvalAnnotations):
        super().__init__(config, seed)
        self.movers = {}
        for t, after in annotations.labels.items():
            before = annotations.labels.get(t - 1, {})
            self.movers[t] = {n for n in before.keys() & after.keys() if before[n] != after[n]}

    def _selection_order(self, t: int, nodes: np.ndarray, scores: np.ndarray) -> np.ndarray:
        moved = self.movers[t]
        other = np.array([node not in moved for node in nodes], dtype=bool)
        return np.lexsort((nodes, -scores, other))


@dataclass(frozen=True)
class BirthDeathConfig:
    """Seeded induced subsample of a Green Birth-Death benchmark (see `load_birthdeath`)."""

    path: str
    n_communities: int
    prefix: str = "birthdeath"
    include_unassigned: bool = False


@dataclass(frozen=True)
class HighSchoolConfig:
    """SocioPatterns 2013 high school contact list."""

    path: str


@dataclass(frozen=True)
class RunConfig:
    """One experiment run: data, method, seeds, tracker and event-matching settings.

    Diagnostic exceptions in `method_params` are `k_mode: oracle` for reference
    community counts and `mover_oracle: true` for reference membership changes.
    """

    name: str
    data: SyntheticConfig | BirthDeathConfig | HighSchoolConfig
    method: str
    graph_seed: int
    algo_seed: int
    tracker_threshold: float
    event_tolerance: int
    event_min_overlap: float
    method_params: dict[str, Any] = field(default_factory=dict)
    checkpoint_every: int = 0
    lookahead_outputs: int | None = None

    def resolved(self) -> dict[str, Any]:
        """The full configuration with all defaults filled in, for the manifest."""
        return asdict(self) | {"data_source": type(self.data).__name__}


def load_config(path: Path) -> RunConfig:
    raw = yaml.safe_load(path.read_text())
    data = dict(raw["data"])
    source = data.pop("source", "synthetic")
    if source == "synthetic":
        data["events"] = [ScheduledEvent(**e) for e in data.get("events", [])]
        raw["data"] = SyntheticConfig(**data)
    elif source == "birthdeath":
        raw["data"] = BirthDeathConfig(**data)
    elif source == "highschool2013":
        raw["data"] = HighSchoolConfig(**data)
    else:
        raise ValueError(f"unknown data source {source!r}")
    config = RunConfig(**raw)
    validate(config)
    return config


def validate(config: RunConfig) -> None:
    if config.method not in METHODS:
        raise ValueError(f"unknown method {config.method!r}; known: {list(METHODS)}")
    limit = config.lookahead_outputs
    if limit is not None and (
        config.method != "dygmf_lookahead" or type(limit) is not int or limit < 1
    ):
        raise ValueError("lookahead_outputs requires dygmf_lookahead and a positive integer")


def build_data(config: RunConfig) -> tuple[list[GraphSnapshot], EvalAnnotations]:
    if isinstance(config.data, SyntheticConfig):
        return generate(config.data, seed=config.graph_seed)
    if isinstance(config.data, HighSchoolConfig):
        return load_highschool(REPO_ROOT / config.data.path)
    return load_birthdeath(
        REPO_ROOT / config.data.path,
        config.data.n_communities,
        seed=config.graph_seed,
        prefix=config.data.prefix,
        include_unassigned=config.data.include_unassigned,
    )


def build_method(
    config: RunConfig, annotations: EvalAnnotations
) -> OnlineClusterer | LookaheadAdapter:
    params = dict(config.method_params)
    mover_oracle = params.pop("mover_oracle", False)
    if type(mover_oracle) is not bool:
        raise ValueError("mover_oracle must be a boolean")
    if mover_oracle and config.method != "dygmf_lookahead":
        raise ValueError("mover_oracle is restricted to dygmf_lookahead diagnostics")
    if config.method == "louvain":
        return LouvainBaseline(seed=config.algo_seed, **params)
    k_mode = params.pop("k_mode", "elbow")
    if k_mode not in ("elbow", "oracle"):
        raise ValueError(f"unknown k_mode {k_mode!r}")
    k_schedule = (
        {t: len(set(p.values())) for t, p in annotations.labels.items()}
        if k_mode == "oracle"
        else None
    )
    dygmf_config = DyGMFConfig(**params)
    if mover_oracle:
        if (
            k_schedule is not None
            or dygmf_config.scorer != "eq14"
            or dygmf_config.budget != "fixed"
        ):
            raise ValueError("mover_oracle requires elbow k, Eq. 14 and a fixed budget")
        return LookaheadAdapter(_MoverOracle(dygmf_config, config.algo_seed, annotations))
    if config.method == "dygmf_causal":
        return CausalDyGMF(dygmf_config, seed=config.algo_seed, k_schedule=k_schedule)
    return LookaheadAdapter(DyGMFCore(dygmf_config, seed=config.algo_seed, k_schedule=k_schedule))
