"""Estado compartilhado entre as abas da interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..enhance import PARAMETRIC
from ..pipeline import load_config, standard_conditions


@dataclass
class AppState:
    workdir: Path = field(default_factory=Path.cwd)
    config: dict = field(default_factory=load_config)
    ws: object | None = None  # Workspace
    scanned: object | None = None  # DataFrame da base inteira
    methods: list = field(default_factory=lambda: ["nenhum", "he", "clahe", "gama"])
    extractors: list = field(default_factory=list)
    configured: bool = False
    selection: dict | None = None  # {extrator: SelectionResult}
    selection_version: int = 0
    confirmed: dict = field(default_factory=dict)  # {extrator: {realce: {"theta", "origem"}}}
    profile: object | None = None
    profile_check: tuple | None = None  # (nível, mensagens)
    theta_transferido: bool = False
    bundles: dict = field(default_factory=dict)  # {(código, extrator, protocolo): IndexBundle}
    active_bundle: tuple | None = None
    bench: object | None = None  # ExperimentResult
    bench_version: int = 0

    def __post_init__(self):
        if not self.extractors:
            self.extractors = list(self.config.get("extratores_ativos", ["haralick", "lbp"]))

    @property
    def profiles_dir(self) -> Path:
        return self.workdir / "profiles"

    @property
    def runs_dir(self) -> Path:
        return self.workdir / "runs"

    @property
    def cache_dir(self) -> Path:
        return self.workdir / "cache"

    def reset_downstream(self, level: str) -> None:
        """Invalida o que depende da base ou da configuração."""
        if level in ("base", "config"):
            self.selection = None
            self.selection_version += 1
            if self.profile is None:
                self.confirmed = {}
        for b in self.bundles.values():
            if getattr(b, "index", None) is not None:
                b.index.close()
        self.bundles = {}
        self.active_bundle = None
        self.bench = None
        self.bench_version += 1

    def conditions_for(self, extractor: str):
        conds = standard_conditions(self.config, self.confirmed.get(extractor))
        return [c for c in conds if c.method in self.methods]

    def missing_theta(self, extractor: str) -> list[str]:
        return [m for m in PARAMETRIC if m in self.methods and m not in self.confirmed.get(extractor, {})]

    def bench_meta(self) -> dict:
        """Colunas de rastreio por extrator: só o extrator do perfil leva o nome do perfil."""
        if self.profile is None:
            return {}
        return {self.profile.extractor: {"perfil": self.profile.name, "theta_transferido": bool(self.theta_transferido)}}

    # etapas (para liberar abas)
    def unlocked(self) -> dict[str, bool]:
        return {
            "base": True,
            "metodos": self.ws is not None,
            "selecao": self.ws is not None and self.configured,
            "indexacao": self.ws is not None and self.configured,
            "consulta": bool(self.bundles),
            "benchmark": self.ws is not None and self.configured,
        }
