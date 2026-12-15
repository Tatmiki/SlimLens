"""Perfis de parâmetros: salvar, carregar e verificar compatibilidade.

Um perfil é uma pasta com:
  profile.json                  θ escolhido e o contexto da escolha
  split.csv                     a divisão seleção/teste usada
  scaler_<extrator>_<realce>.npz média e desvio do z-score ajustados na seleção

Regra central: se o perfil for usado num benchmark sobre a mesma base, a
divisão é sempre a do split.csv do perfil.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

from .dataset import load_split, save_split
from .features import load_scaler, save_scaler

PROFILE_VERSION = 1
VERDE, AMARELO, VERMELHO = "verde", "amarelo", "vermelho"
_ORDER = {VERDE: 0, AMARELO: 1, VERMELHO: 2}


class ProfileError(Exception):
    """Perfil ilegível, incompleto ou de versão desconhecida."""


@dataclass
class Profile:
    path: Path
    data: dict
    split: pd.DataFrame
    scalers: dict[str, StandardScaler] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.data.get("nome", self.path.name)

    @property
    def extractor(self) -> str:
        return self.data["extrator"]["nome"]

    @property
    def base(self) -> dict:
        return self.data.get("base", {})

    @property
    def realces(self) -> dict:
        return self.data.get("realces", {})

    def chosen(self) -> dict[str, dict]:
        """{realce: {"theta": ..., "origem": ...}} no formato de ``standard_conditions``."""
        return {m: {"theta": dict(v["theta"]), "origem": v.get("origem", "perfil")}
                for m, v in self.realces.items()}


@dataclass
class ProfileSummary:
    nome: str
    caminho: str
    extrator: str
    criado_em: str
    base: str
    n_imagens: int
    thetas: dict


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for mod, name in (("cv2", "opencv"), ("mahotas", "mahotas"), ("skimage", "scikit-image"),
                      ("sklearn", "scikit-learn"), ("numpy", "numpy")):
        try:
            out[name] = __import__(mod).__version__
        except Exception:  # pragma: no cover
            pass
    return out


def save_profile(path: str | Path, base_info: dict, split_df: pd.DataFrame, extractor_cfg: dict,
                 criterion_cfg: dict, selection_results, scalers: dict[str, StandardScaler],
                 distance: str = "l2", name: str | None = None) -> Path:
    """Grava o perfil em ``path`` (pasta).

    ``extractor_cfg``: {"nome": "haralick", ...parâmetros}.
    ``selection_results``: ``SelectionResult`` do extrator, ou dict {realce: info}
    com pelo menos "theta" (e opcionalmente F, S, rho, rho0, spearman_F_P10, origem...).
    ``scalers``: {realce: StandardScaler ajustado na seleção com o θ escolhido}.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    extractor = extractor_cfg["nome"]
    chosen = getattr(selection_results, "chosen", selection_results)
    realces = {}
    for m, info in chosen.items():
        entry = {k: v for k, v in info.items()}
        entry.setdefault("origem", "automatica")
        if m in scalers:
            fname = f"scaler_{extractor}_{m}.npz"
            save_scaler(scalers[m], path / fname)
            entry["scaler"] = fname
        realces[m] = entry
    save_split(split_df, path / "split.csv")
    data = {
        "versao_perfil": PROFILE_VERSION,
        "nome": name or path.name,
        "criado_em": datetime.now().astimezone().isoformat(timespec="seconds"),
        "base": {k: base_info.get(k) for k in (
            "caminho", "classes", "n_imagens", "n_imagens_base", "hash_lista_arquivos", "redimensionamento",
            "subconjunto_balanceado", "deduplicacao", "colorida", "realce_luminancia")},
        "divisao": {"semente": base_info.get("semente"), "selecao": base_info.get("selecao", 0.6),
                    "selecao_valid": base_info.get("selecao_valid", 0.25), "arquivo": "split.csv"},
        "extrator": dict(extractor_cfg),
        "distancia": distance,
        "criterio": dict(criterion_cfg),
        "realces": realces,
        "versoes": _versions(),
    }
    (path / "profile.json").write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_default),
                                       encoding="utf-8")
    return path


def _json_default(o):
    import numpy as np

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def load_profile(path: str | Path) -> Profile:
    path = Path(path)
    pj = path / "profile.json"
    if not pj.exists():
        raise ProfileError(f"profile.json não encontrado em {path}")
    try:
        data = json.loads(pj.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProfileError(f"profile.json inválido: {exc}") from exc
    if data.get("versao_perfil") != PROFILE_VERSION:
        raise ProfileError(f"versao_perfil desconhecida: {data.get('versao_perfil')!r} (esperada {PROFILE_VERSION})")
    for key in ("base", "extrator", "realces"):
        if key not in data:
            raise ProfileError(f"profile.json sem o campo '{key}'")
    split_name = data.get("divisao", {}).get("arquivo", "split.csv")
    if not (path / split_name).exists():
        raise ProfileError(f"arquivo de divisão ausente: {split_name}")
    split = load_split(path / split_name)
    scalers = {}
    for m, info in data["realces"].items():
        if "theta" not in info:
            raise ProfileError(f"realce '{m}' sem θ")
        f = info.get("scaler")
        if f:
            if not (path / f).exists():
                raise ProfileError(f"scaler ausente: {f}")
            scalers[m] = load_scaler(path / f)
    return Profile(path, data, split, scalers)


def _worst(a: str, b: str) -> str:
    return a if _ORDER[a] >= _ORDER[b] else b


def _extractor_differs(profile: Profile, config: dict) -> bool:
    req = dict(config.get("extrator", {}))
    if not req:
        return False
    have = dict(profile.data["extrator"])
    keys = set(req) | set(have)
    return any(_norm(req.get(k)) != _norm(have.get(k)) for k in keys)


def _norm(v):
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def _preprocessing_differs(profile: Profile, base_info: dict, config: dict) -> list[str]:
    diffs = []
    req_size = config.get("redimensionamento", base_info.get("redimensionamento"))
    if req_size is not None and list(req_size) != list(profile.base.get("redimensionamento") or []):
        diffs.append(f"redimensionamento {list(req_size)} ≠ {profile.base.get('redimensionamento')}")
    req_lum = config.get("realce_luminancia", base_info.get("realce_luminancia"))
    prof_lum = profile.base.get("realce_luminancia")
    if req_lum is not None and prof_lum is not None and bool(req_lum) != bool(prof_lum):
        diffs.append("realce na luminância diferente")
    return diffs


def _split_differs(profile: Profile, config: dict) -> bool:
    """O usuário pediu uma divisão diferente da do perfil?"""
    if config.get("usar_split_do_perfil", True):
        return False
    req = config.get("divisao", {})
    have = profile.data.get("divisao", {})
    for k in ("semente", "selecao", "selecao_valid"):
        if k in req and req[k] is not None and _norm(req[k]) != _norm(have.get(k)):
            return True
    return bool(config.get("divisao_nova", False))


def check_compatibility(profile: Profile, base_info: dict, config: dict) -> tuple[str, list[str]]:
    """Classifica o uso do perfil sobre a base/configuração atuais.

    ``config`` pode conter: "extrator" ({"nome", ...}), "redimensionamento",
    "realce_luminancia", "divisao" ({"semente", "selecao", "selecao_valid"}),
    "usar_split_do_perfil" (padrão True) e "divisao_nova" (força outra divisão).
    Devolve ("verde" | "amarelo" | "vermelho", mensagens).
    """
    level, msgs = VERDE, []
    same_base = base_info.get("hash_lista_arquivos") == profile.base.get("hash_lista_arquivos")
    if not same_base:
        level = _worst(level, AMARELO)
        msgs.append("Base diferente (hash da lista de arquivos não confere): os parâmetros estão sendo "
                    "transferidos de outra base. Consultas liberadas; benchmark marcado como "
                    "'parâmetros transferidos'.")
    else:
        if _split_differs(profile, config):
            level = _worst(level, VERMELHO)
            msgs.append("Mesma base, mas foi pedida uma divisão diferente da do perfil: imagens da seleção "
                        "antiga iriam para o teste (vazamento). Reutilize o split.csv do perfil.")
        else:
            msgs.append("Mesma base: a divisão do split.csv do perfil será usada.")
    if _extractor_differs(profile, config):
        level = _worst(level, AMARELO)
        msgs.append(f"θ foi escolhido com outro extrator/configuração ({profile.data['extrator']}); "
                    "o benchmark será registrado com theta_transferido = true.")
    for d in _preprocessing_differs(profile, base_info, config):
        level = _worst(level, AMARELO)
        msgs.append(f"Pré-processamento diferente: {d}; benchmark registrado com theta_transferido = true.")
    if level == VERDE:
        msgs.insert(0, "Mesma base, mesmo extrator e mesmo pré-processamento: θ, divisão e scaler carregados.")
    return level, msgs


def theta_transferred(profile: Profile, base_info: dict, config: dict) -> bool:
    same_base = base_info.get("hash_lista_arquivos") == profile.base.get("hash_lista_arquivos")
    return (not same_base) or _extractor_differs(profile, config) or bool(
        _preprocessing_differs(profile, base_info, config))


def inspect_profile(path: str | Path, base_info: dict, config: dict) -> tuple[str, list[str], Profile | None]:
    """Carrega e verifica; erros de leitura viram nível vermelho com a explicação."""
    try:
        prof = load_profile(path)
    except ProfileError as exc:
        return VERMELHO, [f"Perfil não carregado: {exc}"], None
    level, msgs = check_compatibility(prof, base_info, config)
    return level, msgs, prof


def list_profiles(root: str | Path = "profiles/") -> list[ProfileSummary]:
    root = Path(root)
    out = []
    if not root.exists():
        return out
    for d in sorted(p for p in root.iterdir() if (p / "profile.json").exists()):
        try:
            data = json.loads((d / "profile.json").read_text(encoding="utf-8"))
            out.append(ProfileSummary(
                nome=data.get("nome", d.name), caminho=str(d),
                extrator=data.get("extrator", {}).get("nome", "?"), criado_em=data.get("criado_em", ""),
                base=data.get("base", {}).get("caminho", ""), n_imagens=int(data.get("base", {}).get("n_imagens") or 0),
                thetas={m: v.get("theta") for m, v in data.get("realces", {}).items()}))
        except (json.JSONDecodeError, OSError, AttributeError):
            continue
    return out
