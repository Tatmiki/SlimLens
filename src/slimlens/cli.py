"""Linha de comando do SlimLens.

  slimlens selecao     --base PASTA [--extratores haralick lbp] [--perfil NOME]
  slimlens experimento --base PASTA [--protocolos A B] [--perfil-carregar profiles/x]
  slimlens app         [--pasta PASTA_DE_TRABALHO]   (abre a interface gráfica Tkinter)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import Workspace, load_config


def _progress(f: float, msg: str) -> None:
    bar = "#" * int(30 * f)
    sys.stderr.write(f"\r[{bar:<30}] {100 * f:5.1f}%  {msg[:70]:<70}")
    sys.stderr.flush()
    if f >= 1.0:
        sys.stderr.write("\n")


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--base", required=True, help="pasta da base (uma subpasta por classe)")
    p.add_argument("--config", default=None, help="JSON de configuração (padrão: config/default.json)")
    p.add_argument("--extratores", nargs="+", default=None, help="haralick lbp histograma hsv")
    p.add_argument("--por-classe", type=int, default=None, help="subconjunto balanceado (0 = base inteira)")
    p.add_argument("--semente", type=int, default=None)
    p.add_argument("--sem-dedup", action="store_true", help="não deduplicar com pHash")
    p.add_argument("--cache", default="cache", help="pasta do cache de vetores ('' desativa)")
    p.add_argument("--runs", default="runs", help="pasta das execuções")
    p.add_argument("--n-jobs", type=int, default=None)


def _workspace(args, split_df=None) -> Workspace:
    cfg = load_config(args.config)
    return Workspace.create(args.base, cfg, per_class=args.por_classe, dedup=False if args.sem_dedup else None,
                            seed=args.semente, split_df=split_df, cache_dir=args.cache or None,
                            n_jobs=args.n_jobs, progress=_progress)


def cmd_selecao(args) -> None:
    from .experiment import new_run_dir, write_run_header
    from .selection import run_selection, save_selection

    ws = _workspace(args)
    ext = args.extratores or ws.config.get("extratores_ativos", ["haralick", "lbp"])
    print(ws.split_summary().to_string())
    res = run_selection(ws, ext, progress=_progress)
    run_dir = new_run_dir(args.runs)
    write_run_header(ws, run_dir, ext, ())
    save_selection(res, run_dir)
    for e, r in res.items():
        print(f"\n== {e} (ρ0 = {r.rho0:.3f})")
        for m, info in r.chosen.items():
            print(f"  {m}: θ* = {info['theta']}  F = {info['F']:.4f}  P@10_val = {info['P10_val']:.4f}  "
                  f"Spearman(F, P@10) = {info['spearman_F_P10']:.3f}")
        if args.perfil:
            _save_profile(ws, r, e, Path("profiles") / f"{args.perfil}_{e}" if len(res) > 1 else Path("profiles") / args.perfil)
    print(f"\nResultados em {run_dir}")


def _save_profile(ws, result, extractor, path):
    from .features import extractor_config, fit_scaler
    from .profiles import save_profile

    scalers = {}
    for m, info in result.chosen.items():
        X = ws.features(m, info["theta"], [extractor], "selecao")[extractor]
        scalers[m] = fit_scaler(X)
    save_profile(path, ws.base_info, ws.data, {"nome": extractor, **extractor_config(ws.config, extractor)},
                 result.criterion, result, scalers, distance=ws.config.get("distancia", "l2"), name=path.name)
    print(f"Perfil salvo em {path}")


def cmd_experimento(args) -> None:
    from .experiment import run_experiment
    from .features import extractor_config
    from .profiles import VERMELHO, check_compatibility, load_profile, theta_transferred

    chosen = None
    meta = {}
    if args.perfil_carregar:
        prof = load_profile(args.perfil_carregar)
        ws = _workspace(args, split_df=None)
        same = ws.base_info["hash_lista_arquivos"] == prof.base.get("hash_lista_arquivos")
        if same:
            ws = _workspace(args, split_df=prof.split)
        conf = {"extrator": {"nome": prof.extractor, **extractor_config(ws.config, prof.extractor)},
                "redimensionamento": ws.base_info["redimensionamento"],
                "realce_luminancia": ws.base_info["realce_luminancia"]}
        level, msgs = check_compatibility(prof, ws.base_info, conf)
        print(f"Perfil {prof.name}: {level.upper()}\n  " + "\n  ".join(msgs))
        if level == VERMELHO:
            sys.exit(2)
        chosen = {prof.extractor: prof.chosen()}
        args.extratores = [prof.extractor]
        meta = {"perfil": prof.name, "theta_transferido": theta_transferred(prof, ws.base_info, conf)}
    else:
        ws = _workspace(args)
    ext = args.extratores or ws.config.get("extratores_ativos", ["haralick", "lbp"])
    print(ws.split_summary().to_string())
    res = run_experiment(ws, ext, tuple(p.upper() for p in args.protocolos), chosen=chosen,
                         runs_root=args.runs, meta=meta, ranges=not args.sem_range, progress=_progress)
    cols = ["protocolo", "extrator", "condicao", "theta", "mAP", "P@10", "calculos_distancia", "leituras_pagina",
            "rho_indice", "exato_frac"]
    macro = res.summary[res.summary["classe"] == "macro"]
    print(macro[[c for c in cols if c in macro]].to_string(index=False))
    for p, s in res.stats.items():
        if len(s["friedman"]):
            print(f"\nFriedman (protocolo {p}):\n" + s["friedman"].to_string(index=False))
        if len(s["wilcoxon"]):
            print(f"\nWilcoxon (protocolo {p}):\n" + s["wilcoxon"][
                ["extrator", "medida", "comparacao", "media_a", "media_b", "p", "p_holm", "r"]].to_string(index=False))
    print(f"\nResultados em {res.run_dir}")


def cmd_app(args) -> None:
    from .gui.app import run

    run(Path(args.pasta))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="slimlens", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("selecao", help="seleção automática de θ (grava selection_grid.csv e theta.json)")
    _common(p)
    p.add_argument("--perfil", default=None, help="salvar um perfil com este nome em profiles/")
    p.set_defaults(func=cmd_selecao)
    p = sub.add_parser("experimento", help="seleção + benchmark C0..C5 × extratores + estatística")
    _common(p)
    p.add_argument("--protocolos", nargs="+", default=["A"], help="A e/ou B")
    p.add_argument("--perfil-carregar", default=None, help="usar θ e divisão de um perfil salvo")
    p.add_argument("--sem-range", action="store_true", help="não rodar range queries")
    p.set_defaults(func=cmd_experimento)
    p = sub.add_parser("app", help="abre a interface gráfica (Tkinter)")
    p.add_argument("--pasta", default=".", help="pasta de trabalho (onde ficam profiles/, runs/ e cache/)")
    p.set_defaults(func=cmd_app)
    args = ap.parse_args(argv)
    if getattr(args, "config", None):
        json.loads(Path(args.config).read_text(encoding="utf-8"))  # valida cedo
    args.func(args)


if __name__ == "__main__":
    main()
