"""Aba 6: benchmark de condições × extratores × protocolos."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .. import plots
from ..experiment import new_run_dir, run_benchmarks, write_run_header
from ..features import EXTRACTORS
from ..index import HAVE_SLIMTREE
from ..selection import save_selection
from .tab_common import Tab
from .widgets import DataTable, FigurePanel, Message, clear

COND_HELP = {"C0": "sem realce", "C1": "HE", "C2": "CLAHE padrão", "C3": "CLAHE selecionado",
             "C4": "gama padrão", "C5": "gama selecionada"}


class BenchmarkTab(Tab):
    def build(self):
        self.header("Benchmark", "Roda todas as consultas do teste em cada condição × extrator × protocolo e mede "
                                 "eficácia (P@k, mAP, P×R) e custo (cálculos de distância, leituras de página, tempo).")
        f = self.section("O que rodar")
        self.cond_box = ttk.Frame(f)
        self.cond_box.pack(anchor="w", pady=2)
        self.ext_box = ttk.Frame(f)
        self.ext_box.pack(anchor="w", pady=2)
        pb = ttk.Frame(f)
        pb.pack(anchor="w", pady=2)
        ttk.Label(pb, text="Protocolos", width=11).pack(side="left")
        self.pA, self.pB = tk.BooleanVar(value=True), tk.BooleanVar(value=False)
        ttk.Checkbutton(pb, text="A (árvore = seleção)", variable=self.pA).pack(side="left", padx=(0, 16))
        ttk.Checkbutton(pb, text="B (árvore = todas; remove a própria consulta)", variable=self.pB).pack(side="left")
        self.do_range = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Incluir range queries (percentis 1, 5 e 10 % das distâncias entre pares)",
                        variable=self.do_range).pack(anchor="w", pady=(4, 0))
        self.info = ttk.Label(f, text="", style="Muted.TLabel")
        self.info.pack(anchor="w", pady=(6, 0))
        holder = ttk.Frame(f)
        holder.pack(fill="x")
        self.msg = Message(holder)
        bar = ttk.Frame(self.body)
        bar.pack(fill="x", pady=10)
        self.run_btn = self.app.action_button(bar, "Rodar benchmark", self.run, accent=True)
        self.run_btn.pack(side="left")
        self.results = ttk.Frame(self.body)
        self.results.pack(fill="both", expand=True)
        self.cond_vars, self.ext_vars = {}, {}
        self._shown = None
        self._avail_sig = None

    def refresh(self):
        s = self.s
        if s.ws is None or not s.configured:
            return
        codes = sorted({c.code for e in s.extractors for c in s.conditions_for(e)})
        sig = (tuple(codes), tuple(s.extractors))
        if sig != self._avail_sig:
            self._avail_sig = sig
            clear(self.cond_box)
            clear(self.ext_box)
            ttk.Label(self.cond_box, text="Condições", width=11).pack(side="left")
            old = {k: v.get() for k, v in self.cond_vars.items()}
            self.cond_vars = {}
            for c in codes:
                v = tk.BooleanVar(value=old.get(c, True))
                ttk.Checkbutton(self.cond_box, text=f"{c} {COND_HELP.get(c, '')}", variable=v).pack(side="left",
                                                                                                    padx=(0, 12))
                self.cond_vars[c] = v
            ttk.Label(self.ext_box, text="Extratores", width=11).pack(side="left")
            old = {k: v.get() for k, v in self.ext_vars.items()}
            self.ext_vars = {}
            for e in s.extractors:
                v = tk.BooleanVar(value=old.get(e, True))
                ttk.Checkbutton(self.ext_box, text=EXTRACTORS[e].label, variable=v).pack(side="left", padx=(0, 12))
                self.ext_vars[e] = v
        n_test = len(s.ws.indices("teste"))
        txt = f"{n_test} consultas de teste por condição × extrator × protocolo."
        if s.profile is not None:
            txt += f"  Perfil: {s.profile.name} (theta_transferido = {s.theta_transferido})."
        missing = sorted({m.upper() for e in s.extractors for m in s.missing_theta(e)})
        if missing:
            txt += f"  Sem θ confirmado para {', '.join(missing)}: C3/C5 não entram para esses extratores."
        self.info.configure(text=txt)
        if not HAVE_SLIMTREE:
            self.msg.show("O módulo C++ _slimtree não está compilado. Rode `pip install -e .`.", "erro")
            self.run_btn.state(["disabled"])
        if self._shown != s.bench_version:
            self._show_results()

    def run(self):
        s = self.s
        codes = [c for c, v in self.cond_vars.items() if v.get()]
        exts = [e for e, v in self.ext_vars.items() if v.get()]
        protos = [p for p, v in (("A", self.pA), ("B", self.pB)) if v.get()]
        if not (codes and exts and protos):
            messagebox.showwarning("Benchmark", "Escolha pelo menos uma condição, um extrator e um protocolo.",
                                   parent=self)
            return
        ws, confirmed, selection = s.ws, dict(s.confirmed), s.selection
        meta, do_range = s.bench_meta(), bool(self.do_range.get())
        runs = s.runs_dir

        def work(progress):
            run_dir = new_run_dir(runs)
            write_run_header(ws, run_dir, exts, protos, {"meta_por_extrator": meta, "condicoes": codes})
            if selection:
                save_selection({e: r for e, r in selection.items() if e in exts}, run_dir)
            (run_dir / "theta_confirmado.json").write_text(json.dumps(confirmed, indent=2, ensure_ascii=False),
                                                           encoding="utf-8")
            return run_benchmarks(ws, exts, confirmed, tuple(protos), conditions=codes, run_dir=run_dir,
                                  meta_by_extractor=meta, ranges=do_range, progress=progress)

        def done(res):
            s.bench = res
            s.bench_version += 1

        self.app.run_task("Benchmark", work, done)

    def _show_results(self):
        s = self.s
        self._shown = s.bench_version
        clear(self.results)
        res = s.bench
        if res is None:
            return
        bar = ttk.Frame(self.results)
        bar.pack(fill="x", pady=(0, 6))
        ttk.Label(bar, text=f"Resultados em {res.run_dir}", style="Muted.TLabel").pack(side="left")
        ttk.Button(bar, text="Abrir pasta", command=lambda: self._open(res.run_dir)).pack(side="right")
        ttk.Button(bar, text="Exportar .zip…", command=lambda: self._export_zip(res.run_dir)).pack(side="right", padx=6)
        ttk.Button(bar, text="Exportar summary.csv…", command=lambda: self._export_csv(res)).pack(side="right")

        macro = res.summary[res.summary["classe"] == "macro"]
        cols = ["protocolo", "extrator", "condicao", "theta", "origem_theta", "mAP", "P@5", "P@10", "P@20",
                "calculos_distancia", "leituras_pagina", "tempo_medio_s", "rho_indice", "altura", "nos",
                "busca_sequencial_calculos", "exato_frac", "perfil", "theta_transferido"]
        f = self.section("Resumo (média macro entre classes)", self.results)
        t = DataTable(f, height=min(14, len(macro) + 1))
        t.pack(fill="x")
        t.set(macro[[c for c in cols if c in macro]])
        if (macro["exato_frac"] < 1).any():
            Message(f).show("Alguma consulta da Slim-Tree diferiu da busca sequencial (exato_frac < 1).", "erro")

        nb = ttk.Notebook(self.results, style="Inner.TNotebook")
        nb.pack(fill="both", expand=True, pady=(8, 0))
        for (p, e), cv in res.curves.items():
            page = ttk.Frame(nb, padding=8)
            nb.add(page, text=f"{EXTRACTORS[e].label} · {p}")
            pq = res.per_query[res.per_query["protocolo"] == p]
            sm = res.summary[res.summary["protocolo"] == p]
            figs = [plots.fig_pr_curves(cv, f"Curva P×R (macro) · {e}"),
                    plots.fig_precision_at_k(cv, f"P@k (macro) · {e}"),
                    plots.fig_ap_boxplot(pq, e), plots.fig_distance_counts(sm, e)]
            for i, fig in enumerate(figs):
                FigurePanel(page, fig, dpi=80).grid(row=i // 2, column=i % 2, padx=4, pady=4, sticky="nw")

        page = ttk.Frame(nb, padding=8)
        nb.add(page, text="Estatística")
        for p, st in res.stats.items():
            ttk.Label(page, text=f"Protocolo {p}", style="Section.TLabel").pack(anchor="w", pady=(6, 2))
            for title, key, cols_ in (
                    ("Friedman entre condições", "friedman", None),
                    ("Wilcoxon pareado (correção de Holm; r = Z/√N)", "wilcoxon",
                     ["extrator", "medida", "comparacao", "media_a", "media_b", "p", "p_holm", "r"]),
                    ("Spearman entre Δρ e Δ(cálculos de distância) em relação a C0", "rho_custo", None),
                    ("H5: |ΔAP| em relação a C0, Haralick × LBP", "h5", None)):
                df = st.get(key)
                if df is None or not len(df):
                    continue
                ttk.Label(page, text=title, style="Muted.TLabel").pack(anchor="w", pady=(6, 0))
                tt = DataTable(page, height=min(8, len(df) + 1))
                tt.pack(fill="x")
                tt.set(df[cols_] if cols_ else df)

        page = ttk.Frame(nb, padding=8)
        nb.add(page, text="Por classe")
        tt = DataTable(page, height=16)
        tt.pack(fill="both", expand=True)
        tt.set(res.summary[res.summary["classe"] != "macro"])
        if len(res.range_summary):
            page = ttk.Frame(nb, padding=8)
            nb.add(page, text="Range")
            tt = DataTable(page, height=16)
            tt.pack(fill="both", expand=True)
            tt.set(res.range_summary)

    def _export_csv(self, res):
        f = filedialog.asksaveasfilename(parent=self, defaultextension=".csv", initialfile="summary.csv",
                                         filetypes=[("CSV", "*.csv")])
        if f:
            res.summary.to_csv(f, index=False)

    def _export_zip(self, run_dir: Path):
        f = filedialog.asksaveasfilename(parent=self, defaultextension=".zip", initialfile=f"{Path(run_dir).name}.zip",
                                         filetypes=[("ZIP", "*.zip")])
        if f:
            base = str(Path(f).with_suffix(""))
            shutil.make_archive(base, "zip", root_dir=Path(run_dir).parent, base_dir=Path(run_dir).name)

    def _open(self, path: Path):
        opener = "open" if sys.platform == "darwin" else ("explorer" if sys.platform.startswith("win") else "xdg-open")
        try:
            subprocess.Popen([opener, str(path)])
        except OSError as exc:
            messagebox.showerror("Abrir pasta", str(exc), parent=self)
