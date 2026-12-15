"""Aba 3: seleção automática de θ, perfis e confirmação."""

from __future__ import annotations

import json
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .. import plots
from ..enhance import PARAMETRIC, build_enhancers, theta_key, theta_label
from ..experiment import new_run_dir, write_run_header
from ..features import EXTRACTORS, extractor_config, fit_scaler
from ..pipeline import Workspace
from ..profiles import (AMARELO, VERDE, VERMELHO, inspect_profile, list_profiles, save_profile,
                        theta_transferred)
from ..selection import run_selection, save_selection
from .tab_common import Tab
from .widgets import DataTable, FigurePanel, ImageCard, Message, clear

LEVEL_KIND = {VERDE: "ok", AMARELO: "aviso", VERMELHO: "erro"}


class SelectionTab(Tab):
    def build(self):
        self.header("Seleção de parâmetros (θ)",
                    "F(θ) é calculado só em seleção-treino; o P@10 em seleção-validação serve para validar o "
                    "critério (Spearman). O conjunto de teste não é usado aqui.")
        self._build_profiles()

        f = self.section("Busca na grade")
        self.grid_info = ttk.Label(f, text="", style="Muted.TLabel")
        self.grid_info.pack(anchor="w")
        bar = ttk.Frame(f)
        bar.pack(fill="x", pady=(8, 0))
        self.run_btn = self.app.action_button(bar, "Rodar seleção", self.run_selection, accent=True)
        self.run_btn.pack(side="left")
        self.confirm_btn = ttk.Button(bar, text="Confirmar seleção", command=self.confirm)
        self.confirm_btn.pack(side="left", padx=8)
        self.confirmed_lbl = ttk.Label(f, text="", style="Muted.TLabel", wraplength=1100, justify="left")
        self.confirmed_lbl.pack(anchor="w", pady=(8, 0))

        self.results = ttk.Frame(self.body)
        self.results.pack(fill="both", expand=True, pady=(6, 0))
        self._shown_version = None

    # -- perfis ------------------------------------------------------------
    def _build_profiles(self):
        f = self.section("Perfis de parâmetros")
        cols = ttk.Frame(f)
        cols.pack(fill="x")
        load = ttk.Frame(cols)
        load.pack(side="left", fill="both", expand=True, padx=(0, 20))
        ttk.Label(load, text="Carregar perfil", style="Section.TLabel").pack(anchor="w")
        row = ttk.Frame(load)
        row.pack(fill="x", pady=4)
        self.prof_choice = tk.StringVar()
        self.prof_combo = ttk.Combobox(row, textvariable=self.prof_choice, state="readonly", width=48)
        self.prof_combo.pack(side="left")
        ttk.Button(row, text="Outra pasta…", command=self.choose_profile_dir).pack(side="left", padx=6)
        row2 = ttk.Frame(load)
        row2.pack(fill="x")
        self.load_prof_btn = self.app.action_button(row2, "Verificar e carregar", self.load_profile)
        self.load_prof_btn.pack(side="left")
        self.unload_btn = ttk.Button(row2, text="Descarregar perfil", command=self.unload_profile)
        self.unload_btn.pack(side="left", padx=6)
        holder = ttk.Frame(load)
        holder.pack(fill="x")
        self.prof_msg = Message(holder)

        save = ttk.Frame(cols)
        save.pack(side="left", fill="both", expand=True)
        ttk.Label(save, text="Salvar perfil", style="Section.TLabel").pack(anchor="w")
        row = ttk.Frame(save)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text="Extrator").pack(side="left")
        self.save_ext = tk.StringVar()
        self.save_ext_combo = ttk.Combobox(row, textvariable=self.save_ext, state="readonly", width=12)
        self.save_ext_combo.pack(side="left", padx=6)
        ttk.Label(row, text="Nome").pack(side="left", padx=(8, 0))
        self.save_name = tk.StringVar()
        ttk.Entry(row, textvariable=self.save_name, width=30).pack(side="left", padx=6)
        self.save_btn = self.app.action_button(save, "Salvar perfil", self.save_profile)
        self.save_btn.pack(anchor="w")
        self.save_hint = ttk.Label(save, text="", style="Muted.TLabel")
        self.save_hint.pack(anchor="w", pady=(4, 0))
        self._profile_paths: dict[str, str] = {}

    def _refresh_profiles(self):
        saved = list_profiles(self.s.profiles_dir)
        custom = {k: v for k, v in self._profile_paths.items() if k.startswith("(pasta)")}
        self._profile_paths = {f"{p.nome}  ·  {p.extrator}  ·  {p.criado_em[:16]}": p.caminho for p in saved}
        self._profile_paths.update(custom)
        values = list(self._profile_paths)
        self.prof_combo["values"] = values
        if self.prof_choice.get() not in values:
            self.prof_choice.set(values[0] if values else "")
        exts = [e for e in self.s.extractors if e in self.s.confirmed]
        self.save_ext_combo["values"] = exts
        if self.save_ext.get() not in exts:
            self.save_ext.set(exts[0] if exts else "")
        if exts and self.s.ws is not None and not self.save_name.get():
            self.save_name.set(f"{self.s.ws.root.name.lower()}_{self.save_ext.get()}_s{self.s.ws.base_info.get('semente')}")
        self.save_hint.configure(text="" if exts else "Confirme uma seleção (abaixo) para poder salvar um perfil.")
        if not self.app.runner.busy:
            self.save_btn.state(["!disabled"] if exts else ["disabled"])
        self.unload_btn.state(["!disabled"] if self.s.profile is not None else ["disabled"])
        if self.s.profile_check:
            level, msgs = self.s.profile_check
            self.prof_msg.show(level.upper() + "\n" + "\n".join(f"• {m}" for m in msgs), LEVEL_KIND[level])
        else:
            self.prof_msg.hide()

    def choose_profile_dir(self):
        d = filedialog.askdirectory(parent=self, initialdir=str(self.s.profiles_dir if self.s.profiles_dir.exists()
                                                                else self.s.workdir),
                                    title="Pasta do perfil (com profile.json)", mustexist=True)
        if d:
            label = f"(pasta) {d}"
            self._profile_paths[label] = d
            self.prof_combo["values"] = list(self._profile_paths)
            self.prof_choice.set(label)

    def _check_config(self, extractor):
        ws = self.s.ws
        return {"extrator": {"nome": extractor, **extractor_config(self.s.config, extractor)},
                "redimensionamento": ws.base_info["redimensionamento"],
                "realce_luminancia": ws.base_info["realce_luminancia"]}

    def load_profile(self):
        folder = self._profile_paths.get(self.prof_choice.get())
        if not folder:
            messagebox.showwarning("Perfil", "Escolha um perfil salvo ou uma pasta.", parent=self)
            return
        s = self.s
        ws = s.ws

        def work(progress):
            progress(0.1, "Verificando o perfil")
            level, msgs, prof = inspect_profile(folder, ws.base_info, {})
            if prof is None:
                return level, msgs, None, None
            level, msgs, prof = inspect_profile(folder, ws.base_info, self._check_config(prof.extractor))
            new_ws = None
            same = ws.base_info["hash_lista_arquivos"] == prof.base.get("hash_lista_arquivos")
            if level != VERMELHO and same and not ws.base_info.get("divisao_do_perfil"):
                progress(0.4, "Aplicando a divisão do split.csv do perfil")
                new_ws = Workspace.create(ws.root, s.config, split_df=prof.split, luminance=ws.luminance,
                                          cache_dir=s.cache_dir)
            return level, msgs, prof, new_ws

        def done(res):
            level, msgs, prof, new_ws = res
            s.profile_check = (level, msgs)
            if prof is None or level == VERMELHO:
                return
            if new_ws is not None:
                s.ws = new_ws
                s.reset_downstream("base")
            s.profile = prof
            s.theta_transferido = theta_transferred(prof, s.ws.base_info, self._check_config(prof.extractor))
            if prof.extractor not in s.extractors:
                s.extractors = s.extractors + [prof.extractor]
            s.confirmed = {prof.extractor: prof.chosen()}

        self.app.run_task("Carregar perfil", work, done)

    def unload_profile(self):
        s = self.s
        s.profile, s.profile_check, s.theta_transferido = None, None, False
        s.confirmed = {}
        if s.ws is not None:
            s.ws.base_info["divisao_do_perfil"] = False
        s.reset_downstream("selecao")
        self.app.notify()

    def save_profile(self):
        s = self.s
        e, name = self.save_ext.get(), self.save_name.get().strip()
        if not e or not name:
            messagebox.showwarning("Perfil", "Escolha o extrator e um nome.", parent=self)
            return
        path = s.profiles_dir / name
        if path.exists() and not messagebox.askyesno("Perfil", f"“{name}” já existe. Sobrescrever?", parent=self):
            return
        ws, res = s.ws, s.selection or {}
        chosen = {}
        for m, info in s.confirmed[e].items():
            base = dict(res[e].chosen.get(m, {})) if e in res else {}
            base.update({"theta": info["theta"], "origem": info["origem"]})
            if "grade_busca" not in base:
                enh = build_enhancers(s.config)[m]
                base["grade_busca"] = {k: sorted({p[k] for p in enh.param_grid}) for k in enh.param_grid[0]}
            chosen[m] = base
        crit = res[e].criterion if e in res else dict(s.config.get("criterio", {}))

        def work(progress):
            scalers = {}
            for i, (m, info) in enumerate(chosen.items()):
                X = ws.features(m, info["theta"], [e], "selecao",
                                progress=lambda f, msg, i=i: progress((i + f) / len(chosen), msg))[e]
                scalers[m] = fit_scaler(X)
            return save_profile(path, ws.base_info, ws.data, {"nome": e, **extractor_config(s.config, e)}, crit,
                                chosen, scalers, distance=s.config.get("distancia", "l2"), name=name)

        self.app.run_task("Salvar perfil", work,
                          lambda p: messagebox.showinfo("Perfil", f"Perfil salvo em\n{p}", parent=self))

    # -- seleção -----------------------------------------------------------
    def run_selection(self):
        s = self.s
        methods = tuple(m for m in PARAMETRIC if m in s.methods)
        if not methods:
            messagebox.showinfo("Seleção", "Nenhum realce parametrizável (CLAHE/Gama) marcado em Métodos.", parent=self)
            return
        ws, exts = s.ws, list(s.extractors)

        def done(res):
            s.selection = res
            s.selection_version += 1

        self.app.run_task("Seleção de θ", lambda progress: run_selection(ws, exts, methods, progress=progress), done)

    def confirm(self):
        s = self.s
        res = s.selection
        if not res:
            return
        s.confirmed = {e: {m: {"theta": v["theta"], "origem": v["origem"]} for m, v in r.chosen.items()}
                       for e, r in res.items()}
        s.profile, s.profile_check, s.theta_transferido = None, None, False
        s.reset_downstream("selecao")
        run_dir = new_run_dir(s.runs_dir)
        write_run_header(s.ws, run_dir, list(res), ())
        save_selection(res, run_dir)
        messagebox.showinfo("Seleção confirmada", f"θ confirmado.\nselection_grid.csv e theta.json gravados em\n{run_dir}",
                            parent=self)
        self.app.notify()

    # -- exibição ----------------------------------------------------------
    def refresh(self):
        s = self.s
        if s.ws is None:
            return
        self._refresh_profiles()
        ws = s.ws
        enh = build_enhancers(s.config)
        n = sum(len(enh[m].param_grid) for m in PARAMETRIC if m in s.methods)
        self.grid_info.configure(
            text=f"{n} combinações de θ (+ sem realce e HE como referência) × extratores {', '.join(s.extractors)} · "
                 f"seleção-treino: {len(ws.indices('selecao_treino'))} imagens · seleção-validação: "
                 f"{len(ws.indices('selecao_valid'))}")
        if s.confirmed:
            txt = "Confirmado: " + "   ".join(
                f"{e}: " + ", ".join(f"{theta_label(m, v['theta'])} ({v['origem']})" for m, v in c.items())
                for e, c in s.confirmed.items())
            if s.profile is not None:
                txt += f"   [perfil {s.profile.name}]"
        else:
            txt = "Nenhum θ confirmado ainda. Sem θ confirmado, só C0, C1, C2 e C4 ficam disponíveis."
        self.confirmed_lbl.configure(text=txt)
        self.confirm_btn.state(["!disabled"] if s.selection else ["disabled"])
        if self._shown_version != s.selection_version:
            self._show_results()

    def _show_results(self):
        s = self.s
        self._shown_version = s.selection_version
        clear(self.results)
        self._figs = []
        res = s.selection
        if not res:
            return
        nb = ttk.Notebook(self.results, style="Inner.TNotebook")
        nb.pack(fill="both", expand=True)
        for e, r in res.items():
            page = ttk.Frame(nb, padding=10)
            nb.add(page, text=EXTRACTORS[e].label)
            self._extractor_page(page, e, r)

    def _extractor_page(self, page, e, r):
        ttk.Label(page, text=f"ρ0 (sem realce) = {r.rho0:.3f}  ·  critério: {r.criterion['nome']}  ·  "
                             f"λ = {r.criterion['lambda']}", style="Muted.TLabel").pack(anchor="w")
        cards = ttk.Frame(page)
        cards.pack(fill="x", pady=8)
        for m, info in r.chosen.items():
            c = ttk.Frame(cards, style="Card.TFrame", padding=12)
            c.pack(side="left", padx=(0, 10), fill="y")
            ttk.Label(c, text=f"θ* {m.upper()}  ({info['origem']})", style="MetricName.TLabel").pack(anchor="w")
            ttk.Label(c, text=theta_label(m, info["theta"]), style="Metric.TLabel").pack(anchor="w")
            sp = info.get("spearman_F_P10", float("nan"))
            ttk.Label(c, text=f"F = {info['F']:.4f}   P@10 val. = {info['P10_val']:.3f}   ρ = {info['rho']:.2f}\n"
                              f"Spearman(F, P@10) = {sp:.3f} (p = {info.get('spearman_p', float('nan')):.3g})",
                      style="Caption.TLabel").pack(anchor="w", pady=(4, 0))

        table = DataTable(page, height=min(16, len(r.grid)))
        table.pack(fill="x")
        show = r.grid[["rotulo", "realce", "S", "R", "rho", "F", "P10_val"]].rename(
            columns={"rotulo": "θ", "rho": "ρ", "P10_val": "P@10 (valid.)"})
        table.set(show, highlight=r.grid["escolhido"].to_numpy())
        ttk.Label(page, text="Linhas destacadas: θ* (maior F). As duas primeiras linhas (sem realce e HE) são referência.",
                  style="Muted.TLabel").pack(anchor="w", pady=(4, 0))

        figs = ttk.Frame(page)
        figs.pack(fill="x", pady=8)
        for m in r.chosen:
            FigurePanel(figs, plots.fig_selection_scatter(r.grid, m), dpi=85).pack(side="left", padx=(0, 10))

        man = ttk.LabelFrame(page, text=" Escolher θ manualmente ", padding=10)
        man.pack(fill="x", pady=(4, 0))
        for m in r.chosen:
            opts = r.grid[r.grid["realce"] == m]
            labels = dict(zip(opts["rotulo"], opts["theta"]))
            row = ttk.Frame(man)
            row.pack(anchor="w", pady=2)
            ttk.Label(row, text=m.upper(), width=7).pack(side="left")
            var = tk.StringVar(value=theta_label(m, r.chosen[m]["theta"]))
            ttk.Combobox(row, textvariable=var, values=list(labels), state="readonly", width=26).pack(side="left")
            ttk.Button(row, text="Usar este θ",
                       command=lambda m=m, var=var, labels=labels, opts=opts: self._manual(r, m, labels[var.get()], opts)
                       ).pack(side="left", padx=6)
        ttk.Label(man, text="A escolha manual fica registrada com origem “manual” no theta.json e nos CSVs.",
                  style="Muted.TLabel").pack(anchor="w", pady=(4, 0))

        ttk.Button(page, text="Exemplo visual: original × padrão × selecionado…",
                   command=lambda: self._visual_example(r)).pack(anchor="w", pady=10)

    def _manual(self, r, m, key, opts):
        if key == theta_key(r.chosen[m]["theta"]):
            return
        r.set_manual(m, json.loads(opts.set_index("theta").loc[key, "theta_json"]))
        self.s.selection_version += 1
        self.refresh()

    def _visual_example(self, r):
        top = tk.Toplevel(self)
        top.title("Exemplo visual")
        top.geometry("1320x780")
        body = ttk.Frame(top, padding=12)
        body.pack(fill="both", expand=True)
        method = tk.StringVar(value=next(iter(r.chosen)))
        bar = ttk.Frame(body)
        bar.pack(anchor="w")
        content = ttk.Frame(body)
        content.pack(fill="both", expand=True, pady=8)
        for m in r.chosen:
            ttk.Radiobutton(bar, text=m.upper(), value=m, variable=method,
                            command=lambda: self._fill_example(content, r, method.get())).pack(side="left", padx=6)
        self._fill_example(content, r, method.get())

    def _fill_example(self, content, r, m):
        clear(content)
        ws = self.s.ws
        default = dict(build_enhancers(self.s.config)[m].default_params)
        chosen = r.chosen[m]["theta"]
        tr = ws.indices("selecao_treino")
        picks = []
        for c in ws.classes[:3]:
            cand = tr[ws.y[tr] == ws.class_index[c]]
            if len(cand):
                picks.append(int(cand[0]))
        for i in picks:
            versions = [("Original", ws.image(i)),
                        (f"Padrão · {theta_label(m, default)}", ws.enhanced(i, m, default)),
                        (f"Selecionado · {theta_label(m, chosen)}", ws.enhanced(i, m, chosen))]
            row = ttk.Frame(content)
            row.pack(fill="x", pady=4)
            ttk.Label(row, text=ws.data["label"].iloc[i], style="Section.TLabel", width=16).pack(side="left", anchor="n")
            for lab, im in versions:
                ImageCard(row, im, lab, size=170).pack(side="left", padx=4)
            FigurePanel(row, plots.fig_histograms([v[1] for v in versions], ["Original", "Padrão", "Selecionado"]),
                        dpi=72).pack(side="left", padx=8, anchor="center")
