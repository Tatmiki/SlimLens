"""Aba 2: configurar realces, extratores, critério e grades de θ."""

from __future__ import annotations

import copy
import json
import tkinter as tk
from tkinter import ttk

from ..features import EXTRACTORS
from .tab_common import Tab, get_num, spin
from .widgets import Message

METHOD_NAMES = {"nenhum": "Sem realce", "he": "HE (equalização global)", "clahe": "CLAHE", "gama": "Gama"}


def _parse(text: str, cast):
    vals = [v.strip().replace(",", ".") for v in text.replace(";", " ").split()]
    return [cast(float(v)) for v in vals if v]


class MethodsTab(Tab):
    def build(self):
        self.header("Configurar métodos", "Escolha os realces e extratores e ajuste o critério e as grades de θ. "
                                          "Mudar algo aqui invalida a seleção, os índices e o benchmark já feitos.")
        cfg = self.s.config
        f = self.section("Realces")
        self.method_vars = {}
        for i, (m, name) in enumerate(METHOD_NAMES.items()):
            v = tk.BooleanVar(value=m in self.s.methods)
            ttk.Checkbutton(f, text=name, variable=v).grid(row=0, column=i, sticky="w", padx=(0, 22))
            self.method_vars[m] = v
        self.lum = tk.BooleanVar(value=True)
        self.lum_w = ttk.Checkbutton(f, text="Realce na luminância (canal L do Lab), para bases coloridas",
                                     variable=self.lum)

        f = self.section("Extratores")
        self.ext_vars = {}
        dims = {"haralick": "52 dim.", "lbp": "59 dim.", "histograma": "64 dim.", "hsv": "128 dim., bases coloridas"}
        for i, (e, ex) in enumerate(EXTRACTORS.items()):
            v = tk.BooleanVar(value=e in self.s.extractors)
            ttk.Checkbutton(f, text=f"{ex.label} ({dims.get(e, '')})", variable=v).grid(
                row=0, column=i, sticky="w", padx=(0, 22))
            self.ext_vars[e] = v

        f = self.section("Critério e distância")
        crit = cfg.get("criterio", {})
        self.crit = tk.StringVar(value=crit.get("nome", "silhueta"))
        self.lam = tk.StringVar(value=str(crit.get("lambda", 0.0)))
        self.dist = tk.StringVar(value=cfg.get("distancia", "l2"))
        ttk.Label(f, text="Separação").grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(f, text="Silhueta", value="silhueta", variable=self.crit).grid(row=0, column=1, sticky="w")
        ttk.Radiobutton(f, text="1 − razão intra/inter", value="razao", variable=self.crit).grid(
            row=0, column=2, sticky="w", padx=(12, 0))
        ttk.Label(f, text="λ (punição de ρ)").grid(row=1, column=0, sticky="w", pady=4)
        spin(f, 0, 10, self.lam, 0.05, 7).grid(row=1, column=1, sticky="w")
        ttk.Label(f, text="F(θ) = S(θ) − λ·max(0, ρ(θ) − ρ0); com λ = 0, só a separação conta.",
                  style="Muted.TLabel").grid(row=1, column=2, columnspan=3, sticky="w", padx=(12, 0))
        ttk.Label(f, text="Distância").grid(row=2, column=0, sticky="w")
        ttk.Radiobutton(f, text="Euclidiana (L2)", value="l2", variable=self.dist).grid(row=2, column=1, sticky="w")
        ttk.Radiobutton(f, text="Manhattan (L1)", value="l1", variable=self.dist).grid(
            row=2, column=2, sticky="w", padx=(12, 0))

        f = self.section("Grades de θ (valores separados por espaço)")
        r = cfg.get("realces", {})
        cl, ga = r.get("clahe", {}), r.get("gama", {})
        self.clips = tk.StringVar(value=" ".join(f"{v:g}" for v in cl.get("grade_busca", {}).get("clip", [1, 2, 3, 4])))
        self.grids = tk.StringVar(value=" ".join(str(v) for v in cl.get("grade_busca", {}).get("grade", [4, 8, 16])))
        self.gammas = tk.StringVar(value=" ".join(f"{v:g}" for v in ga.get("grade_busca", {}).get("gamma", [])))
        dpar = cl.get("padrao", {"clip": 2.0, "grade": 8})
        self.dclip = tk.StringVar(value=f"{dpar['clip']:g}")
        self.dgrid = tk.StringVar(value=str(dpar["grade"]))
        self.dgamma = tk.StringVar(value=f"{ga.get('padrao', {'gamma': 0.8})['gamma']:g}")
        rows = [("CLAHE: clipLimit", self.clips), ("CLAHE: grade (n×n)", self.grids), ("Gama: γ", self.gammas)]
        for i, (lab, var) in enumerate(rows):
            ttk.Label(f, text=lab).grid(row=i, column=0, sticky="w", pady=3)
            ttk.Entry(f, textvariable=var, width=60).grid(row=i, column=1, sticky="w", padx=8)
        ttk.Label(f, text="Padrões da literatura (C2 e C4)", style="Section.TLabel").grid(
            row=3, column=0, sticky="w", pady=(10, 2))
        d = ttk.Frame(f)
        d.grid(row=4, column=0, columnspan=2, sticky="w")
        ttk.Label(d, text="CLAHE clip").pack(side="left")
        spin(d, 0.1, 40, self.dclip, 0.5, 6).pack(side="left", padx=(6, 16))
        ttk.Label(d, text="grade").pack(side="left")
        spin(d, 1, 64, self.dgrid, 1, 5).pack(side="left", padx=(6, 16))
        ttk.Label(d, text="γ").pack(side="left")
        spin(d, 0.05, 5, self.dgamma, 0.05, 6).pack(side="left", padx=6)

        bar = ttk.Frame(self.body)
        bar.pack(fill="x", pady=10)
        self.apply_btn = self.app.action_button(bar, "Aplicar configuração", self.apply, accent=True)
        self.apply_btn.pack(side="left")
        holder = ttk.Frame(self.body)
        holder.pack(fill="x")
        self.msg = Message(holder)

    def refresh(self):
        ws = self.s.ws
        if ws is not None and ws.color:
            self.lum.set(ws.luminance)
            if not self.lum_w.winfo_ismapped():
                self.lum_w.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))
        else:
            self.lum_w.grid_forget()

    def apply(self):
        ws = self.s.ws
        cfg = copy.deepcopy(self.s.config)
        try:
            clips, grids = _parse(self.clips.get(), float), _parse(self.grids.get(), int)
            gammas = _parse(self.gammas.get(), float)
            lam = get_num(self.lam, float, "λ")
            dclip, dgrid, dgamma = get_num(self.dclip, float), get_num(self.dgrid, int), get_num(self.dgamma, float)
        except ValueError as exc:
            self.msg.show(f"Valor inválido: {exc}", "erro")
            return
        methods = [m for m, v in self.method_vars.items() if v.get()]
        extractors = [e for e, v in self.ext_vars.items() if v.get()]
        if not extractors:
            self.msg.show("Escolha pelo menos um extrator.", "erro")
            return
        if not methods:
            self.msg.show("Escolha pelo menos um realce.", "erro")
            return
        if not clips or not grids or not gammas:
            self.msg.show("As grades não podem ficar vazias.", "erro")
            return
        cfg.setdefault("criterio", {}).update({"nome": self.crit.get(), "lambda": lam})
        cfg["distancia"] = self.dist.get()
        r = cfg.setdefault("realces", {})
        r.setdefault("clahe", {})["grade_busca"] = {"clip": clips, "grade": grids}
        r["clahe"]["padrao"] = {"clip": dclip, "grade": dgrid}
        r.setdefault("gama", {})["grade_busca"] = {"gamma": gammas}
        r["gama"]["padrao"] = {"gamma": dgamma}
        lum = bool(self.lum.get()) if ws.color else ws.luminance
        changed = (json.dumps(cfg, sort_keys=True) != json.dumps(self.s.config, sort_keys=True) or
                   lum != ws.luminance or methods != self.s.methods or extractors != self.s.extractors)
        self.s.config = cfg
        ws.config = cfg
        ws.luminance = lum
        ws.base_info["realce_luminancia"] = lum
        self.s.methods, self.s.extractors = methods, extractors
        if changed and self.s.configured:
            self.s.reset_downstream("config")
        self.s.configured = True
        n_clahe = len(clips) * len(grids)
        text = f"Configuração aplicada. CLAHE: {n_clahe} combinações · Gama: {len(gammas)} valores."
        if "hsv" in extractors and not ws.color:
            text += "\nAtenção: o histograma HSV foi pensado para bases coloridas; numa base em cinza ele não discrimina."
        if n_clahe != len(gammas):
            text += "\nAtenção: as grades têm tamanhos diferentes, e um método pode ser favorecido por ter sido mais explorado."
        self.msg.show(text, "aviso" if "Atenção" in text else "ok")
        self.app.notify()
