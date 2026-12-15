"""Aba 1: carregar a base."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd

from .. import dataset as ds
from ..pipeline import Workspace
from .tab_common import Tab, get_num, spin
from .widgets import DataTable, ImageCard, Message, clear, thumbnail_pil


class BaseTab(Tab):
    def build(self):
        self.header("Carregar base", "Pasta com uma subpasta por classe; o nome da subpasta é o rótulo. "
                                     "Extensões aceitas: .png, .jpg, .jpeg, .bmp, .tif.")
        cfg = self.s.config
        bcfg, dcfg = cfg.get("base", {}), cfg.get("divisao", {})
        size = cfg.get("imagem", {}).get("tamanho", [256, 256])

        f = self.section("Pasta da base")
        self.path = tk.StringVar(value=bcfg.get("ultimo_caminho", ""))
        row = ttk.Frame(f)
        row.pack(fill="x")
        ttk.Entry(row, textvariable=self.path).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Escolher pasta…", command=self.choose_folder).pack(side="left", padx=(8, 0))

        f = self.section("Opções")
        self.w = tk.StringVar(value=str(size[0]))
        self.h = tk.StringVar(value=str(size[1]))
        self.seed = tk.StringVar(value=str(bcfg.get("semente", 42)))
        self.dedup = tk.BooleanVar(value=bool(bcfg.get("deduplicacao", True)))
        self.balanced = tk.BooleanVar(value=bcfg.get("subconjunto_balanceado") is not None)
        self.per_class = tk.StringVar(value=str(bcfg.get("subconjunto_balanceado") or 1000))
        self.sel = tk.StringVar(value=str(dcfg.get("selecao", 0.6)))
        self.val = tk.StringVar(value=str(dcfg.get("selecao_valid", 0.25)))
        g = ttk.Frame(f)
        g.pack(anchor="w")
        ttk.Label(g, text="Tamanho (largura × altura)").grid(row=0, column=0, sticky="w", pady=3)
        sz = ttk.Frame(g)
        sz.grid(row=0, column=1, sticky="w", padx=8)
        spin(sz, 32, 2048, self.w, 32, 6).pack(side="left")
        ttk.Label(sz, text=" × ").pack(side="left")
        spin(sz, 32, 2048, self.h, 32, 6).pack(side="left")
        ttk.Label(g, text="Semente").grid(row=0, column=2, sticky="w", padx=(24, 0))
        self.seed_w = spin(g, 0, 10_000_000, self.seed, 1, 9)
        self.seed_w.grid(row=0, column=3, sticky="w", padx=8)
        self.dedup_w = ttk.Checkbutton(g, text="Deduplicação (pHash, Hamming ≤ 2)", variable=self.dedup)
        self.dedup_w.grid(row=1, column=0, columnspan=2, sticky="w", pady=3)
        self.bal_w = ttk.Checkbutton(g, text="Subconjunto balanceado: imagens por classe", variable=self.balanced,
                                     command=self._sync)
        self.bal_w.grid(row=2, column=0, sticky="w", pady=3)
        self.pc_w = spin(g, 10, 1_000_000, self.per_class, 100, 9)
        self.pc_w.grid(row=2, column=1, sticky="w", padx=8)
        ttk.Label(g, text="Fração de seleção").grid(row=1, column=2, sticky="w", padx=(24, 0))
        self.sel_w = spin(g, 0.2, 0.9, self.sel, 0.05, 6, "%.2f")
        self.sel_w.grid(row=1, column=3, sticky="w", padx=8)
        ttk.Label(g, text="Validação (dentro da seleção)").grid(row=2, column=2, sticky="w", padx=(24, 0))
        self.val_w = spin(g, 0.1, 0.5, self.val, 0.05, 6, "%.2f")
        self.val_w.grid(row=2, column=3, sticky="w", padx=8)
        holder = ttk.Frame(f)
        holder.pack(fill="x")
        self.lock_msg = Message(holder)

        bar = ttk.Frame(self.body)
        bar.pack(fill="x", pady=10)
        self.load_btn = self.app.action_button(bar, "Carregar base", self.load, accent=True)
        self.load_btn.pack(side="left")
        self.info = ttk.Label(bar, text="", style="Muted.TLabel")
        self.info.pack(side="left", padx=14)

        self.results = ttk.Frame(self.body)
        self.results.pack(fill="both", expand=True)
        self._shown_ws = None
        self._sync()

    def _sync(self):
        locked = self._profile_split()
        for w in (self.seed_w, self.dedup_w, self.bal_w, self.sel_w, self.val_w):
            w.state(["disabled"] if locked else ["!disabled"])
        self.pc_w.state(["disabled"] if locked or not self.balanced.get() else ["!disabled"])
        if locked:
            self.lock_msg.show(f"A divisão vem do perfil “{self.s.profile.name}” (split.csv). Semente, frações e "
                               "subconjunto ficam travados para evitar vazamento. Descarregue o perfil na aba "
                               "Seleção de θ para mudar.", "aviso")
        else:
            self.lock_msg.hide()

    def _profile_split(self) -> bool:
        ws = self.s.ws
        return bool(self.s.profile is not None and ws is not None and ws.base_info.get("divisao_do_perfil"))

    def choose_folder(self):
        start = self.path.get() or str(self.s.workdir / "data")
        if not Path(start).exists():
            start = str(self.s.workdir)
        d = filedialog.askdirectory(parent=self, initialdir=start, title="Pasta da base (uma subpasta por classe)",
                                    mustexist=True)
        if d:
            self.path.set(d)

    def load(self):
        path = self.path.get().strip()
        if not path or not Path(path).expanduser().is_dir():
            messagebox.showwarning("Pasta", "Escolha uma pasta existente.", parent=self)
            return
        try:
            w, h = get_num(self.w, int, "largura"), get_num(self.h, int, "altura")
            seed, per = get_num(self.seed, int, "semente"), get_num(self.per_class, int, "imagens por classe")
            sel, val = get_num(self.sel, float, "seleção"), get_num(self.val, float, "validação")
        except ValueError as exc:
            messagebox.showwarning("Opções", str(exc), parent=self)
            return
        cfg = self.s.config
        cfg.setdefault("imagem", {})["tamanho"] = [w, h]
        cfg.setdefault("base", {}).update({"semente": seed, "deduplicacao": bool(self.dedup.get()),
                                           "subconjunto_balanceado": per if self.balanced.get() else None,
                                           "ultimo_caminho": path})
        cfg.setdefault("divisao", {}).update({"selecao": sel, "selecao_valid": val})
        split_df = self.s.profile.split if self._profile_split() else None
        cache = self.s.cache_dir

        def work(progress):
            scanned = ds.scan_folder(path)
            ws = Workspace.create(path, cfg, split_df=split_df, cache_dir=cache, progress=progress)
            return scanned, ws

        def done(res):
            self.s.scanned, self.s.ws = res
            self.s.reset_downstream("base")
            self.s.configured = False
            self.show_results()

        self.app.run_task("Carregar base", work, done)

    def refresh(self):
        self._sync()
        if self.s.ws is not self._shown_ws:
            self.show_results()

    def show_results(self):
        ws = self.s.ws
        self._shown_ws = ws
        clear(self.results)
        if ws is None:
            self.info.configure(text="")
            return
        self._sync()
        info = ws.base_info
        self.info.configure(text=f"{len(ws.data)} imagens em uso · {len(ws.classes)} classes · "
                                 f"{'colorida' if ws.color else 'tons de cinza'} · hash "
                                 f"{info['hash_lista_arquivos'][:12]}…")
        top = ttk.Frame(self.results)
        top.pack(fill="x", pady=(4, 0))
        left = self.section("Classes", top, side="left", anchor="n")
        left.pack_configure(fill="y", padx=(0, 10))
        counts = ds.class_counts(self.s.scanned) if self.s.scanned is not None else ws.data["label"].value_counts()
        used = ws.data["label"].value_counts()
        t = DataTable(left, height=min(8, len(counts) + 1))
        t.pack(fill="both")
        t.set(pd.DataFrame({"classe": counts.index, "na base": counts.values,
                            "em uso": [int(used.get(c, 0)) for c in counts.index]}))
        right = self.section("Divisão seleção / teste", top, side="left", anchor="n")
        right.pack_configure(fill="both", expand=True)
        split = ws.split_summary()
        t2 = DataTable(right, height=min(8, len(split) + 1))
        t2.pack(fill="both")
        t2.set(split.rename_axis("classe"), index=True)
        dup = ws.data.groupby("grupo").size()
        ttk.Label(right, text=f"{int((dup > 1).sum())} grupos de quase-duplicatas, mantidos do mesmo lado da divisão. "
                              "O teste nunca participa da escolha de θ nem da normalização.",
                  style="Muted.TLabel").pack(anchor="w", pady=(6, 0))

        thumbs = self.section("Miniaturas")
        for c, cls in enumerate(ws.classes):
            col = ttk.Frame(thumbs)
            col.grid(row=0, column=c, padx=8, sticky="n")
            ttk.Label(col, text=cls, style="Section.TLabel").pack(anchor="w")
            for i in np.flatnonzero(ws.data["label"].to_numpy() == cls)[:3]:
                ImageCard(col, thumbnail_pil(str(ws.path(i)), 140), ws.data["rel_path"].iloc[i].split("/")[-1],
                          size=140).pack(pady=3)
