"""Aba 4: construir Slim-Trees por condição × extrator."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import pandas as pd

from ..benchmark import build_bundle
from ..features import EXTRACTORS
from ..index import HAVE_SLIMTREE
from .tab_common import Tab
from .widgets import DataTable, Message


class IndexTab(Tab):
    def build(self):
        self.header("Indexação", "Constrói a Slim-Tree de uma condição de realce com um extrator. "
                                 "Protocolo A: árvore com a seleção e consultas do teste. Protocolo B: árvore com "
                                 "todas as imagens, e a própria consulta é removida da resposta.")
        f = self.section("Índice")
        g = ttk.Frame(f)
        g.pack(anchor="w")
        self.ext = tk.StringVar()
        self.cond = tk.StringVar()
        self.proto = tk.StringVar(value="A")
        self.storage = tk.StringVar(value="memory")
        self.page = tk.StringVar(value="auto")
        ttk.Label(g, text="Extrator").grid(row=0, column=0, sticky="w", pady=3)
        self.ext_combo = ttk.Combobox(g, textvariable=self.ext, state="readonly", width=22)
        self.ext_combo.grid(row=0, column=1, sticky="w", padx=8)
        self.ext_combo.bind("<<ComboboxSelected>>", lambda e: self._update_conditions())
        ttk.Label(g, text="Condição").grid(row=1, column=0, sticky="w", pady=3)
        self.cond_combo = ttk.Combobox(g, textvariable=self.cond, state="readonly", width=52)
        self.cond_combo.grid(row=1, column=1, sticky="w", padx=8)
        ttk.Label(g, text="Protocolo").grid(row=2, column=0, sticky="w", pady=3)
        pr = ttk.Frame(g)
        pr.grid(row=2, column=1, sticky="w", padx=8)
        ttk.Radiobutton(pr, text="A", value="A", variable=self.proto).pack(side="left")
        ttk.Radiobutton(pr, text="B", value="B", variable=self.proto).pack(side="left", padx=10)
        ttk.Label(g, text="Páginas").grid(row=3, column=0, sticky="w", pady=3)
        st = ttk.Frame(g)
        st.grid(row=3, column=1, sticky="w", padx=8)
        ttk.Radiobutton(st, text="Memória", value="memory", variable=self.storage).pack(side="left")
        ttk.Radiobutton(st, text="Disco (stPlainDiskPageManager)", value="disk", variable=self.storage).pack(
            side="left", padx=10)
        ttk.Label(g, text="Tamanho de página").grid(row=4, column=0, sticky="w", pady=3)
        ttk.Combobox(g, textvariable=self.page, values=["auto", "2048", "4096", "8192", "16384"], state="readonly",
                     width=8).grid(row=4, column=1, sticky="w", padx=8)
        holder = ttk.Frame(f)
        holder.pack(fill="x")
        self.hint = Message(holder)
        bar = ttk.Frame(self.body)
        bar.pack(fill="x", pady=10)
        self.build_btn = self.app.action_button(bar, "Construir índice", self.build_index, accent=True)
        self.build_btn.pack(side="left")

        self.metrics = ttk.Frame(self.body)
        self.metrics.pack(fill="x", pady=(4, 8))
        f = self.section("Índices construídos")
        self.table = DataTable(f, height=7)
        self.table.pack(fill="x")
        self.table.tree.bind("<<TreeviewSelect>>", self._on_select)
        ttk.Label(f, text="Selecione uma linha para torná-la o índice ativo (usado na aba Consulta).",
                  style="Muted.TLabel").pack(anchor="w", pady=(4, 0))
        self._conds = {}
        self._keys = []
        self._ext_labels = {}

    def refresh(self):
        s = self.s
        if s.ws is None:
            return
        labels = {EXTRACTORS[e].label: e for e in s.extractors}
        self._ext_labels = labels
        self.ext_combo["values"] = list(labels)
        if self.ext.get() not in labels:
            self.ext.set(next(iter(labels), ""))
        self._update_conditions()
        if not HAVE_SLIMTREE:
            self.hint.show("O módulo C++ _slimtree não está compilado. Rode `pip install -e .` na raiz do projeto.",
                           "erro")
            self.build_btn.state(["disabled"])
        self._show_table()

    def _update_conditions(self):
        e = self._ext_labels.get(self.ext.get())
        if not e:
            return
        conds = self.s.conditions_for(e)
        self._conds = {c.label: c for c in conds}
        self.cond_combo["values"] = list(self._conds)
        if self.cond.get() not in self._conds:
            self.cond.set(next(iter(self._conds), ""))
        missing = self.s.missing_theta(e)
        if missing and HAVE_SLIMTREE:
            self.hint.show(f"Sem θ confirmado para {', '.join(m.upper() for m in missing)} com {e}: C3/C5 ficam "
                           "indisponíveis até a seleção ser confirmada na aba Seleção de θ.", "info")
        elif HAVE_SLIMTREE:
            self.hint.hide()

    def build_index(self):
        s = self.s
        e = self._ext_labels.get(self.ext.get())
        cond = self._conds.get(self.cond.get())
        if not e or cond is None:
            return
        proto, storage = self.proto.get(), self.storage.get()
        ps = self.page.get()
        ps = ps if ps == "auto" else int(ps)
        ws = s.ws

        def work(progress):
            return build_bundle(ws, cond, e, protocol=proto, page_size=ps, storage=storage, progress=progress)

        def done(b):
            key = (cond.code, e, proto)
            old = s.bundles.get(key)
            if old is not None and old.index is not None:
                old.index.close()
            s.bundles[key] = b
            s.active_bundle = key

        self.app.run_task(f"Índice {cond.code} · {e} · {proto}", work, done)

    def _show_table(self):
        from .widgets import clear

        s = self.s
        clear(self.metrics)
        self._keys = list(s.bundles)
        rows = []
        for (code, ext, p), b in s.bundles.items():
            rows.append({"ativo": "●" if (code, ext, p) == s.active_bundle else "", "condição": b.condition.label,
                         "extrator": ext, "protocolo": p, "objetos": len(b.index_ids),
                         "altura": b.build.get("height"), "nós": b.build.get("nodes"),
                         "página (B)": b.build.get("page_size"), "páginas": b.build.get("storage"),
                         "ρ": b.rho, "construção (s)": b.build.get("build_wall_seconds", 0.0),
                         "distâncias na construção": b.build.get("build_distance_count")})
        self.table.set(pd.DataFrame(rows) if rows else pd.DataFrame(columns=["ativo", "condição"]), precision=3)
        b = s.bundles.get(s.active_bundle)
        if b is None:
            return
        for name, value in (("Tempo de construção", f"{b.build.get('build_wall_seconds', 0):.3f} s"),
                            ("Altura", b.build.get("height")), ("Nós", b.build.get("nodes")),
                            ("ρ (dim. intrínseca)", f"{b.rho:.3f}"), ("Objetos", len(b.index_ids)),
                            ("Busca sequencial", f"{len(b.index_ids)} distâncias")):
            c = ttk.Frame(self.metrics, style="Card.TFrame", padding=(14, 8))
            c.pack(side="left", padx=(0, 8))
            ttk.Label(c, text=name, style="MetricName.TLabel").pack(anchor="w")
            ttk.Label(c, text=str(value), style="Metric.TLabel").pack(anchor="w")
        ttk.Label(self.metrics, text=f"Ativo: {b.condition.label} · {b.extractor} · protocolo {b.protocol}",
                  style="Muted.TLabel").pack(side="left", padx=8)

    def _on_select(self, _):
        i = self.table.selected_index()
        if i is None or i >= len(self._keys):
            return
        if self.s.active_bundle != self._keys[i]:
            self.s.active_bundle = self._keys[i]
            self.app.notify()
