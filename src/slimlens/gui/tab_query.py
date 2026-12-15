"""Aba 5: consultas k-NN e por abrangência no índice ativo."""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

from ..enhance import build_enhancers, enhance, theta_label
from .tab_common import Tab, get_num, spin
from .widgets import ERR_FG, OK_FG, ImageCard, clear, thumbnail_pil

ALL = "(todas)"
UNKNOWN = "(desconhecida)"


class QueryTab(Tab):
    def build(self):
        self.header("Consulta", "Escolha uma imagem do conjunto de teste ou um arquivo do computador e consulte o "
                                "índice ativo. A imagem passa pelo mesmo pré-processamento, realce e normalização.")
        cols = ttk.Frame(self.body)
        cols.pack(fill="both", expand=True)
        left = ttk.Frame(cols, width=400)
        left.pack(side="left", fill="y", anchor="n")
        self.right = ttk.Frame(cols)
        self.right.pack(side="left", fill="both", expand=True, padx=(18, 0))

        f = self.section("Índice", left)
        self.index_var = tk.StringVar()
        self.index_combo = ttk.Combobox(f, textvariable=self.index_var, state="readonly", width=48)
        self.index_combo.pack(fill="x")
        self.index_combo.bind("<<ComboboxSelected>>", lambda e: self._on_index())

        f = self.section("Imagem de consulta", left)
        self.source = tk.StringVar(value="teste")
        ttk.Radiobutton(f, text="Do conjunto de teste", value="teste", variable=self.source,
                        command=self._sync_source).pack(anchor="w")
        self.test_box = ttk.Frame(f, padding=(18, 2, 0, 6))
        self.test_box.pack(fill="x")
        row = ttk.Frame(self.test_box)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text="Classe", width=8).pack(side="left")
        self.cls_var = tk.StringVar(value=ALL)
        self.cls_combo = ttk.Combobox(row, textvariable=self.cls_var, state="readonly", width=24)
        self.cls_combo.pack(side="left")
        self.cls_combo.bind("<<ComboboxSelected>>", lambda e: self._fill_files())
        ttk.Button(row, text="Sortear", command=self._random).pack(side="left", padx=6)
        row = ttk.Frame(self.test_box)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text="Arquivo", width=8).pack(side="left")
        self.file_var = tk.StringVar()
        self.file_combo = ttk.Combobox(row, textvariable=self.file_var, state="readonly", width=34)
        self.file_combo.pack(side="left")

        ttk.Radiobutton(f, text="Arquivo do computador", value="arquivo", variable=self.source,
                        command=self._sync_source).pack(anchor="w")
        self.file_box = ttk.Frame(f, padding=(18, 2, 0, 0))
        self.file_box.pack(fill="x")
        row = ttk.Frame(self.file_box)
        row.pack(fill="x", pady=2)
        self.ext_path = tk.StringVar()
        ttk.Entry(row, textvariable=self.ext_path, state="readonly", width=28).pack(side="left")
        self.pick_btn = ttk.Button(row, text="Escolher imagem…", command=self._choose_file)
        self.pick_btn.pack(side="left", padx=6)
        row = ttk.Frame(self.file_box)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text="Classe conhecida").pack(side="left")
        self.known_var = tk.StringVar(value=UNKNOWN)
        self.known_combo = ttk.Combobox(row, textvariable=self.known_var, state="readonly", width=20)
        self.known_combo.pack(side="left", padx=6)

        f = self.section("Tipo de consulta", left)
        self.kind = tk.StringVar(value="knn")
        self.k = tk.StringVar(value="10")
        self.rmode = tk.StringVar(value="percentil")
        self.pct = tk.StringVar(value="5")
        self.radius = tk.StringVar(value="")
        row = ttk.Frame(f)
        row.pack(fill="x", pady=2)
        ttk.Radiobutton(row, text="k-NN", value="knn", variable=self.kind, command=self._sync_kind).pack(side="left")
        ttk.Label(row, text="   k").pack(side="left")
        self.k_w = spin(row, 1, 200, self.k, 1, 5)
        self.k_w.pack(side="left", padx=6)
        row = ttk.Frame(f)
        row.pack(fill="x", pady=2)
        ttk.Radiobutton(row, text="Range", value="range", variable=self.kind, command=self._sync_kind).pack(side="left")
        self.range_box = ttk.Frame(f, padding=(18, 0, 0, 0))
        self.range_box.pack(fill="x")
        row = ttk.Frame(self.range_box)
        row.pack(fill="x", pady=2)
        ttk.Radiobutton(row, text="percentil das distâncias do índice (%)", value="percentil", variable=self.rmode,
                        command=self._sync_kind).pack(side="left")
        self.pct_w = spin(row, 0.1, 50, self.pct, 0.5, 6)
        self.pct_w.pack(side="left", padx=6)
        row = ttk.Frame(self.range_box)
        row.pack(fill="x", pady=2)
        ttk.Radiobutton(row, text="raio absoluto", value="absoluto", variable=self.rmode,
                        command=self._sync_kind).pack(side="left")
        self.rad_w = ttk.Entry(row, textvariable=self.radius, width=10)
        self.rad_w.pack(side="left", padx=6)
        self.enh_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(left, text="Mostrar a versão realçada dos resultados", variable=self.enh_var,
                        command=self._render).pack(anchor="w", pady=(8, 0))
        self.query_btn = self.app.action_button(left, "Consultar", self.query, accent=True)
        self.query_btn.pack(anchor="w", pady=10)
        self._last = None
        self._keys = {}
        self._sync_source()
        self._sync_kind()

    # -- controles -----------------------------------------------------------
    def _bundle(self):
        key = self._keys.get(self.index_var.get())
        return self.s.bundles.get(key) if key else None

    def refresh(self):
        s = self.s
        if not s.bundles:
            return
        self._keys = {f"{b.condition.label} · {k[1]} · protocolo {k[2]}": k for k, b in s.bundles.items()}
        self.index_combo["values"] = list(self._keys)
        want = next((lab for lab, k in self._keys.items() if k == s.active_bundle), None)
        if self.index_var.get() not in self._keys or (want and self._keys.get(self.index_var.get()) != s.active_bundle):
            self.index_var.set(want or next(iter(self._keys)))
        ws = s.ws
        self.cls_combo["values"] = [ALL] + ws.classes
        self.known_combo["values"] = [UNKNOWN] + ws.classes
        if not self.file_combo["values"]:
            self._fill_files()
        self._on_index(notify=False)
        if self._last is not None and self._last["key"] not in s.bundles.keys():
            self._last = None
            clear(self.right)

    def _on_index(self, notify=True):
        key = self._keys.get(self.index_var.get())
        b = self.s.bundles.get(key)
        if b is not None and not self.radius.get():
            self.radius.set(f"{b.radius_for_percentile(5):.4f}")
        if notify and key and key != self.s.active_bundle:
            self.s.active_bundle = key

    def _test_ids(self):
        ws = self.s.ws
        test = ws.indices("teste")
        c = self.cls_var.get()
        return test if c in ("", ALL) else test[ws.y[test] == ws.class_index[c]]

    def _fill_files(self):
        ws = self.s.ws
        ids = self._test_ids()
        names = [ws.data["rel_path"].iloc[i] for i in ids]
        self._file_ids = dict(zip(names, ids))
        self.file_combo["values"] = names
        if self.file_var.get() not in self._file_ids:
            self.file_var.set(names[0] if names else "")

    def _random(self):
        self._fill_files()
        names = list(self._file_ids)
        if names:
            self.file_var.set(names[np.random.default_rng().integers(len(names))])

    def _choose_file(self):
        f = filedialog.askopenfilename(parent=self, title="Imagem de consulta", filetypes=[
            ("Imagens", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.PNG *.JPG *.JPEG"), ("Todos os arquivos", "*")])
        if f:
            self.ext_path.set(f)

    def _sync_source(self):
        test = self.source.get() == "teste"
        for w in (self.cls_combo, self.file_combo):
            w.state(["!disabled", "readonly"] if test else ["disabled"])
        self.known_combo.state(["disabled"] if test else ["!disabled", "readonly"])
        self.pick_btn.state(["disabled"] if test else ["!disabled"])

    def _sync_kind(self):
        knn = self.kind.get() == "knn"
        self.k_w.state(["!disabled"] if knn else ["disabled"])
        pct = self.rmode.get() == "percentil"
        self.pct_w.state(["disabled"] if knn or not pct else ["!disabled"])
        self.rad_w.state(["disabled"] if knn or pct else ["!disabled"])

    # -- consulta -------------------------------------------------------------
    def query(self):
        s, ws = self.s, self.s.ws
        key = self._keys.get(self.index_var.get())
        b = s.bundles.get(key) if key else None
        if b is None:
            return
        try:
            if self.source.get() == "teste":
                if self.file_var.get() not in getattr(self, "_file_ids", {}):
                    self._fill_files()
                q_id = int(self._file_ids[self.file_var.get()])
                q_label, q_img, q_name = int(ws.y[q_id]), ws.image(q_id), self.file_var.get()
            else:
                path = self.ext_path.get()
                if not path:
                    messagebox.showwarning("Consulta", "Escolha uma imagem.", parent=self)
                    return
                q_id, q_name = None, Path(path).name
                q_img = ws.prepare_external(Path(path).read_bytes())
                known = self.known_var.get()
                q_label = None if known == UNKNOWN else ws.class_index[known]
            kind = self.kind.get()
            k = get_num(self.k, int, "k")
            if kind == "range":
                radius = (b.radius_for_percentile(get_num(self.pct, float, "percentil"))
                          if self.rmode.get() == "percentil" else get_num(self.radius, float, "raio"))
        except (ValueError, KeyError) as exc:
            messagebox.showwarning("Consulta", str(exc), parent=self)
            return
        exclude = q_id if (b.protocol == "B" and q_id is not None) else None

        def work(progress):
            progress(0.2, "Extraindo características")
            raw = ws.features_of(q_img, b.condition.method, b.condition.params, [b.extractor])[b.extractor]
            qv = b.transform(raw)[0]
            progress(0.6, "Consultando a Slim-Tree")
            b.index.reset_stats()
            t0 = time.perf_counter()
            if kind == "knn":
                ids, dists = b.index.knn(qv, k + (1 if exclude is not None else 0))
            else:
                ids, dists = b.index.range(qv, radius)
            secs = time.perf_counter() - t0
            stats = b.index.stats()
            if exclude is not None:
                keep = ids != exclude
                ids, dists = ids[keep], dists[keep]
                if kind == "knn":
                    ids, dists = ids[:k], dists[:k]
            return {"ids": ids, "dists": dists, "secs": secs, "stats": stats, "q_label": q_label, "q_img": q_img,
                    "q_name": q_name, "kind": kind, "key": key,
                    "bundle": b, "radius": radius if kind == "range" else None}

        def done(res):
            self._last = res
            self._render()

        self.app.run_task("Consulta", work, done)

    def _render(self):
        clear(self.right)
        r = self._last
        if r is None:
            return
        ws, b = self.s.ws, r["bundle"]
        ids, dists = r["ids"], r["dists"]
        top = ttk.Frame(self.right)
        top.pack(fill="x")
        qcol = ttk.Frame(top)
        qcol.pack(side="left", anchor="n")
        ImageCard(qcol, r["q_img"], f"Consulta: {r['q_name']}", size=170).pack()
        if self.enh_var.get():
            q_enh = enhance(r["q_img"], b.condition.method, b.condition.params, luminance=ws.luminance,
                            enhancers=build_enhancers(self.s.config))
            ImageCard(qcol, q_enh, f"Realçada · {theta_label(b.condition.method, b.condition.params)}",
                      size=170).pack(pady=(6, 0))
        mets = ttk.Frame(top)
        mets.pack(side="left", anchor="n", padx=16)
        n = len(ids)
        vals = []
        if r["q_label"] is not None and n:
            rel = ws.y[ids] == r["q_label"]
            vals.append((f"P@{n}" if r["kind"] == "knn" else "Precisão", f"{rel.mean():.3f}"))
        vals += [("Resultados", n), ("Cálculos de distância", f"{r['stats']['distance_count']}  (sequencial: "
                                                              f"{len(b.index_ids)})"),
                 ("Leituras de página", r["stats"]["disk_reads"]), ("Tempo", f"{r['secs'] * 1000:.2f} ms")]
        if r["radius"] is not None:
            vals.append(("Raio", f"{r['radius']:.4f}"))
        for i, (name, v) in enumerate(vals):
            c = ttk.Frame(mets, style="Card.TFrame", padding=(14, 8))
            c.grid(row=i // 3, column=i % 3, padx=(0, 8), pady=(0, 8), sticky="w")
            ttk.Label(c, text=name, style="MetricName.TLabel").pack(anchor="w")
            ttk.Label(c, text=str(v), style="Metric.TLabel").pack(anchor="w")
        ttk.Label(mets, text=f"{b.condition.label} · {b.extractor} · protocolo {b.protocol}",
                  style="Muted.TLabel").grid(row=3, column=0, columnspan=3, sticky="w")
        if n == 0:
            ttk.Label(self.right, text="Nenhum resultado dentro do raio.", style="Muted.TLabel").pack(anchor="w", pady=12)
            return
        grid = ttk.Frame(self.right)
        grid.pack(fill="x", pady=(14, 0))
        ncol = 5
        for j, (i, d) in enumerate(zip(ids, dists)):
            i = int(i)
            cls = ws.data["label"].iloc[i]
            border = None
            mark = ""
            if r["q_label"] is not None:
                ok = ws.y[i] == r["q_label"]
                border, mark = (OK_FG, "✓ ") if ok else (ERR_FG, "✗ ")
            img = ws.enhanced(i, b.condition.method, b.condition.params) if self.enh_var.get() else \
                thumbnail_pil(str(ws.path(i)), 150)
            ImageCard(grid, img, f"{j + 1}. {mark}{cls}\nd = {d:.4f}", size=140, border=border).grid(
                row=j // ncol, column=j % ncol, padx=4, pady=4, sticky="n")
