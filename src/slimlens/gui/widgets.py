"""Widgets reutilizáveis: área rolável, tabela de DataFrame, imagens e figuras."""

from __future__ import annotations

import tkinter as tk
from functools import lru_cache
from tkinter import ttk

import numpy as np
import pandas as pd
from PIL import Image, ImageTk

# Paleta (texto e superfícies); as séries dos gráficos vêm de plots.py
BG = "#f6f7f9"
SURFACE = "#ffffff"
TEXT = "#0d1b2a"
MUTED = "#5f6b7a"
ACCENT = "#257de0"
ACCENT_DARK = "#1b64be"
BORDER = "#d9dee5"
OK_BG, WARN_BG, ERR_BG = "#e7f5ea", "#fff4dc", "#fde8e8"
OK_FG, WARN_FG, ERR_FG = "#1e6b33", "#7a5200", "#9b1c1c"
HIGHLIGHT = "#fff3cd"


class ScrollableFrame(ttk.Frame):
    """Frame com rolagem vertical; o conteúdo vai em ``self.inner``."""

    def __init__(self, parent, **kw):
        super().__init__(parent, **kw)
        self.canvas = tk.Canvas(self, highlightthickness=0, bg=BG, borderwidth=0)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.inner = ttk.Frame(self.canvas, style="Page.TFrame", padding=(18, 14))
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.canvas.pack(side="left", fill="both", expand=True)
        self.vsb.pack(side="right", fill="y")
        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)

    def _bind_wheel(self, _):
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)
        self.canvas.bind_all("<Button-4>", self._on_wheel)
        self.canvas.bind_all("<Button-5>", self._on_wheel)

    def _unbind_wheel(self, _):
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.unbind_all(seq)

    def _on_wheel(self, event):
        # Tabelas e listas rolam sozinhas
        if isinstance(event.widget, (ttk.Treeview, tk.Listbox, tk.Text)):
            return
        if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
            self.canvas.yview_scroll(-3, "units")
        else:
            self.canvas.yview_scroll(3, "units")

    def scroll_top(self):
        self.canvas.yview_moveto(0)


class DataTable(ttk.Frame):
    """Tabela (Treeview) preenchida a partir de um DataFrame."""

    def __init__(self, parent, height: int = 8, **kw):
        super().__init__(parent, **kw)
        self.tree = ttk.Treeview(self, show="headings", height=height)
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.tree.tag_configure("hl", background=HIGHLIGHT)
        self.tree.tag_configure("odd", background="#fafbfc")
        self.df: pd.DataFrame | None = None

    def set(self, df: pd.DataFrame, precision: int = 4, highlight=None, index: bool = False) -> None:
        if index:
            df = df.reset_index()
        self.df = df
        self.tree.delete(*self.tree.get_children())
        cols = [str(c) for c in df.columns]
        self.tree["columns"] = cols
        fmts = [_column_format(df.iloc[:, j], precision) for j in range(df.shape[1])]
        rows = [[_fmt(v, f) for v, f in zip(r, fmts)] for r in df.itertuples(index=False)]
        for j, c in enumerate(cols):
            width = max([len(c)] + [len(r[j]) for r in rows[:300]]) * 7 + 18
            numeric = pd.api.types.is_numeric_dtype(df.iloc[:, j])
            self.tree.heading(c, text=c, anchor="e" if numeric else "w")
            self.tree.column(c, width=min(max(width, 50), 320), anchor="e" if numeric else "w", stretch=False)
        hl = list(highlight) if highlight is not None else [False] * len(rows)
        for i, (r, h) in enumerate(zip(rows, hl)):
            self.tree.insert("", "end", iid=str(i), values=r, tags=("hl",) if h else (("odd",) if i % 2 else ()))

    def selected_index(self) -> int | None:
        sel = self.tree.selection()
        return int(sel[0]) if sel else None


def _column_format(col: pd.Series, precision: int) -> str:
    """Formato de uma coluna float: inteiros sem casas, valores pequenos (tempos) em notação compacta."""
    if not pd.api.types.is_float_dtype(col):
        return f".{precision}f"
    vals = col.to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) and np.all(vals == np.round(vals)):
        return "int"
    if len(vals) and 0 < np.abs(vals).max() < 0.01:
        return ".3g"
    return f".{precision}f"


def _fmt(v, fmt: str) -> str:
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "—"
        if np.isinf(v):
            return "∞"
        if fmt == "int" or abs(v) >= 1000:
            return f"{v:,.0f}".replace(",", "\u2009")
        return f"{v:{fmt}}"
    if isinstance(v, (bool, np.bool_)):
        return "sim" if v else "não"
    return str(v)


def to_pil(img: np.ndarray) -> Image.Image:
    """Imagem do pipeline (cinza ou BGR) para PIL."""
    if img.ndim == 2:
        return Image.fromarray(img)
    return Image.fromarray(np.ascontiguousarray(img[:, :, ::-1]))


def photo(img: np.ndarray | Image.Image, max_size: int = 160) -> ImageTk.PhotoImage:
    pil = img if isinstance(img, Image.Image) else to_pil(img)
    pil = pil.copy()
    pil.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(pil)


@lru_cache(maxsize=1024)
def thumbnail_pil(path: str, size: int = 160) -> Image.Image:
    from ..dataset import read_image

    pil = to_pil(read_image(path))
    pil.thumbnail((size, size), Image.Resampling.LANCZOS)
    return pil


class ImageCard(ttk.Frame):
    """Miniatura com legenda; a borda colorida marca acerto/erro."""

    def __init__(self, parent, img, caption: str = "", size: int = 150, border: str | None = None):
        super().__init__(parent, style="Card.TFrame", padding=4)
        self._photo = photo(img, size) if not isinstance(img, ImageTk.PhotoImage) else img
        holder = tk.Frame(self, bg=border or SURFACE, padx=3, pady=3)
        holder.pack()
        tk.Label(holder, image=self._photo, bg=SURFACE, borderwidth=0).pack()
        if caption:
            ttk.Label(self, text=caption, style="Caption.TLabel", wraplength=size + 10, justify="center").pack(
                pady=(3, 0))


class FigurePanel(ttk.Frame):
    """Mostra uma figura do matplotlib dentro do Tk."""

    def __init__(self, parent, fig, dpi: int = 90):
        super().__init__(parent, style="Card.TFrame", padding=4)
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        fig.set_dpi(dpi)
        self.canvas = FigureCanvasTkAgg(fig, master=self)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        plt.close(fig)  # o pyplot deixa de rastrear; a figura continua viva no canvas


class Message(tk.Label):
    """Caixa de mensagem colorida (ok / aviso / erro / info)."""

    COLORS = {"ok": (OK_BG, OK_FG), "aviso": (WARN_BG, WARN_FG), "erro": (ERR_BG, ERR_FG), "info": ("#eaf2fd", "#174a85")}

    def __init__(self, parent, **kw):
        super().__init__(parent, justify="left", anchor="w", padx=10, pady=7, wraplength=900, bg=BG, **kw)

    def show(self, text: str, kind: str = "info") -> None:
        bg, fg = self.COLORS[kind]
        self.configure(text=text, bg=bg, fg=fg)
        if not self.winfo_ismapped():
            self.pack(fill="x", pady=(8, 0))

    def hide(self) -> None:
        self.configure(text="")
        self.pack_forget()


def clear(frame) -> None:
    for w in frame.winfo_children():
        w.destroy()


def labeled(parent, text: str, widget_factory, row: int, col: int = 0, **grid):
    ttk.Label(parent, text=text).grid(row=row, column=col, sticky="w", padx=(0, 6), pady=3)
    w = widget_factory(parent)
    w.grid(row=row, column=col + 1, sticky="w", pady=3, **grid)
    return w
