"""Base das abas."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .widgets import ScrollableFrame


class Tab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, style="Page.TFrame")
        self.app = app
        self.s = app.state
        self.scroll = ScrollableFrame(self)
        self.scroll.pack(fill="both", expand=True)
        self.body = self.scroll.inner
        self.build()

    def build(self) -> None:  # pragma: no cover - sobrescrito
        pass

    def refresh(self) -> None:
        pass

    def header(self, title: str, subtitle: str = "") -> None:
        ttk.Label(self.body, text=title, style="Title.TLabel").pack(anchor="w")
        if subtitle:
            ttk.Label(self.body, text=subtitle, style="Muted.TLabel", wraplength=1100, justify="left").pack(
                anchor="w", pady=(2, 10))

    def section(self, text: str, parent=None, **pack) -> ttk.LabelFrame:
        lf = ttk.LabelFrame(parent or self.body, text=f" {text} ", padding=(12, 8))
        lf.pack(fill="x", pady=(8, 4), **pack)
        return lf


def spin(parent, frm, to, var, inc=1.0, width=8, fmt=None):
    kw = {"format": fmt} if fmt else {}
    return ttk.Spinbox(parent, from_=frm, to=to, increment=inc, textvariable=var, width=width, **kw)


def get_num(var: tk.Variable, cast=float, name: str = "valor"):
    try:
        return cast(float(str(var.get()).replace(",", ".")))
    except (ValueError, tk.TclError):
        raise ValueError(f"{name}: número inválido ({var.get()!r})") from None
