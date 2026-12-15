"""Janela principal do SlimLens (Tkinter).

Abas liberadas em sequência: uma aba só pode ser aberta quando a etapa
anterior está pronta. Processos longos rodam numa thread (ver tasks.py);
enquanto um roda, a barra de status no rodapé mostra o andamento e os botões
que iniciam outros processos ficam desabilitados. Trocar de aba não
interrompe o processo.
"""

from __future__ import annotations

import tkinter as tk
import tkinter.font as tkfont
import traceback
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from .state import AppState
from .tasks import TaskRunner
from .widgets import ACCENT, ACCENT_DARK, BG, BORDER, MUTED, SURFACE, TEXT

_HERE = Path(__file__).resolve()


def find_assets() -> Path | None:
    for d in (Path.cwd() / "assets", _HERE.parents[3] / "assets", _HERE.parents[1] / "assets"):
        if (d / "logo.png").exists():
            return d
    return None


TABS = [
    ("base", "1  Base"),
    ("metodos", "2  Métodos"),
    ("selecao", "3  Seleção de θ"),
    ("indexacao", "4  Indexação"),
    ("consulta", "5  Consulta"),
    ("benchmark", "6  Benchmark"),
]
LOCK_HINT = {
    "metodos": "carregue uma base",
    "selecao": "aplique a configuração em Métodos",
    "indexacao": "aplique a configuração em Métodos",
    "consulta": "construa um índice em Indexação",
    "benchmark": "aplique a configuração em Métodos",
}


def setup_style(root: tk.Tk) -> None:
    style = ttk.Style(root)
    style.theme_use("clam")
    root.configure(bg=BG)
    base_font = ("Noto Sans", 10)
    # fontes nomeadas (e não option_add("*Font")), que sobrescreveria a fonte dos estilos ttk
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkCaptionFont"):
        tkfont.nametofont(name).configure(family="Noto Sans", size=10)
    root.option_add("*TCombobox*Listbox.font", base_font)
    style.configure(".", background=BG, foreground=TEXT, font=base_font, bordercolor=BORDER)
    style.configure("TFrame", background=BG)
    style.configure("Page.TFrame", background=BG)
    style.configure("Card.TFrame", background=SURFACE)
    style.configure("Header.TFrame", background=SURFACE)
    style.configure("Status.TFrame", background="#eef1f5")
    style.configure("TLabel", background=BG, foreground=TEXT)
    style.configure("Card.TLabel", background=SURFACE)
    style.configure("Title.TLabel", font=("Noto Sans", 15, "bold"), background=BG)
    style.configure("Section.TLabel", font=("Noto Sans", 11, "bold"), background=BG)
    style.configure("Muted.TLabel", foreground=MUTED, background=BG)
    style.configure("Caption.TLabel", foreground=MUTED, background=SURFACE, font=("Noto Sans", 8))
    style.configure("Metric.TLabel", font=("Noto Sans", 13, "bold"), background=SURFACE)
    style.configure("MetricName.TLabel", foreground=MUTED, background=SURFACE, font=("Noto Sans", 9))
    style.configure("Status.TLabel", background="#eef1f5", foreground=TEXT)
    style.configure("StatusMuted.TLabel", background="#eef1f5", foreground=MUTED)
    style.configure("StatusWarn.TLabel", background="#eef1f5", foreground="#9a6700")
    style.configure("TLabelframe", background=BG, bordercolor=BORDER, relief="solid", borderwidth=1)
    style.configure("TLabelframe.Label", background=BG, foreground=TEXT, font=("Noto Sans", 10, "bold"))
    style.configure("TCheckbutton", background=BG)
    style.configure("TRadiobutton", background=BG)
    style.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(12, 6, 12, 0))
    style.configure("TNotebook.Tab", padding=(16, 7), font=("Noto Sans", 10), background="#e4e8ee",
                    foreground=TEXT, bordercolor=BORDER)
    style.map("TNotebook.Tab",
              background=[("selected", SURFACE), ("disabled", "#eef0f3")],
              foreground=[("disabled", "#a7afba"), ("selected", TEXT)])
    style.configure("Inner.TNotebook", background=BG, tabmargins=(0, 4, 0, 0))
    style.configure("Inner.TNotebook.Tab", padding=(12, 5))
    style.configure("TButton", padding=(10, 5))
    style.configure("Accent.TButton", background=ACCENT, foreground="white", bordercolor=ACCENT_DARK,
                    font=("Noto Sans", 10, "bold"), padding=(14, 6))
    style.map("Accent.TButton",
              background=[("disabled", "#b9cde6"), ("pressed", ACCENT_DARK), ("active", "#3a8ce6")],
              foreground=[("disabled", "#f3f6fa")])
    style.configure("Treeview", rowheight=24, background=SURFACE, fieldbackground=SURFACE)
    style.configure("Treeview.Heading", font=("Noto Sans", 9, "bold"), background="#eef1f5")
    style.configure("Horizontal.TProgressbar", troughcolor="#dde3ea", background=ACCENT, bordercolor="#dde3ea",
                    lightcolor=ACCENT, darkcolor=ACCENT)


class StatusBar(ttk.Frame):
    """Rodapé: o que está rodando (com progresso) e o estado das etapas."""

    def __init__(self, parent):
        super().__init__(parent, style="Status.TFrame", padding=(12, 6))
        self.dot = tk.Canvas(self, width=12, height=12, highlightthickness=0, bg="#eef1f5")
        self._dot = self.dot.create_oval(2, 2, 11, 11, fill="#2e9e55", outline="")
        self.dot.pack(side="left", padx=(0, 8))
        self.text = ttk.Label(self, text="Pronto", style="Status.TLabel")
        self.text.pack(side="left")
        self.bar = ttk.Progressbar(self, length=220, mode="determinate", maximum=1.0)
        self.elapsed = ttk.Label(self, text="", style="StatusMuted.TLabel")
        self.lock = ttk.Label(self, text="·  outros processos bloqueados até terminar", style="StatusWarn.TLabel")
        self.steps = ttk.Label(self, text="", style="StatusMuted.TLabel")
        self.steps.pack(side="right")
        self._marks, self._hint, self._busy = "", "", False

    def running(self, name: str, fraction: float, message: str, elapsed: float) -> None:
        self.dot.itemconfigure(self._dot, fill="#e0a100")
        msg = message if len(message) <= 60 else message[:59] + "…"
        self.text.configure(text=f"Rodando: {name} — {msg}" if msg else f"Rodando: {name}")
        if not self._busy:
            self._busy = True
            self.bar.pack(side="left", padx=12)
            self.elapsed.pack(side="left")
            self.lock.pack(side="left", padx=(8, 0))
            self._show_steps()
        self.bar["value"] = fraction
        m, s = divmod(int(elapsed), 60)
        self.elapsed.configure(text=f"{100 * fraction:3.0f}%  ·  {m:02d}:{s:02d}")

    def idle(self, text: str = "Pronto") -> None:
        self.dot.itemconfigure(self._dot, fill="#2e9e55")
        self.text.configure(text=text)
        if self._busy:
            self._busy = False
            for w in (self.bar, self.elapsed, self.lock):
                w.pack_forget()
            self._show_steps()

    def set_steps(self, marks: str, hint: str = "") -> None:
        self._marks, self._hint = marks, hint
        self._show_steps()

    def _show_steps(self) -> None:
        # durante um processo o espaço vai para o progresso; a dica da próxima etapa volta depois
        hint = "" if self._busy or not self._hint else f"     próxima etapa: {self._hint}"
        self.steps.configure(text=self._marks + hint)


class SlimLensApp:
    def __init__(self, root: tk.Tk, workdir: Path | None = None):
        from .tab_base import BaseTab
        from .tab_benchmark import BenchmarkTab
        from .tab_index import IndexTab
        from .tab_methods import MethodsTab
        from .tab_query import QueryTab
        from .tab_selection import SelectionTab

        self.root = root
        self.state = AppState(workdir=workdir or Path.cwd())
        self.assets = find_assets()
        self._action_buttons: list[ttk.Button] = []
        root.title("SlimLens")
        root.geometry("1440x920")
        root.minsize(1100, 700)
        setup_style(root)
        self._set_icon()

        self._build_header()
        self.status = StatusBar(root)
        self.status.pack(side="bottom", fill="x")
        ttk.Separator(root).pack(side="bottom", fill="x")
        self.nb = ttk.Notebook(root)
        self.nb.pack(fill="both", expand=True)
        self.runner = TaskRunner(root, self._on_runner_change)

        classes = {"base": BaseTab, "metodos": MethodsTab, "selecao": SelectionTab, "indexacao": IndexTab,
                   "consulta": QueryTab, "benchmark": BenchmarkTab}
        self.tabs = {}
        for key, title in TABS:
            tab = classes[key](self.nb, self)
            self.nb.add(tab, text=title)
            self.tabs[key] = tab
        self.nb.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.notify()

    # -- aparência ---------------------------------------------------------
    def _set_icon(self):
        if self.assets and (self.assets / "icon.png").exists():
            self._icon = ImageTk.PhotoImage(Image.open(self.assets / "icon.png"))
            self.root.iconphoto(True, self._icon)

    def _build_header(self):
        head = ttk.Frame(self.root, style="Header.TFrame", padding=(16, 8))
        head.pack(side="top", fill="x")
        if self.assets:
            logo = Image.open(self.assets / "logo.png").convert("RGBA")
            bbox = logo.getbbox()
            if bbox:
                logo = logo.crop(bbox)
            h = 40
            logo = logo.resize((int(logo.width * h / logo.height), h), Image.Resampling.LANCZOS)
            self._logo = ImageTk.PhotoImage(logo)
            tk.Label(head, image=self._logo, bg=SURFACE).pack(side="left")
        else:
            ttk.Label(head, text="SlimLens", style="Title.TLabel").pack(side="left")
        ttk.Label(head, text="CBIR com seleção automática de realce e Slim-Tree", style="Card.TLabel",
                  foreground=MUTED).pack(side="left", padx=18, pady=(8, 0))
        ttk.Separator(self.root).pack(side="top", fill="x")

    # -- processos ---------------------------------------------------------
    def action_button(self, parent, text: str, command, accent: bool = False, **kw) -> ttk.Button:
        """Botão que inicia um processo: fica desabilitado enquanto outro processo roda."""
        b = ttk.Button(parent, text=text, command=command, style="Accent.TButton" if accent else "TButton", **kw)
        self._action_buttons.append(b)
        if self.runner.busy:
            b.state(["disabled"])
        return b

    def run_task(self, name: str, fn, on_done=None) -> bool:
        if self.runner.busy:
            messagebox.showwarning("Processo em andamento",
                                   f"Aguarde “{self.runner.name}” terminar antes de iniciar outro processo.",
                                   parent=self.root)
            return False

        def done(result):
            if on_done:
                try:
                    on_done(result)
                except Exception as exc:  # noqa: BLE001
                    self.show_error(name, exc, traceback.format_exc())
            self.notify()

        return self.runner.start(name, fn, done, lambda exc, tb: (self.show_error(name, exc, tb), self.notify()))

    def show_error(self, name: str, exc: BaseException, tb: str = "") -> None:
        print(tb)
        messagebox.showerror("Erro", f"{name} falhou:\n\n{exc}", parent=self.root)

    def _on_runner_change(self, runner: TaskRunner):
        if runner.busy:
            self.status.running(runner.name, runner.fraction, runner.message, runner.elapsed)
        else:
            self.status.idle("Pronto")
        self._action_buttons = [b for b in self._action_buttons if b.winfo_exists()]
        for b in self._action_buttons:
            if runner.busy:
                if not b.instate(["disabled"]):
                    b.state(["disabled"])
                    b._slimlens_auto = True
            elif getattr(b, "_slimlens_auto", False):
                b.state(["!disabled"])
                b._slimlens_auto = False

    # -- abas --------------------------------------------------------------
    def notify(self) -> None:
        """Recalcula as abas liberadas e atualiza a aba visível."""
        unlocked = self.state.unlocked()
        for i, (key, title) in enumerate(TABS):
            ok = unlocked[key]
            self.nb.tab(i, state="normal" if ok else "disabled")
        cur = self.current_key()
        if cur and not unlocked.get(cur, True):
            self.nb.select(0)
        s = self.state
        marks = [("Base", s.ws is not None), ("Métodos", s.configured), ("θ", bool(s.confirmed)),
                 (f"Índices ({len(s.bundles)})", bool(s.bundles)), ("Benchmark", s.bench is not None)]
        nxt = next((LOCK_HINT[k] for k, _ in TABS if not unlocked[k]), None)
        self.status.set_steps("   ".join(("✓ " if ok else "○ ") + n for n, ok in marks), nxt or "")
        if cur:
            self.tabs[cur].refresh()

    def current_key(self) -> str | None:
        try:
            idx = self.nb.index(self.nb.select())
        except tk.TclError:
            return None
        return TABS[idx][0]

    def _on_tab_changed(self, _):
        key = self.current_key()
        if key:
            self.tabs[key].refresh()

    def _on_close(self):
        if self.runner.busy and not messagebox.askyesno(
                "Sair", f"“{self.runner.name}” ainda está rodando. Sair mesmo assim?", parent=self.root):
            return
        self.root.destroy()


def run(workdir: Path | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")  # o pyplot fica em Agg; as figuras entram no Tk via FigureCanvasTkAgg
    root = tk.Tk(className="SlimLens")
    SlimLensApp(root, workdir)
    root.mainloop()
