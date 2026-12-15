"""Fluxo completo da interface Tkinter, sem interação: base → métodos → seleção → índice → consulta → benchmark.

Precisa de um display (X11/Wayland); sem display o teste é pulado.
"""

import os
import time

import pytest

tk = pytest.importorskip("tkinter")
if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    pytest.skip("sem display para o Tk", allow_module_level=True)


@pytest.fixture
def gui(tmp_path, monkeypatch):
    from tkinter import messagebox

    from slimlens.gui.app import SlimLensApp

    log = []
    for name in ("showinfo", "showwarning", "showerror"):
        monkeypatch.setattr(messagebox, name, lambda title, msg, name=name, **k: log.append((name, title, msg)))
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: True)
    try:
        root = tk.Tk(className="SlimLens")
    except tk.TclError as exc:  # display inacessível
        pytest.skip(f"Tk indisponível: {exc}")
    root.withdraw()
    app = SlimLensApp(root, tmp_path)
    yield app, log
    root.destroy()


def _wait(app, log, timeout=300):
    t0 = time.time()
    while app.runner.busy:
        app.root.update()
        time.sleep(0.01)
        assert time.time() - t0 < timeout, "tarefa não terminou"
    for _ in range(3):
        app.root.update()
    errors = [m for m in log if m[0] == "showerror"]
    assert not errors, errors


def _states(app):
    return [app.nb.tab(i, "state") for i in range(app.nb.index("end"))]


def test_full_flow(gui, synth_base):
    app, log = gui
    T, s = app.tabs, app.state
    assert _states(app) == ["normal"] + ["disabled"] * 5

    T["base"].path.set(str(synth_base))
    T["base"].w.set("64")
    T["base"].h.set("64")
    T["base"].balanced.set(False)
    T["base"].load()
    assert app.runner.busy
    # um segundo processo é recusado enquanto o primeiro roda
    assert app.run_task("outro", lambda progress: None) is False
    assert log.pop()[1] == "Processo em andamento"
    _wait(app, log)
    assert s.ws is not None and _states(app)[2:] == ["disabled"] * 4

    T["metodos"].clips.set("1 3")
    T["metodos"].grids.set("4 8")
    T["metodos"].gammas.set("0.5 1.4")
    T["metodos"].apply()
    app.root.update()
    assert s.configured and _states(app)[4] == "disabled"  # consulta só depois de um índice

    app.nb.select(2)
    app.root.update()
    T["selecao"].run_selection()
    _wait(app, log)
    T["selecao"].confirm()
    assert set(s.confirmed) == set(s.extractors)

    app.nb.select(3)
    app.root.update()
    T["indexacao"].build_index()
    _wait(app, log)
    assert s.bundles and _states(app) == ["normal"] * 6

    app.nb.select(4)
    app.root.update()
    T["consulta"].query()
    _wait(app, log)
    assert len(T["consulta"]._last["ids"]) == 10

    app.nb.select(5)
    app.root.update()
    for c, v in T["benchmark"].cond_vars.items():
        v.set(c in ("C0", "C3"))
    for e, v in T["benchmark"].ext_vars.items():
        v.set(e == "haralick")
    T["benchmark"].do_range.set(False)
    T["benchmark"].run()
    _wait(app, log)
    macro = s.bench.summary[s.bench.summary["classe"] == "macro"]
    assert set(macro["condicao"]) == {"C0", "C3"}
    assert (macro["exato_frac"] == 1).all()
    assert (s.bench.run_dir / "benchmark" / "summary.csv").exists()
