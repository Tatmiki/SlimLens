"""Execução de processos longos numa thread, sem travar a interface.

Só um processo roda por vez. A thread de trabalho nunca toca no Tk: ela
publica progresso e resultado numa fila, que a thread principal lê com
``after``.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from typing import Any, Callable

ProgressFn = Callable[[float, str], None]


class TaskRunner:
    POLL_MS = 80

    def __init__(self, root, on_change: Callable[["TaskRunner"], None]):
        self.root = root
        self.on_change = on_change
        self.busy = False
        self.name = ""
        self.fraction = 0.0
        self.message = ""
        self.started = 0.0
        self._q: queue.Queue = queue.Queue()
        self._on_done: Callable[[Any], None] | None = None
        self._on_error: Callable[[BaseException, str], None] | None = None

    @property
    def elapsed(self) -> float:
        return time.time() - self.started if self.busy else 0.0

    def start(self, name: str, fn: Callable[[ProgressFn], Any], on_done: Callable[[Any], None] | None = None,
              on_error: Callable[[BaseException, str], None] | None = None) -> bool:
        """Roda ``fn(progress)`` numa thread. Devolve False se já houver um processo rodando."""
        if self.busy:
            return False
        self.busy, self.name, self.fraction, self.message = True, name, 0.0, "iniciando"
        self.started = time.time()
        self._on_done, self._on_error = on_done, on_error

        def progress(f: float, msg: str) -> None:
            self._q.put(("progress", float(f), str(msg)))

        def work() -> None:
            try:
                self._q.put(("done", fn(progress)))
            except BaseException as exc:  # noqa: BLE001 - repassado à interface
                self._q.put(("error", exc, traceback.format_exc()))

        threading.Thread(target=work, name=f"slimlens-{name}", daemon=True).start()
        self.on_change(self)
        self.root.after(self.POLL_MS, self._poll)
        return True

    def _poll(self) -> None:
        finished = None
        try:
            while True:
                item = self._q.get_nowait()
                if item[0] == "progress":
                    self.fraction = min(max(item[1], 0.0), 1.0)
                    self.message = item[2]
                else:
                    finished = item
        except queue.Empty:
            pass
        if finished is None:
            self.on_change(self)
            self.root.after(self.POLL_MS, self._poll)
            return
        self.busy = False
        on_done, on_error = self._on_done, self._on_error
        self._on_done = self._on_error = None
        self.on_change(self)
        if finished[0] == "done":
            if on_done:
                on_done(finished[1])
        elif on_error:
            on_error(finished[1], finished[2])
