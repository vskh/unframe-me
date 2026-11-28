"""Serial background job queues.

Jobs run on plain Python threads and report back through a queued Qt signal, so no
QObject is ever created or destroyed off the GUI thread.
"""

import os
import threading
from collections import deque

from PySide6.QtCore import QObject, Qt, Signal, Slot


class Queue(QObject):
    completed = Signal(object, object, str)
    progress = Signal(str)
    idle = Signal()
    _finished = Signal(object, object, str)

    def __init__(self, parent=None, niceness=0):
        super().__init__(parent)
        self.niceness = niceness
        self.pending = deque()
        self.active = None
        self._finished.connect(self._done, Qt.ConnectionType.QueuedConnection)

    def submit(self, token, operation, urgent=False):
        if urgent:
            self.pending.appendleft((token, operation))
        else:
            self.pending.append((token, operation))
        self._next()

    def cancel(self, matches=None, *, active=True):
        if matches is None:
            self.pending.clear()
        else:
            self.pending = deque(job for job in self.pending if not matches(job[0]))
        if active and self.active and (matches is None or matches(self.active[0])):
            self.active[1].set()

    def _next(self):
        if self.active:
            return
        if not self.pending:
            self.idle.emit()
            return
        token, operation = self.pending.popleft()
        cancelled = threading.Event()
        self.active = token, cancelled
        threading.Thread(
            target=self._run,
            args=(token, operation, cancelled),
            name=f"unframe-me-{token[0] if isinstance(token, tuple) else 'job'}",
            daemon=True,
        ).start()

    def _run(self, token, operation, cancelled):
        if self.niceness and hasattr(os, "setpriority"):
            try:
                # Linux applies this per thread; compute threads spawned later inherit it.
                thread = threading.get_native_id()
                current = os.getpriority(os.PRIO_PROCESS, thread)
                os.setpriority(os.PRIO_PROCESS, thread, max(current, self.niceness))
            except OSError:
                pass
        try:
            if cancelled.is_set():
                raise InterruptedError("Cancelled")
            result = operation(self.progress.emit, cancelled.is_set)
            outcome = token, result, ""
        except InterruptedError:
            outcome = token, None, "Cancelled"
        except Exception as error:
            outcome = token, None, str(error)
        self._finished.emit(*outcome)

    @Slot(object, object, str)
    def _done(self, token, result, error):
        self.active = None
        self.completed.emit(token, result, error)
        self._next()

    @property
    def busy(self):
        return self.active is not None
