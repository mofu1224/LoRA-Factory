"""Qt worker objects that keep blocking pipeline calls off the GUI thread."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from PySide6.QtCore import QObject, Signal, Slot

from lora_factory.config.models import ProjectConfig, QuickStartRequest
from lora_factory.core.cancellation import CancelledError
from lora_factory.core.exceptions import PipelineError
from lora_factory.gui.contracts import ApplicationController, as_mapping


class PipelineWorker(QObject):
    """Invoke one blocking application pipeline operation inside a QThread."""

    event_received = Signal(object)
    completed = Signal(object)
    failed = Signal(str, bool)
    finished = Signal()

    def __init__(
        self,
        controller: ApplicationController,
        mode: Literal["run", "resume", "quick_start"],
        *,
        config: ProjectConfig | None = None,
        project_id: str = "",
        quick_start: QuickStartRequest | None = None,
    ) -> None:
        super().__init__()
        self._controller = controller
        self._mode = mode
        self._config = config
        self._project_id = project_id
        self._quick_start = quick_start

    @Slot()
    def run(self) -> None:
        try:
            if self._mode == "quick_start":
                method = getattr(self._controller, "quick_start", None)
                if self._quick_start is None or not callable(method):
                    raise RuntimeError("Quick Start is not available in this application build")
                result = method(self._quick_start, self._emit_event)
            elif self._mode == "run":
                if self._config is None:
                    raise RuntimeError("Pipeline worker was started without a project config")
                result = self._controller.run_pipeline(self._config, self._emit_event)
            else:
                if not self._project_id:
                    raise RuntimeError("Resume worker was started without a project id")
                result = self._controller.resume_project(self._project_id, self._emit_event)
            self.completed.emit(as_mapping(result))
        except Exception as error:
            recoverable = isinstance(error, CancelledError) or (
                isinstance(error, PipelineError) and error.recoverable
            )
            self.failed.emit(f"{type(error).__name__}: {error}", recoverable)
        finally:
            self.finished.emit()

    def _emit_event(self, value: dict[str, Any]) -> None:
        self.event_received.emit(value)


class ApplicationActionWorker(QObject):
    """Run a potentially slow application-service action outside the Qt main thread."""

    completed = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, action: Callable[[], object]) -> None:
        super().__init__()
        self._action = action

    @Slot()
    def run(self) -> None:
        try:
            self.completed.emit(self._action())
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")
        finally:
            self.finished.emit()
