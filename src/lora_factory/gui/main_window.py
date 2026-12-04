"""Connected single-window PySide6 shell for LoRA Factory."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from lora_factory.config.models import ProjectConfig, QuickStartRequest
from lora_factory.gui.completion_view import CompletionView
from lora_factory.gui.contracts import ApplicationController, PipelineUpdate, as_mapping
from lora_factory.gui.dataset_review import DatasetReviewView
from lora_factory.gui.progress_view import ProgressView
from lora_factory.gui.project_editor import ProjectEditor
from lora_factory.gui.quick_start_view import QuickStartView
from lora_factory.gui.settings_view import SettingsView
from lora_factory.gui.setup_view import SetupView
from lora_factory.gui.theme import ThemeName, ThemeToggleButton, apply_theme, normalize_theme
from lora_factory.gui.workers import ApplicationActionWorker, PipelineWorker

_RUNNING_STATUSES = frozenset({"active", "running", "awaiting_review"})
_COMPLETED_STATUSES = frozenset({"completed", "ready"})
_FAILED_STATUSES = frozenset({"failed", "failed_recoverable", "failed_fatal", "cancelled"})


class MainWindow(QMainWindow):
    """Route GUI actions exclusively through an injected application controller.

    Layout: a top bar with the workflow steps (Setup → Project → Dataset →
    Training → Result), Settings, and the theme toggle; a project rail with
    status filters; and the page stack.  ``background_startup`` moves the
    first setup/GPU probes off the GUI thread so the window paints at once.
    """

    pipeline_started = Signal(str)
    pipeline_completed = Signal(object)
    pipeline_failed = Signal(str)
    startup_finished = Signal()
    # Emitted from the model-listing Python thread; delivered queued on the GUI thread.
    _models_listed_signal = Signal(object)
    _models_failed_signal = Signal(str)

    def __init__(
        self,
        controller: ApplicationController,
        parent: QWidget | None = None,
        *,
        background_startup: bool = False,
    ) -> None:
        super().__init__(parent)
        self.controller = controller
        self._thread: QThread | None = None
        self._worker: PipelineWorker | None = None
        self._action_thread: QThread | None = None
        self._action_worker: ApplicationActionWorker | None = None
        self._action_callbacks: tuple[Callable[[object], None], Callable[[str], None]] | None = None
        self._startup_thread: QThread | None = None
        self._startup_worker: ApplicationActionWorker | None = None
        self._active_config: ProjectConfig | None = None
        self._quick_start_running = False
        self._assistant_models_listed = False
        # Model listing runs on a plain Python thread, not a QThread: switching providers
        # starts many short listings, and destroying a QThread that is still finishing
        # can abort Qt or deadlock on the GIL.
        self._models_thread: threading.Thread | None = None
        self._pending_models_request: dict[str, Any] | None = None
        self._models_closed = False
        self._models_listed_signal.connect(self._assistant_models_ready)
        self._models_failed_signal.connect(self._assistant_models_failed)
        self._pending_refinement_project_id = ""
        self._recent_values: list[dict[str, Any]] = []
        self.setWindowTitle("LoRA Factory")
        self.resize(1320, 860)
        self.setMinimumSize(980, 640)

        root = QWidget()
        root.setObjectName("appRoot")
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        top_bar = QFrame()
        top_bar.setObjectName("topBar")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(16, 6, 12, 0)
        top_layout.setSpacing(4)
        brand = QLabel("LoRA Factory")
        brand.setObjectName("brand")
        top_layout.addWidget(brand)
        self.setup_button = self._nav_button("Setup", "navSetup")
        self.quick_start_button = self._nav_button("Quick start", "navQuickStart")
        self.project_button = self._nav_button("Project", "navProject")
        self.dataset_button = self._nav_button("Dataset", "navDataset")
        self.progress_button = self._nav_button("Training", "navProgress")
        self.completion_button = self._nav_button("Result", "navCompletion")
        self.settings_button = self._nav_button("Settings", "navSettings")
        self._page_buttons = QButtonGroup(self)
        self._page_buttons.setExclusive(True)
        for button in (
            self.setup_button,
            self.quick_start_button,
            self.project_button,
            self.dataset_button,
            self.progress_button,
            self.completion_button,
        ):
            self._page_buttons.addButton(button)
            top_layout.addWidget(button)
        top_layout.addStretch(1)
        self._page_buttons.addButton(self.settings_button)
        top_layout.addWidget(self.settings_button)
        self.theme_toggle = ThemeToggleButton()
        top_layout.addWidget(self.theme_toggle)
        root_layout.addWidget(top_bar)

        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)
        rail = QFrame()
        rail.setObjectName("projectRail")
        rail.setMinimumWidth(240)
        rail.setMaximumWidth(320)
        rail_layout = QVBoxLayout(rail)
        rail_layout.setContentsMargins(16, 16, 12, 16)
        self.new_project_button = QPushButton("+  New project")
        self.new_project_button.setObjectName("navNewProject")
        self.new_project_button.setProperty("primary", True)
        rail_layout.addWidget(self.new_project_button)
        projects_label = QLabel("Projects")
        projects_label.setProperty("role", "section")
        rail_layout.addWidget(projects_label)
        filters = QHBoxLayout()
        filters.setSpacing(4)
        self.recent_button = self._filter_button("All", "navRecent")
        self.running_button = self._filter_button("Running", "navRunning")
        self.completed_button = self._filter_button("Done", "navCompleted")
        self.failed_button = self._filter_button("Resume", "navFailed")
        self.failed_button.setToolTip("Failed, cancelled, or resumable projects")
        self._filter_buttons = QButtonGroup(self)
        self._filter_buttons.setExclusive(True)
        for button in (
            self.recent_button,
            self.running_button,
            self.completed_button,
            self.failed_button,
        ):
            self._filter_buttons.addButton(button)
            filters.addWidget(button)
        self.recent_button.setChecked(True)
        rail_layout.addLayout(filters)
        self.recent_summary = QLabel()
        self.recent_summary.setObjectName("recentSummary")
        self.recent_summary.setProperty("role", "muted")
        rail_layout.addWidget(self.recent_summary)
        self.recent_list = QListWidget()
        self.recent_list.setObjectName("recentProjects")
        self.recent_list.setSpacing(2)
        self.recent_list.itemActivated.connect(self._activate_recent)
        rail_layout.addWidget(self.recent_list, 1)
        body_layout.addWidget(rail)

        self.pages = QStackedWidget()
        self.pages.setObjectName("mainPages")
        self.setup_view = SetupView()
        self.quick_start_view = QuickStartView()
        self.project_editor = ProjectEditor()
        self.dataset_review = DatasetReviewView()
        self.progress_view = ProgressView()
        self.completion_view = CompletionView()
        self.settings_view = SettingsView()
        self._page_for_button = {
            self.setup_button: self.setup_view,
            self.quick_start_button: self.quick_start_view,
            self.project_button: self.project_editor,
            self.dataset_button: self.dataset_review,
            self.progress_button: self.progress_view,
            self.completion_button: self.completion_view,
            self.settings_button: self.settings_view,
        }
        for page in self._page_for_button.values():
            page.setContentsMargins(24, 16, 24, 16)
            self.pages.addWidget(page)
        self.pages.currentChanged.connect(self._sync_navigation)
        body_layout.addWidget(self.pages, 1)
        root_layout.addWidget(body, 1)
        self.setCentralWidget(root)

        self._theme: ThemeName = normalize_theme(
            getattr(getattr(controller, "settings", None), "ui_theme", "light")
        )
        self.apply_theme(self._theme)
        self.theme_toggle.theme_requested.connect(self._theme_requested)

        self.quick_start_available = callable(getattr(controller, "model_presets", None))
        self.quick_start_button.setVisible(self.quick_start_available)
        self._connect_actions()
        self._load_destinations()
        self._load_presets()
        self._load_assistant()
        self.refresh_recent_projects()
        if background_startup:
            self._start_background_startup()
        else:
            self.refresh_gpus()
            self.refresh_setup(initial=True)
            self._sync_navigation()

    # Theme -----------------------------------------------------------------------------

    @property
    def theme(self) -> ThemeName:
        return self._theme

    def apply_theme(self, name: ThemeName) -> None:
        self._theme = name
        apply_theme(self, name)
        self.theme_toggle.set_theme(name)

    def _theme_requested(self, requested: str) -> None:
        previous = self._theme
        target = normalize_theme(requested)
        self.apply_theme(target)
        save = getattr(self.controller, "save_ui_theme", None)
        if not callable(save):
            self.statusBar().showMessage("Theme applied for this session only.")
            return
        try:
            save(target)
        except Exception as error:
            # Keep display and persisted state identical: roll back and report.
            self.apply_theme(previous)
            self.statusBar().showMessage(
                f"Could not save the theme ({type(error).__name__}: {error}); kept {previous}."
            )
            return
        self.statusBar().showMessage(f"{target.title()} theme saved.")

    # Navigation ------------------------------------------------------------------------

    def _sync_navigation(self, *_args: object) -> None:
        current = self.pages.currentWidget()
        for button, page in self._page_for_button.items():
            if page is current:
                button.setChecked(True)
                return

    # Startup ---------------------------------------------------------------------------

    def _start_background_startup(self) -> None:
        self.setup_view.set_checks(
            (
                {
                    "name": "Setup checks",
                    "status": "checking",
                    "detail": "Checking tools, GPUs and the managed runtime in the background…",
                    "repairable": False,
                },
            )
        )
        self.pages.setCurrentWidget(self.setup_view)
        self.statusBar().showMessage("Checking setup in the background…")
        thread = QThread(self)
        thread.setObjectName("startup-checks")
        worker = ApplicationActionWorker(self._collect_startup_state)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(self._startup_succeeded)
        worker.failed.connect(self._startup_failed)
        worker.finished.connect(thread.quit)
        # No worker.deleteLater: destroying a Python-made QObject on its worker thread
        # takes the GIL inside Qt's object locks and can deadlock the GUI thread. The
        # worker is released on the GUI thread once the thread has finished.
        thread.finished.connect(self._thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._startup_thread = thread
        self._startup_worker = worker
        thread.start()

    def _collect_startup_state(self) -> dict[str, object]:
        result: dict[str, object] = {}
        try:
            result["checks"] = tuple(self.controller.setup_checks())
        except Exception as error:
            result["checks_error"] = f"{type(error).__name__}: {error}"
        try:
            result["gpus"] = tuple(self.controller.discover_gpus())
        except Exception as error:
            result["gpus_error"] = f"{type(error).__name__}: {error}"
        return result

    def _startup_succeeded(self, raw: object) -> None:
        data = raw if isinstance(raw, Mapping) else {}
        gpus = data.get("gpus", ())
        self._set_gpus(gpus if isinstance(gpus, Sequence) else ())
        if "gpus_error" in data:
            self.project_editor.validation_message.setText(
                f"GPU discovery failed: {data['gpus_error']}"
            )
        checks = data.get("checks")
        error = data.get("checks_error")
        self.refresh_setup(
            initial=True,
            checks=checks if isinstance(checks, Sequence) else None,
            error=str(error) if error else None,
        )
        self.statusBar().showMessage("Setup checks finished.", 4000)

    def _startup_failed(self, message: str) -> None:
        self.refresh_setup(initial=True, checks=None, error=message)

    def _startup_thread_finished(self, thread: QThread) -> None:
        if self._startup_thread is thread:
            self._startup_thread = None
            self._startup_worker = None
            self._sync_navigation()
            self.startup_finished.emit()

    def _connect_actions(self) -> None:
        self.new_project_button.clicked.connect(self._new_project)
        self.recent_button.clicked.connect(self.refresh_recent_projects)
        self.running_button.clicked.connect(lambda: self._filter_recent(set(_RUNNING_STATUSES)))
        self.completed_button.clicked.connect(lambda: self._filter_recent(set(_COMPLETED_STATUSES)))
        self.failed_button.clicked.connect(lambda: self._filter_recent(set(_FAILED_STATUSES)))
        self.project_button.clicked.connect(
            lambda: self.pages.setCurrentWidget(self.project_editor)
        )
        self.dataset_button.clicked.connect(
            lambda: self.pages.setCurrentWidget(self.dataset_review)
        )
        self.progress_button.clicked.connect(
            lambda: self.pages.setCurrentWidget(self.progress_view)
        )
        self.completion_button.clicked.connect(
            lambda: self.pages.setCurrentWidget(self.completion_view)
        )
        self.setup_button.clicked.connect(lambda: self.pages.setCurrentWidget(self.setup_view))
        self.quick_start_button.clicked.connect(
            lambda: self.pages.setCurrentWidget(self.quick_start_view)
        )
        self.quick_start_view.start_requested.connect(self.start_quick)
        self.quick_start_view.advanced_requested.connect(self._new_project)
        self.settings_view.assistant.save_requested.connect(self._save_assistant)
        self.settings_view.assistant.key_save_requested.connect(self._save_assistant_key)
        self.settings_view.assistant.key_delete_requested.connect(self._delete_assistant_key)
        self.settings_view.assistant.test_requested.connect(self._test_assistant)
        self.settings_view.assistant.models_requested.connect(self._list_assistant_models)
        self.pages.currentChanged.connect(self._maybe_list_assistant_models)
        self.settings_button.clicked.connect(
            lambda: self.pages.setCurrentWidget(self.settings_view)
        )
        self.setup_view.refresh_requested.connect(self.refresh_setup)
        self.setup_view.repair_requested.connect(self._repair_setup)
        self.setup_view.continue_requested.connect(
            lambda: self.pages.setCurrentWidget(
                self.quick_start_view if self.quick_start_available else self.project_editor
            )
        )
        self.project_editor.start_requested.connect(self.start_pipeline)
        self.project_editor.resume_requested.connect(self.resume_pipeline)
        self.project_editor.project_creation_requested.connect(self.create_project_structure)
        self.project_editor.dataset_review_requested.connect(
            lambda: self.pages.setCurrentWidget(self.dataset_review)
        )
        self.dataset_review.override_requested.connect(self._save_dataset_override)
        self.dataset_review.refinement_approval_requested.connect(self._submit_refinement_approval)
        self.progress_view.cancel_requested.connect(self.cancel_pipeline)
        self.progress_view.resume_requested.connect(self.resume_pipeline)
        self.completion_view.promote_requested.connect(self.promote_alternative)
        self.completion_view.copy_requested.connect(self.copy_output)
        self.completion_view.open_output_requested.connect(self.open_output)
        self.completion_view.duplicate_requested.connect(self.duplicate_project)
        self.completion_view.new_project_requested.connect(self._new_project)
        self.settings_view.save_requested.connect(self.save_destinations)

    def refresh_setup(
        self,
        *,
        initial: bool = False,
        checks: Sequence[Mapping[str, Any]] | None = None,
        error: str | None = None,
    ) -> None:
        try:
            if error is not None:
                raise RuntimeError(error)
            resolved = checks if checks is not None else self.controller.setup_checks()
            self.setup_view.set_checks(resolved)
        except Exception as failure:
            detail = error if error is not None else f"{type(failure).__name__}: {failure}"
            self.setup_view.set_checks(
                (
                    {
                        "name": "Setup checks",
                        "status": "error",
                        "detail": detail,
                        "repairable": False,
                    },
                )
            )
        if initial:
            landing = self.quick_start_view if self.quick_start_available else self.project_editor
            target = landing if self.setup_view.ready else self.setup_view
            auto_resumed = False
            if self.setup_view.ready:
                recent = next(
                    (
                        value
                        for value in self._recent_values
                        if str(value.get("status", "")).casefold()
                        in {
                            "cancelled",
                            "canceled",
                            "failed",
                            "failed_recoverable",
                            "awaiting_review",
                            "created",
                            "draft",
                        }
                    ),
                    None,
                )
                if recent is not None:
                    # A resumable project takes precedence over the Quick Start landing.
                    target = self.project_editor
                    self.project_editor.load_project(recent)
                    if str(recent.get("status", "")).casefold() == "awaiting_review":
                        project_id = str(recent.get("project_id", ""))
                        if self._can_auto_resume_waiting_run(recent):
                            self.resume_pipeline(project_id)
                            auto_resumed = True
                        else:
                            self._load_refinement_review(project_id)
            if not auto_resumed:
                self.pages.setCurrentWidget(target)

    def _load_destinations(self) -> None:
        settings = getattr(self.controller, "settings", None)
        destinations = getattr(settings, "destinations", ())
        if isinstance(destinations, Sequence) and not isinstance(destinations, (str, bytes)):
            self.settings_view.set_destinations(destinations)

    # Quick Start -----------------------------------------------------------------------

    def _load_presets(self) -> None:
        method = getattr(self.controller, "model_presets", None)
        if not callable(method):
            return
        try:
            self.quick_start_view.set_presets(tuple(method()))
        except Exception as error:
            self.quick_start_view.message.setText(
                f"Could not load base-model presets: {type(error).__name__}: {error}"
            )

    def start_quick(self, request: QuickStartRequest) -> None:
        if self._thread is not None:
            self.quick_start_view.message.setText(
                "A pipeline is already running. Cancel it or wait for completion."
            )
            return
        project_hint = request.lora_name or "Quick start"
        self.quick_start_view.set_busy(True)
        self.project_editor.set_busy(True)
        self._active_config = None
        self.dataset_review.set_run_locked(True)
        # The project id is only known once the controller has named the project; the
        # "quick_start_project" event fills it in so Resume targets the right project.
        self.progress_view.begin("")
        self.progress_view.status.setText("Preparing the base model…")
        self.pages.setCurrentWidget(self.progress_view)
        self.pipeline_started.emit(project_hint)
        self._quick_start_running = True
        self._launch_worker(
            PipelineWorker(self.controller, "quick_start", quick_start=request), project_hint
        )

    # AI assistant ----------------------------------------------------------------------

    def _load_assistant(self) -> None:
        providers = getattr(self.controller, "assistant_providers", None)
        state = getattr(self.controller, "assistant_state", None)
        panel = self.settings_view.assistant
        if not callable(providers) or not callable(state):
            panel.setVisible(False)
            return
        try:
            panel.set_providers(tuple(providers()))
            current = dict(state())
        except Exception as error:
            panel.show_message(f"Could not load AI settings: {error}", error=True)
            return
        panel.set_state(current)
        self._apply_assistant_label(current)

    def _apply_assistant_label(self, state: Mapping[str, Any]) -> None:
        label = str(state.get("label", "the AI assistant"))
        if str(state.get("provider", "")) == "none":
            notice = "The AI assistant is turned off; local rules refine tags and pick the trigger."
        elif state.get("remote", True):
            notice = (
                f"{label} receives metadata-free, resized copies (maximum edge 2048 px) of "
                "every accepted image in batches of up to 8. Originals and project paths are "
                "not sent."
            )
        else:
            notice = f"{label} runs on this PC; image copies do not leave the machine."
        self.project_editor.codex_image_upload_notice.setText(notice)

    def _assistant_action(
        self, action: Callable[[], object], success: str, *, refresh_setup: bool = False
    ) -> None:
        panel = self.settings_view.assistant
        panel.set_busy(True)

        def done(result: object) -> None:
            panel.set_busy(False)
            data = as_mapping(result) if result is not None else {}
            if "provider" in data and "detail" in data:
                self._load_assistant()
            if refresh_setup:
                # The Setup page lists provider-specific checks; keep it current.
                self.refresh_setup()
            if "ok" in data:
                ok = bool(data["ok"])
                panel.show_message(
                    f"{data.get('label', 'Provider')} answered in "
                    f"{data.get('duration_seconds', '?')} s."
                    if ok
                    else f"Connection test failed: {data.get('warning', 'no valid answer')}",
                    error=not ok,
                )
            else:
                panel.show_message(success)

        def failed(message: str) -> None:
            panel.set_busy(False)
            panel.show_message(message, error=True)

        self._launch_action(action, done, failed)

    def _list_assistant_models(self, values: Mapping[str, Any]) -> None:
        """List models on a dedicated thread so copy/promote/repair are never blocked."""

        panel = self.settings_view.assistant
        method = getattr(self.controller, "assistant_models", None)
        if not callable(method):
            panel.set_models_failed("this build cannot list models")
            return
        if self._models_closed:
            return  # never start a thread on a closed window
        if self._models_thread is not None:
            self._pending_models_request = dict(values)  # run the latest after this one
            return
        request = dict(values)

        def list_models() -> None:
            try:
                result = method(request)
            except Exception as error:
                outcome: tuple[str, object] = ("failed", f"{type(error).__name__}: {error}")
            else:
                outcome = ("listed", result)
            try:  # queued to the GUI thread; the window may already be gone
                if outcome[0] == "listed":
                    self._models_listed_signal.emit(outcome[1])
                else:
                    self._models_failed_signal.emit(str(outcome[1]))
            except RuntimeError:
                pass

        thread = threading.Thread(target=list_models, name="assistant-models", daemon=True)
        self._models_thread = thread
        thread.start()

    @Slot(object)
    def _assistant_models_ready(self, result: object) -> None:
        if not self._models_closed:
            self._assistant_models_listed = True
            self.settings_view.assistant.set_models(as_mapping(result))
        self._models_thread_finished()

    @Slot(str)
    def _assistant_models_failed(self, message: str) -> None:
        if not self._models_closed:
            self.settings_view.assistant.set_models_failed(message)
        self._models_thread_finished()

    def _models_thread_finished(self) -> None:
        self._models_thread = None
        pending, self._pending_models_request = self._pending_models_request, None
        if pending is not None:
            self._list_assistant_models(pending)

    def _maybe_list_assistant_models(self, *_args: object) -> None:
        """List models the first time Settings opens (CLIs answer in seconds)."""

        if (
            self.pages.currentWidget() is self.settings_view
            and not self._assistant_models_listed
            and callable(getattr(self.controller, "assistant_models", None))
        ):
            self.settings_view.assistant.request_models()

    def _save_assistant(self, values: Mapping[str, Any]) -> None:
        method = getattr(self.controller, "save_assistant_settings", None)
        if callable(method):
            self._assistant_action(
                lambda: method(dict(values)), "AI settings saved.", refresh_setup=True
            )

    def _save_assistant_key(self, provider: str, secret: str) -> None:
        method = getattr(self.controller, "save_assistant_key", None)
        if callable(method):
            self._assistant_action(lambda: method(provider, secret), "API key saved.")

    def _delete_assistant_key(self, provider: str) -> None:
        method = getattr(self.controller, "delete_assistant_key", None)
        if callable(method):
            self._assistant_action(lambda: method(provider), "Saved API key removed.")

    def _test_assistant(self) -> None:
        method = getattr(self.controller, "test_assistant", None)
        if callable(method):
            self.settings_view.assistant.show_message("Testing the connection…")
            self._assistant_action(method, "Connection test finished.")

    def _new_project(self) -> None:
        if self._thread is not None:
            self.statusBar().showMessage(
                "Wait for the active pipeline to stop before starting another."
            )
            return
        self.project_editor.clear_form()
        self.pages.setCurrentWidget(self.project_editor)

    def _set_gpus(self, values: Sequence[object]) -> None:
        self.project_editor.set_gpus(values)
        preferred = str(
            getattr(getattr(self.controller, "settings", None), "quick_start_gpu_uuid", "") or ""
        )
        self.quick_start_view.set_gpus(values, preferred)

    def refresh_gpus(self) -> None:
        try:
            self._set_gpus(tuple(self.controller.discover_gpus()))
        except Exception as error:
            self._set_gpus(())
            self.project_editor.validation_message.setText(
                f"GPU discovery failed: {type(error).__name__}: {error}"
            )

    def refresh_recent_projects(self) -> None:
        try:
            self._recent_values = [as_mapping(item) for item in self.controller.recent_projects()]
        except Exception as error:
            self._recent_values = []
            self.statusBar().showMessage(
                f"Could not load recent projects: {type(error).__name__}: {error}"
            )
        self.recent_button.setChecked(True)
        self._render_recent(self._recent_values)

    def create_project_structure(self, name: str) -> None:
        """Create a name-only project tree without starting analysis or training."""

        if self._thread is not None:
            self.project_editor.project_creation_failed(
                "wait for the active pipeline to finish before adding another project"
            )
            return
        method = getattr(self.controller, "create_project", None)
        if not callable(method):
            self.project_editor.project_creation_failed(
                "Application Services did not provide project creation"
            )
            return
        self.project_editor.set_project_creation_busy(True)
        self._launch_action(
            lambda: method(name),
            self._project_creation_succeeded,
            self._project_creation_failed,
        )

    def start_pipeline(self, config: ProjectConfig) -> None:
        if self._thread is not None:
            self.project_editor.validation_message.setText(
                "A pipeline is already running. Cancel it or wait for completion."
            )
            return
        self.project_editor.set_busy(True)
        self._active_config = config
        self.dataset_review.project_id = config.project_id
        self.dataset_review.set_run_locked(True)
        self.progress_view.begin(config.project_id)
        self.pages.setCurrentWidget(self.progress_view)
        self.pipeline_started.emit(config.project_id)
        self._launch_worker(
            PipelineWorker(self.controller, "run", config=config), config.project_id
        )

    def resume_pipeline(self, project_id: str) -> None:
        if self._thread is not None or not project_id:
            return
        self.project_editor.set_busy(True)
        self._active_config = None
        self.dataset_review.project_id = project_id
        self.dataset_review.set_run_locked(True)
        self.progress_view.begin(project_id, resumed=True)
        self.pages.setCurrentWidget(self.progress_view)
        self.pipeline_started.emit(project_id)
        self._launch_worker(
            PipelineWorker(self.controller, "resume", project_id=project_id), project_id
        )

    def cancel_pipeline(self) -> None:
        if self._thread is None:
            return
        self.progress_view.mark_cancel_requested()
        try:
            self.controller.cancel_current()
        except Exception as error:
            self.progress_view.mark_failed(
                f"Cancellation failed: {type(error).__name__}: {error}", recoverable=True
            )

    def promote_alternative(self, project_id: str, checkpoint_id: str) -> None:
        self.completion_view.set_action_busy(True, "Promoting the selected checkpoint safely…")
        self._launch_action(
            lambda: self.controller.promote_alternative(project_id, checkpoint_id),
            self._promotion_succeeded,
            lambda message: self.completion_view.action_failed(
                f"Could not promote checkpoint: {message}"
            ),
        )

    def copy_output(self, project_id: str, destination_kind: str) -> None:
        self.completion_view.set_action_busy(True, f"Copying to {destination_kind} safely…")
        self._launch_action(
            lambda: self.controller.copy_output(project_id, destination_kind),
            lambda result: self._copy_succeeded(result, destination_kind),
            lambda message: self.completion_view.action_failed(f"Copy failed: {message}"),
        )

    def save_destinations(self, destinations: Sequence[Mapping[str, Any]]) -> None:
        try:
            self.controller.save_destinations(destinations)
            self.settings_view.saved()
        except Exception as error:
            self.settings_view.save_failed(
                f"Could not save destinations: {type(error).__name__}: {error}"
            )

    def open_output(self, project_id: str) -> None:
        open_method = getattr(self.controller, "open_output_folder", None)
        if not callable(open_method):
            self.completion_view.action_failed(
                "Application Services did not provide the output-folder operation."
            )
            return
        try:
            open_method(project_id)
            self.completion_view.action_succeeded("Opened the output folder.")
        except Exception as error:
            self.completion_view.action_failed(
                f"Could not open output folder: {type(error).__name__}: {error}"
            )

    def duplicate_project(self, project_id: str) -> None:
        duplicate_method = getattr(self.controller, "duplicate_project", None)
        if not callable(duplicate_method):
            recent = next(
                (
                    item
                    for item in self._recent_values
                    if str(item.get("project_id", item.get("id", ""))) == project_id
                ),
                None,
            )
            if recent is None:
                self.completion_view.action_failed(
                    "The project settings are not available for duplication."
                )
                return
            self.project_editor.load_project(recent)
        else:
            try:
                duplicate = duplicate_method(project_id)
                self.project_editor.load_project(duplicate)
            except Exception as error:
                self.completion_view.action_failed(
                    f"Could not duplicate settings: {type(error).__name__}: {error}"
                )
                return
        self.pages.setCurrentWidget(self.project_editor)

    def _launch_worker(self, worker: PipelineWorker, project_id: str) -> None:
        thread = QThread(self)
        thread.setObjectName(f"pipeline-{project_id}")
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.event_received.connect(self._on_pipeline_event)
        worker.completed.connect(self._on_pipeline_completed)
        worker.failed.connect(self._on_pipeline_failed)
        worker.finished.connect(thread.quit)
        # The worker is released on the GUI thread after the thread ends (see startup).
        thread.finished.connect(self._thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._thread = thread
        self._worker = worker
        thread.start()

    def _launch_action(
        self,
        action: Callable[[], object],
        on_success: Callable[[object], None],
        on_failure: Callable[[str], None],
    ) -> None:
        if self._action_thread is not None:
            on_failure("another background action is already running")
            return
        thread = QThread(self)
        thread.setObjectName("application-action")
        worker = ApplicationActionWorker(action)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        # Connect bound slots of this window (not lambdas): Qt then queues the
        # result to the GUI thread.  A plain callable would run on the worker
        # thread and touch widgets there, which crashes Qt intermittently.
        self._action_callbacks = (on_success, on_failure)
        worker.completed.connect(self._action_completed)
        worker.failed.connect(self._action_failed)
        worker.finished.connect(thread.quit)
        # The worker is released on the GUI thread after the thread ends (see startup).
        thread.finished.connect(self._thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._action_thread = thread
        self._action_worker = worker
        thread.start()

    @Slot()
    def _thread_finished(self) -> None:
        """Bound slot, so Qt runs it on the GUI thread (QThread.finished fires off it)."""

        thread = self.sender()
        if not isinstance(thread, QThread):
            return
        if thread is self._thread:
            self._worker_thread_finished(thread)
        elif thread is self._action_thread:
            self._action_thread_finished(thread)
        elif thread is self._startup_thread:
            self._startup_thread_finished(thread)

    @Slot(object)
    def _action_completed(self, result: object) -> None:
        callbacks = self._action_callbacks
        if callbacks is not None:
            callbacks[0](result)

    @Slot(str)
    def _action_failed(self, message: str) -> None:
        callbacks = self._action_callbacks
        if callbacks is not None:
            callbacks[1](message)

    def _promotion_succeeded(self, result: object) -> None:
        self.completion_view.promotion_succeeded(as_mapping(result))

    def _project_creation_succeeded(self, result: object) -> None:
        data = as_mapping(result)
        project_id = str(data.get("project_id", ""))
        project_root = str(data.get("project_root", ""))
        self.dataset_review.project_id = project_id
        self.project_editor.project_creation_succeeded(
            project_root,
            created=bool(data.get("created", False)),
        )
        self.refresh_recent_projects()
        self.statusBar().showMessage(f"Project is ready at {project_root}")

    def _project_creation_failed(self, message: str) -> None:
        self.project_editor.set_project_creation_busy(False)
        self.project_editor.project_creation_failed(message)

    def _copy_succeeded(self, result: object, destination_kind: str) -> None:
        data = as_mapping(result)
        target = data.get("destination", data.get("path", destination_kind))
        self.completion_view.action_succeeded(f"Copied safely to {target}.")

    def _on_pipeline_event(self, raw: object) -> None:
        event = PipelineUpdate.from_value(raw)
        if event.event_type == "quick_start_project":
            project_id = str(event.details.get("project_id", ""))
            if project_id:
                self.progress_view.project_id = project_id
                self.dataset_review.project_id = project_id
        self.progress_view.apply_event(self._progress_event_for_view(event))
        dataset_items = event.details.get("dataset_items", event.details.get("items"))
        if isinstance(dataset_items, Sequence) and not isinstance(dataset_items, (str, bytes)):
            self.dataset_review.set_items(dataset_items)

    @staticmethod
    def _progress_event_for_view(event: PipelineUpdate) -> dict[str, object]:
        """Keep path-free Runtime Codex progress readable at the GUI boundary."""

        details = dict(event.details)
        message = event.message
        event_type = event.event_type.casefold()
        if event_type == "codex_image_progress":
            current = details.get("images_current", details.get("image_index"))
            total = details.get("images_total", details.get("image_count"))
            action = str(details.get("action", "preparing")).casefold()
            if isinstance(current, int) and isinstance(total, int) and total > 0:
                verb = "Preparing" if action == "preparing" else "Prepared"
                message = f"{verb} Codex images {current}/{total}"
        elif event_type == "codex_batch_progress":
            batch_index = details.get("batch_index")
            batch_count = details.get("batch_count")
            if isinstance(batch_index, int) and isinstance(batch_count, int) and batch_count > 0:
                action = str(details.get("action", "call")).casefold()
                prefix = "Reused Codex result" if action == "cache_hit" else "Codex image batch"
                message = f"{prefix} {batch_index + 1}/{batch_count}"
        return {
            "event_type": event.event_type,
            "message": message,
            "stage": event.stage,
            "overall_progress": event.overall_progress,
            "stage_progress": event.stage_progress,
            "details": details,
        }

    def _on_pipeline_completed(self, raw: object) -> None:
        data = as_mapping(raw)
        status = str(data.get("status", "completed")).casefold()
        if status == "awaiting_review":
            project_id = str(data.get("project_id", self.dataset_review.project_id))
            self.progress_view.mark_completed()
            self.statusBar().showMessage("Training is waiting for Trigger Word or review approval.")
            self._load_refinement_review(project_id)
            return
        if status in {"cancelled", "canceled", "failed_recoverable"}:
            self.progress_view.mark_cancelled(
                str(data.get("message", "Pipeline stopped safely and can be resumed."))
            )
            return
        if self._quick_start_running:
            # The next drop starts a new LoRA; never mix it with the finished images.
            self.quick_start_view.clear_images()
        if self._active_config is not None:
            data.setdefault("trigger", self._active_config.trigger_token)
            data.setdefault("preset", self._active_config.preset.value)
            data.setdefault("base_model", str(self._active_config.base_model))
        self.progress_view.mark_completed()
        self.completion_view.set_result(data)
        self.pages.setCurrentWidget(self.completion_view)
        self.pipeline_completed.emit(data)

    @Slot(str, bool)
    def _on_pipeline_failed(self, message: str, recoverable: bool) -> None:
        self.progress_view.mark_failed(message, recoverable=recoverable)
        self.pages.setCurrentWidget(self.progress_view)
        self.pipeline_failed.emit(message)

    def _worker_thread_finished(self, thread: QThread) -> None:
        if self._thread is thread:
            self._thread = None
            self._worker = None
            self._quick_start_running = False
            self.project_editor.set_busy(False)
            self.quick_start_view.set_busy(False)
            self.dataset_review.set_run_locked(False)
            self.refresh_recent_projects()
            self._load_presets()

    def _action_thread_finished(self, thread: QThread) -> None:
        if self._action_thread is thread:
            self._action_thread = None
            self._action_worker = None
            self._action_callbacks = None
            self.setup_view.set_repair_busy(False)
            self.completion_view.set_action_busy(False)
            self.project_editor.set_project_creation_busy(False)

    def _repair_setup(self, check_name: str) -> None:
        repair_method = getattr(self.controller, "repair_setup", None)
        if not callable(repair_method):
            self.statusBar().showMessage(
                f"Automatic repair is not available for {check_name}. See the check details."
            )
            return
        self.setup_view.set_repair_busy(True, check_name)
        self._launch_action(
            lambda: repair_method(check_name),
            lambda result: self._repair_succeeded(result),
            self._repair_failed,
        )

    def _repair_succeeded(self, result: object) -> None:
        del result
        try:
            self.refresh_setup()
            self.refresh_gpus()
            self.statusBar().showMessage("Setup repair completed.")
        finally:
            self.setup_view.set_repair_busy(False)

    def _repair_failed(self, message: str) -> None:
        self.setup_view.set_repair_busy(False)
        self.refresh_setup()
        self.statusBar().showMessage(f"Repair failed: {message}")

    def _save_dataset_override(self, override: Mapping[str, Any]) -> None:
        method = getattr(self.controller, "set_dataset_override", None)
        if not callable(method):
            self.statusBar().showMessage(
                "Override is retained in this review view; persistence is unavailable."
            )
            return
        try:
            method(self.dataset_review.project_id, dict(override))
        except Exception as error:
            self.statusBar().showMessage(
                f"Could not save dataset override: {type(error).__name__}: {error}"
            )

    def _load_refinement_review(self, project_id: str) -> None:
        method = getattr(self.controller, "refinement_review", None)
        if not callable(method):
            self.statusBar().showMessage("Application Services did not provide refinement review.")
            return
        self.dataset_review.project_id = project_id
        self._launch_action(
            lambda: method(project_id),
            self._refinement_review_loaded,
            self._refinement_review_load_failed,
        )

    def _refinement_review_loaded(self, raw: object) -> None:
        data = as_mapping(raw)
        data.setdefault("project_id", self.dataset_review.project_id)
        self.dataset_review.set_run_locked(False)
        self.dataset_review.set_refinement_review(data)
        self.pages.setCurrentWidget(self.dataset_review)

    def _refinement_review_load_failed(self, message: str) -> None:
        self.statusBar().showMessage(f"Could not load refinement review: {message}")

    def _submit_refinement_approval(self, approval: Mapping[str, Any]) -> None:
        method = getattr(self.controller, "submit_refinement_review", None)
        if not callable(method):
            self.dataset_review.refinement_error.setText(
                "Application Services did not provide refinement approval."
            )
            return
        project_id = self.dataset_review.project_id
        self._pending_refinement_project_id = project_id
        self._launch_action(
            lambda: method(project_id, dict(approval)),
            self._refinement_approval_saved,
            self._refinement_approval_failed,
        )

    def _refinement_approval_saved(self, _result: object) -> None:
        project_id = self._pending_refinement_project_id
        self._pending_refinement_project_id = ""
        self.statusBar().showMessage("Approval saved. Resuming the same run.")
        self.resume_pipeline(project_id)

    def _refinement_approval_failed(self, message: str) -> None:
        self._pending_refinement_project_id = ""
        self.dataset_review._update_refinement_validity()
        if self.dataset_review.approve_refinement_button.isEnabled():
            self.dataset_review.refinement_error.setText(
                f"Could not save refinement approval: {message}"
            )

    def _filter_recent(self, statuses: set[str]) -> None:
        filtered = [
            item
            for item in self._recent_values
            if str(item.get("status", "")).casefold() in statuses
        ]
        self._render_recent(filtered)

    def _render_recent(self, values: Sequence[Mapping[str, Any]]) -> None:
        self.recent_list.clear()
        for value in values:
            name = str(
                value.get("lora_name", value.get("name", value.get("project_id", "Project")))
            )
            status = str(value.get("status", "unknown"))
            item = QListWidgetItem(f"{name}\n{status}")
            item.setData(Qt.ItemDataRole.UserRole, dict(value))
            item.setToolTip(f"{name} — {status}")
            self.recent_list.addItem(item)
        total = len(self._recent_values)
        self.recent_summary.setText(
            f"{len(values)} of {total} projects" if len(values) != total else f"{total} projects"
        )

    def _activate_recent(self, item: QListWidgetItem) -> None:
        raw = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(raw, Mapping):
            return
        value = dict(raw)
        project_id = str(value.get("project_id", value.get("id", "")))
        self.dataset_review.project_id = project_id
        status = str(value.get("status", "")).casefold()
        if status in {"completed", "ready"}:
            completion = value.get("completion", value)
            if isinstance(completion, Mapping):
                self.completion_view.set_result({"project_id": project_id, **completion})
            else:
                self.completion_view.set_result(value)
            self.pages.setCurrentWidget(self.completion_view)
        elif status in {
            "active",
            "running",
            "failed",
            "failed_recoverable",
            "failed_fatal",
            "cancelled",
        }:
            self.progress_view.project_id = project_id
            self.progress_view.resume_button.setEnabled(
                status not in {"active", "running", "failed_fatal"}
            )
            self.pages.setCurrentWidget(self.progress_view)
        elif status == "awaiting_review":
            self.project_editor.load_project(value)
            if self._can_auto_resume_waiting_run(value):
                self.resume_pipeline(project_id)
            else:
                self._load_refinement_review(project_id)
        else:
            self.project_editor.load_project(value)
            self.pages.setCurrentWidget(self.project_editor)

    @staticmethod
    def _can_auto_resume_waiting_run(value: Mapping[str, Any]) -> bool:
        """Resume an old AUTO run on open; keep explicit REVIEW and unsafe QA manual."""

        if not str(value.get("project_id", value.get("id", ""))).strip():
            return False
        if not str(value.get("run_id", "")).strip():
            return False
        if str(value.get("codex_refinement_mode", "auto")).casefold() != "auto":
            return False
        allow_without_codex = value.get("allow_without_codex", True)
        if isinstance(allow_without_codex, str):
            allow_without_codex = allow_without_codex.casefold() in {
                "1",
                "true",
                "yes",
                "on",
            }
        return bool(allow_without_codex)

    @staticmethod
    def _nav_button(text: str, object_name: str) -> QPushButton:
        button = QPushButton(text)
        button.setObjectName(object_name)
        button.setProperty("nav", True)
        button.setCheckable(True)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        return button

    @staticmethod
    def _filter_button(text: str, object_name: str) -> QPushButton:
        button = QPushButton(text)
        button.setObjectName(object_name)
        button.setProperty("filter", True)
        button.setCheckable(True)
        return button

    def closeEvent(self, event: Any) -> None:
        # Never start a queued listing after closing. A listing still running is a daemon
        # Python thread whose result is dropped, so closing need not wait for it.
        self._pending_models_request = None
        if self._startup_thread is not None and not self._startup_thread.wait(5000):
            # Destroying a running QThread aborts the process; wait for the probes.
            event.ignore()
            self.statusBar().showMessage("Setup checks are still finishing. Close again shortly.")
            return
        if self._action_thread is not None:
            event.ignore()
            self.statusBar().showMessage(
                "A safe copy, promotion, or setup repair is still running. Close after it finishes."
            )
            return
        if self._thread is not None:
            self.cancel_pipeline()
            self._thread.quit()
            if not self._thread.wait(3000):
                event.ignore()
                self.statusBar().showMessage(
                    "Pipeline is still stopping safely; close again after it reaches a boundary."
                )
                return
        self._models_closed = True
        event.accept()
