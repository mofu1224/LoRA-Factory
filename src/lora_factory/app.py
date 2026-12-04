"""Desktop entry point for LoRA Factory."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from importlib import import_module
from typing import TYPE_CHECKING, cast

from lora_factory.qt_runtime import prepare_qt_runtime
from lora_factory.util.portable_environment import configure_process_environment

configure_process_environment()
prepare_qt_runtime()

if TYPE_CHECKING:
    from lora_factory.gui.contracts import ApplicationController
    from lora_factory.gui.main_window import MainWindow


def create_default_controller() -> ApplicationController:
    """Load Application Services lazily so setup failures never crash the GUI launcher."""

    try:
        services = import_module("lora_factory.application.service")
        controller_type = services.LoRAFactoryController
        return cast("ApplicationController", controller_type())
    except Exception as error:
        from lora_factory.gui.contracts import UnavailableController

        return UnavailableController(
            f"Application Services could not be initialized. {type(error).__name__}: {error}"
        )


def create_window(
    controller: ApplicationController | None = None,
    *,
    background_startup: bool = False,
) -> MainWindow:
    """Construct a window with an injectable controller for tests and packaging."""

    from lora_factory.gui.main_window import MainWindow

    return MainWindow(
        controller or create_default_controller(),
        background_startup=background_startup,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the native desktop application."""

    from PySide6.QtWidgets import QApplication

    arguments = list(argv) if argv is not None else sys.argv
    application = QApplication.instance() or QApplication(arguments)
    application.setApplicationName("LoRA Factory")
    application.setOrganizationName("LoRA Factory")
    # Show the window first; setup and GPU probes run on a worker thread.
    window = create_window(background_startup=True)
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
