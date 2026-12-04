"""Monochrome light/dark design tokens and the shared widget stylesheet.

Colors are defined once per role and applied to every page through a single
stylesheet, so pages never hard-code colors.  State (error, success, busy,
selected) is conveyed by text, borders, and weight as well as tone, so nothing
depends on hue alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QKeyEvent, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QToolButton, QWidget

ThemeName = Literal["light", "dark"]


@dataclass(frozen=True, slots=True)
class ThemePalette:
    name: ThemeName
    background: str
    surface: str
    text: str
    muted: str
    border: str
    subtle: str
    primary: str
    primary_text: str
    primary_hover: str
    strong_border: str


LIGHT = ThemePalette(
    name="light",
    background="#FAFAFA",
    surface="#FFFFFF",
    text="#1A1A1A",
    muted="#666666",
    border="#E5E5E5",
    subtle="#EDEDED",
    primary="#1A1A1A",
    primary_text="#FFFFFF",
    primary_hover="#333333",
    strong_border="#1A1A1A",
)
DARK = ThemePalette(
    name="dark",
    background="#181818",
    surface="#222222",
    text="#EEEEEE",
    muted="#AAAAAA",
    border="#404040",
    subtle="#303030",
    primary="#EEEEEE",
    primary_text="#181818",
    primary_hover="#CCCCCC",
    strong_border="#EEEEEE",
)
PALETTES: dict[ThemeName, ThemePalette] = {"light": LIGHT, "dark": DARK}


def normalize_theme(value: object) -> ThemeName:
    return "dark" if str(value).casefold() == "dark" else "light"


def build_stylesheet(palette: ThemePalette) -> str:
    """Return the complete stylesheet for one theme."""

    p = palette
    return f"""
QWidget {{
    background: {p.background};
    color: {p.text};
    font-size: 13px;
}}
QMainWindow, QStatusBar {{ background: {p.background}; }}
QStatusBar {{ border-top: 1px solid {p.border}; color: {p.muted}; }}
QFrame#topBar {{ background: {p.background}; border-bottom: 1px solid {p.border}; }}
QFrame#projectRail {{ background: {p.background}; border-right: 1px solid {p.border}; }}
QLabel#brand {{ font-size: 16px; font-weight: 700; padding: 0 12px 0 4px; }}
QLabel[role="title"] {{ font-size: 28px; font-weight: 400; padding: 4px 0 2px 0; }}
QLabel[role="section"] {{
    font-size: 14px; font-weight: 700; padding-top: 14px;
    border-top: 1px solid {p.border};
}}
QLabel[role="muted"] {{ color: {p.muted}; font-size: 12px; }}
QLabel[role="error"] {{ color: {p.text}; font-weight: 700; }}
QLabel[role="success"] {{ color: {p.text}; }}
QLabel[role="summary"] {{
    background: {p.surface}; border: 1px solid {p.border}; padding: 10px;
    font-family: "Cascadia Mono", "Consolas", monospace; font-size: 12px;
}}
QPushButton, QToolButton {{
    background: {p.surface}; color: {p.text};
    border: 1px solid {p.border}; border-radius: 2px; padding: 6px 12px;
}}
QPushButton:hover, QToolButton:hover {{ background: {p.subtle}; border-color: {p.muted}; }}
QPushButton:focus, QToolButton:focus {{ border: 2px solid {p.strong_border}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {p.muted}; background: {p.background}; }}
QPushButton[primary="true"] {{
    background: {p.primary}; color: {p.primary_text}; border: 1px solid {p.primary};
    font-weight: 700; padding: 8px 18px;
}}
QPushButton[primary="true"]:hover {{ background: {p.primary_hover}; }}
QPushButton[primary="true"]:disabled {{
    background: {p.subtle}; color: {p.muted}; border-color: {p.border};
}}
QPushButton[nav="true"] {{
    background: transparent; border: 0; border-bottom: 2px solid transparent;
    border-radius: 0; padding: 10px 12px; color: {p.muted};
}}
QPushButton[nav="true"]:hover {{ color: {p.text}; }}
QPushButton[nav="true"]:checked {{
    color: {p.text}; font-weight: 700; border-bottom: 2px solid {p.strong_border};
}}
QPushButton[filter="true"] {{ border: 1px solid {p.border}; padding: 4px 8px; font-size: 12px; }}
QPushButton[filter="true"]:checked {{ background: {p.subtle}; font-weight: 700; }}
QToolButton#themeToggle {{ min-width: 40px; min-height: 40px; padding: 0; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
    background: {p.surface}; color: {p.text};
    border: 1px solid {p.border}; border-radius: 2px; padding: 6px 8px;
    selection-background-color: {p.primary}; selection-color: {p.primary_text};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QPlainTextEdit:focus, QTextEdit:focus {{ border: 2px solid {p.strong_border}; }}
QComboBox QAbstractItemView {{
    background: {p.surface}; color: {p.text}; border: 1px solid {p.border};
    selection-background-color: {p.subtle}; selection-color: {p.text};
}}
QListWidget, QTableWidget, QTableView {{
    background: {p.surface}; color: {p.text}; border: 1px solid {p.border};
    gridline-color: {p.border}; alternate-background-color: {p.background};
}}
QListWidget::item:selected, QTableWidget::item:selected {{
    background: {p.subtle}; color: {p.text};
}}
QHeaderView::section {{
    background: {p.background}; color: {p.muted}; border: 0;
    border-bottom: 1px solid {p.border}; padding: 6px; font-weight: 700;
}}
QGroupBox {{
    border: 0; border-top: 1px solid {p.border}; margin-top: 18px; padding-top: 12px;
    font-weight: 700;
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 0; padding: 0 4px 0 0; }}
QCheckBox::indicator {{
    width: 14px; height: 14px; border: 1px solid {p.muted}; background: {p.surface};
}}
QCheckBox::indicator:checked {{ background: {p.primary}; border-color: {p.primary}; }}
QProgressBar {{
    background: {p.subtle}; border: 1px solid {p.border}; border-radius: 2px;
    text-align: center; color: {p.text}; min-height: 16px;
}}
QProgressBar::chunk {{ background: {p.primary}; }}
QFrame#dropZone {{
    background: {p.surface}; border: 2px dashed {p.border}; border-radius: 2px;
}}
QFrame#dropZone[dragActive="true"] {{ border: 2px dashed {p.strong_border}; }}
QFrame#dropZone QLabel {{ background: transparent; }}
QLabel#dropZoneTitle {{ font-size: 16px; font-weight: 700; }}
QScrollArea {{ border: 0; }}
QScrollBar:vertical {{ background: {p.background}; width: 10px; }}
QScrollBar::handle:vertical {{ background: {p.border}; min-height: 24px; }}
QDialog {{ background: {p.surface}; }}
QToolTip {{ background: {p.surface}; color: {p.text}; border: 1px solid {p.border}; }}
"""


def qt_palette(palette: ThemePalette) -> QPalette:
    """Native palette so non-stylesheet parts (file dialogs, menus) follow the theme."""

    result = QPalette()
    roles = {
        QPalette.ColorRole.Window: palette.background,
        QPalette.ColorRole.WindowText: palette.text,
        QPalette.ColorRole.Base: palette.surface,
        QPalette.ColorRole.AlternateBase: palette.background,
        QPalette.ColorRole.Text: palette.text,
        QPalette.ColorRole.Button: palette.surface,
        QPalette.ColorRole.ButtonText: palette.text,
        QPalette.ColorRole.Highlight: palette.primary,
        QPalette.ColorRole.HighlightedText: palette.primary_text,
        QPalette.ColorRole.ToolTipBase: palette.surface,
        QPalette.ColorRole.ToolTipText: palette.text,
        QPalette.ColorRole.PlaceholderText: palette.muted,
        # Rich-text links (model-card links) stay readable in both themes; they keep
        # their underline, so they are still recognisable without a hue.
        QPalette.ColorRole.Link: palette.text,
        QPalette.ColorRole.LinkVisited: palette.muted,
    }
    for role, color in roles.items():
        result.setColor(role, QColor(color))
    return result


def apply_theme(widget: QWidget, name: ThemeName) -> ThemePalette:
    palette = PALETTES[name]
    native = qt_palette(palette)
    app = QApplication.instance()
    if isinstance(app, QApplication):
        # Style-sheet-polished widgets rebuild their palette from the application
        # palette, so roles QSS cannot set (rich-text link colours, dialogs) must
        # live there too.
        app.setPalette(native)
    widget.setPalette(native)
    widget.setStyleSheet(build_stylesheet(palette))
    return palette


def set_role(widget: QWidget, role: str) -> None:
    """Assign a stylesheet role and re-polish so a role change is visible immediately."""

    widget.setProperty("role", role)
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)


def _line_icon(kind: Literal["moon", "sun"], color: str, size: int = 20) -> QIcon:
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.setDevicePixelRatio(2.0)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color))
    pen.setWidthF(1.6)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    center = QPointF(size / 2, size / 2)
    if kind == "sun":
        painter.drawEllipse(center, size * 0.2, size * 0.2)
        for index in range(8):
            painter.save()
            painter.translate(center)
            painter.rotate(index * 45)
            painter.drawLine(QPointF(0, size * 0.32), QPointF(0, size * 0.44))
            painter.restore()
    else:
        outer = QPainterPath()
        outer.addEllipse(QRectF(size * 0.14, size * 0.14, size * 0.72, size * 0.72))
        bite = QPainterPath()
        bite.addEllipse(QRectF(size * 0.36, size * 0.04, size * 0.6, size * 0.6))
        painter.drawPath(outer.subtracted(bite))
    painter.end()
    return QIcon(pixmap)


class ThemeToggleButton(QToolButton):
    """42 px toggle: moon in light mode (go dark), sun in dark mode (go light)."""

    theme_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("themeToggle")
        self.setCheckable(True)
        self.setFixedSize(42, 42)
        self.setIconSize(QSize(20, 20))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.clicked.connect(self._emit_request)
        self.set_theme("light")

    @property
    def theme(self) -> ThemeName:
        return "dark" if self.isChecked() else "light"

    def set_theme(self, name: ThemeName) -> None:
        palette = PALETTES[name]
        self.blockSignals(True)
        self.setChecked(name == "dark")
        self.blockSignals(False)
        target = "light" if name == "dark" else "dark"
        self.setIcon(_line_icon("sun" if name == "dark" else "moon", palette.text))
        label = f"Switch to {target} theme"
        self.setToolTip(label)
        self.setAccessibleName(label)
        self.setAccessibleDescription(f"Current theme: {name}. Toggle with Enter or Space.")

    def _emit_request(self) -> None:
        self.theme_requested.emit(self.theme)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
            event.accept()
            return
        super().keyPressEvent(event)
