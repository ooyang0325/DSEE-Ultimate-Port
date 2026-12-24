"""Hallmark Ribbon (two-in-the-morning / dawn) x Apple HIG concentric token-driven Qt themes.

All typography uses DPI-aware point (`pt`) sizes â€” never raw `px` â€” for crisp Windows/macOS HiDPI rendering.
Concentric radius scale (Apple HIG: R_inner = R_outer - padding):
  - Outer drop zone / dialog containers: 16px / 14px
  - Segmented outer track: 10px (3px padding -> 7px inner active segment)
  - Standard controls (inputs, selects, toolbar buttons): 8px
  - Capsules (primary CTA, status pills, toggles): height / 2
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThemeTokens:
    name: str
    paper: str
    paper_2: str
    paper_3: str
    surface_hover: str
    rule: str
    rule_strong: str
    ink: str
    ink_2: str
    muted: str
    accent: str
    accent_hover: str
    accent_ink: str
    accent_soft: str
    ok: str
    ok_bg: str
    warn: str
    warn_bg: str
    err: str
    err_bg: str


DARK_TOKENS = ThemeTokens(
    name="dark",
    paper="#0b0e14",          # Ribbon two-in-the-morning blue-black night
    paper_2="#11151f",        # Inspector rail & subtle surface step
    paper_3="#171c29",        # Recessed control / segmented track
    surface_hover="#1d2434",  # Quiet hover
    rule="#1e2534",           # 1px hairline rule
    rule_strong="#2c3549",    # Focused / active border
    ink="#ebe8e0",            # Warm parchment ink
    ink_2="#c8cdd8",          # Secondary ink
    muted="#7d879b",          # Quiet labels & metadata
    accent="#d9a45b",         # Ribbon lit amber / Hi-Res gold
    accent_hover="#e4b572",
    accent_ink="#18120a",
    accent_soft="rgba(217, 164, 91, 0.14)",
    ok="#52b788",
    ok_bg="rgba(82, 183, 136, 0.13)",
    warn="#d9a45b",
    warn_bg="rgba(217, 164, 91, 0.14)",
    err="#e06c75",
    err_bg="rgba(224, 108, 117, 0.14)",
)

LIGHT_TOKENS = ThemeTokens(
    name="light",
    paper="#f7f5f0",          # Ribbon dawn warm off-white
    paper_2="#efece4",        # Inspector rail
    paper_3="#e6e2d8",        # Recessed segmented track
    surface_hover="#dfd9cc",
    rule="#dfd9cd",
    rule_strong="#c7c0b2",
    ink="#1d1c19",
    ink_2="#3a3832",
    muted="#706b61",
    accent="#226870",         # Ribbon chromatic teal
    accent_hover="#2a7b84",
    accent_ink="#f9f8f4",
    accent_soft="rgba(34, 104, 112, 0.12)",
    ok="#1f7a54",
    ok_bg="rgba(31, 122, 84, 0.11)",
    warn="#a86814",
    warn_bg="rgba(168, 104, 20, 0.12)",
    err="#b83b44",
    err_bg="rgba(184, 59, 68, 0.11)",
)


def build_stylesheet(tk: ThemeTokens) -> str:
    return f"""
QMainWindow, QDialog {{
    background-color: {tk.paper};
    color: {tk.ink};
}}
QWidget {{
    color: {tk.ink};
}}

/* ---- Flat hairline architecture (zero nested cards) ---- */
QFrame#TopBar {{
    background-color: {tk.paper};
    border: none;
    border-bottom: 1px solid {tk.rule};
}}
QFrame#TransportBar {{
    background-color: {tk.paper};
    border: none;
    border-top: 1px solid {tk.rule};
}}
QFrame#InspectorRail, QWidget#InspectorPane, QWidget#TabPane {{
    background-color: {tk.paper_2};
}}
QFrame#InspectorRail {{
    border: none;
    border-left: 1px solid {tk.rule};
}}
QScrollArea, QScrollArea > QWidget > QWidget {{
    background-color: {tk.paper_2};
    border: none;
}}
QFrame#Hairline {{
    background-color: {tk.rule};
    max-height: 1px;
    min-height: 1px;
    border: none;
}}

/* ---- Typography (point sizes for sharp HiDPI Windows/macOS rendering) ---- */
QLabel#BrandTitle {{
    font-size: 11.5pt;
    font-weight: 600;
    color: {tk.ink};
}}
QLabel#SectionTitle {{
    font-size: 8.5pt;
    font-weight: 600;
    color: {tk.muted};
}}
QLabel#FieldLabel {{
    font-size: 9.5pt;
    color: {tk.ink_2};
}}
QLabel#MutedText {{
    font-size: 9pt;
    color: {tk.muted};
}}
QLabel#DropTitle {{
    font-size: 10.5pt;
    font-weight: 500;
    color: {tk.ink_2};
}}

/* ---- Capsule Status & Hardware Pills (30px height -> 15px capsule radius) ---- */
QPushButton#WeightsPillOk {{
    background-color: {tk.ok_bg};
    color: {tk.ok};
    border: 1px solid transparent;
    border-radius: 15px;
    padding: 0px 13px;
    min-height: 30px;
    max-height: 30px;
    font-size: 9pt;
    font-weight: 600;
}}
QPushButton#WeightsPillOk:hover {{
    border-color: {tk.ok};
}}
QPushButton#WeightsPillWarn {{
    background-color: {tk.warn_bg};
    color: {tk.warn};
    border: 1px solid transparent;
    border-radius: 15px;
    padding: 0px 13px;
    min-height: 30px;
    max-height: 30px;
    font-size: 9pt;
    font-weight: 600;
}}
QPushButton#WeightsPillWarn:hover {{
    border-color: {tk.warn};
}}
QFrame#HwPill {{
    background-color: {tk.paper_2};
    border: 1px solid {tk.rule};
    border-radius: 15px;
    min-height: 28px;
    max-height: 30px;
}}
QLabel#HwPillText {{
    color: {tk.ink_2};
    font-size: 9pt;
    font-weight: 500;
}}

/* ---- Buttons (Apple HIG 8px controls, 17px capsule primary CTA) ---- */
QPushButton {{
    background-color: transparent;
    color: {tk.ink};
    border: 1px solid {tk.rule_strong};
    border-radius: 8px;
    padding: 5px 12px;
    min-height: 20px;
    font-size: 9.5pt;
    font-weight: 500;
}}
QPushButton:hover {{
    background-color: {tk.surface_hover};
}}
QPushButton:pressed {{
    background-color: {tk.paper_3};
}}
QPushButton:disabled {{
    color: {tk.muted};
    border-color: {tk.rule};
    background-color: transparent;
}}

QPushButton#GhostBtn {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 5px 10px;
    color: {tk.ink_2};
}}
QPushButton#GhostBtn:hover {{
    background-color: {tk.surface_hover};
    color: {tk.ink};
}}
QPushButton#GhostBtn:disabled {{
    color: {tk.muted};
    background-color: transparent;
}}

QPushButton#IconBtn {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 0px;
    min-width: 30px;
    max-width: 30px;
    min-height: 30px;
    max-height: 30px;
}}
QPushButton#IconBtn:hover {{
    background-color: {tk.surface_hover};
}}

QPushButton#DropActionBtn {{
    background-color: {tk.paper_2};
    color: {tk.ink};
    border: 1px solid {tk.rule_strong};
    border-radius: 10px;
    padding: 7px 16px;
    font-size: 9.5pt;
    font-weight: 500;
}}
QPushButton#DropActionBtn:hover {{
    background-color: {tk.surface_hover};
    border-color: {tk.accent};
}}

QPushButton#PrimaryBtn {{
    background-color: {tk.accent};
    color: {tk.accent_ink};
    border: none;
    border-radius: 17px;
    padding: 7px 22px;
    min-height: 20px;
    font-size: 9.5pt;
    font-weight: 600;
}}
QPushButton#PrimaryBtn:hover {{
    background-color: {tk.accent_hover};
}}
QPushButton#PrimaryBtn:disabled {{
    background-color: {tk.paper_3};
    color: {tk.muted};
}}

QPushButton#DisclosureBtn {{
    background-color: transparent;
    border: none;
    border-radius: 6px;
    padding: 4px 2px;
    text-align: left;
    font-size: 9pt;
    font-weight: 600;
    color: {tk.muted};
}}
QPushButton#DisclosureBtn:hover {{
    color: {tk.ink};
}}

/* ---- Apple HIG Concentric Segmented Control (10px outer, 3px pad -> 7px inner) ---- */
QFrame#SegmentedControl {{
    background-color: {tk.paper_3};
    border: 1px solid {tk.rule};
    border-radius: 10px;
}}
QPushButton#SegmentBtn {{
    background-color: transparent;
    color: {tk.muted};
    border: none;
    border-radius: 7px;
    padding: 3px 10px;
    min-height: 18px;
    font-size: 9pt;
    font-weight: 500;
}}
QPushButton#SegmentBtn:hover {{
    color: {tk.ink};
}}
QPushButton#SegmentBtn:checked {{
    background-color: {tk.paper};
    color: {tk.ink};
    font-weight: 600;
}}

/* ---- Inputs (8px radius, quiet border, accent focus) ---- */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: {tk.paper};
    color: {tk.ink};
    border: 1px solid {tk.rule_strong};
    border-radius: 8px;
    padding: 5px 10px;
    min-height: 19px;
    font-size: 9.5pt;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {tk.accent};
}}
QLineEdit:disabled, QComboBox:disabled {{
    color: {tk.muted};
    background-color: {tk.paper_2};
    border-color: {tk.rule};
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox QAbstractItemView {{
    background-color: {tk.paper_2};
    color: {tk.ink};
    border: 1px solid {tk.rule_strong};
    border-radius: 10px;
    padding: 4px;
    selection-background-color: {tk.accent_soft};
    selection-color: {tk.ink};
    outline: none;
}}
QPlainTextEdit {{
    background-color: {tk.paper};
    color: {tk.ink_2};
    border: 1px solid {tk.rule};
    border-radius: 10px;
    padding: 8px;
    font-family: "Cascadia Mono", "Consolas", "JetBrains Mono", monospace;
    font-size: 8.5pt;
}}

/* ---- Borderless Hairline Queue Table ---- */
QTableWidget {{
    background-color: {tk.paper};
    alternate-background-color: {tk.paper};
    border: none;
    gridline-color: transparent;
    selection-background-color: {tk.accent_soft};
    selection-color: {tk.ink};
    outline: none;
    font-size: 9.5pt;
}}
QTableWidget::item {{
    padding: 6px 10px;
    border-bottom: 1px solid {tk.rule};
}}
QHeaderView::section {{
    background-color: {tk.paper};
    color: {tk.muted};
    padding: 7px 10px;
    border: none;
    border-bottom: 1px solid {tk.rule};
    font-size: 8.5pt;
    font-weight: 600;
    text-align: left;
}}

/* ---- Underline Inspector Tabs (no chunky tab boxes) ---- */
QTabWidget::pane {{
    border: none;
    background-color: {tk.paper_2};
}}
QTabBar {{
    background-color: {tk.paper_2};
    border-bottom: 1px solid {tk.rule};
}}
QTabBar::tab {{
    background-color: transparent;
    color: {tk.muted};
    padding: 10px 14px;
    border: none;
    border-bottom: 2px solid transparent;
    font-size: 9.5pt;
    font-weight: 500;
}}
QTabBar::tab:hover {{
    color: {tk.ink};
}}
QTabBar::tab:selected {{
    color: {tk.ink};
    font-weight: 600;
    border-bottom: 2px solid {tk.accent};
}}

/* ---- Slim Capsule Progress Bars ---- */
QProgressBar#ThinProgress {{
    background-color: {tk.rule};
    border: none;
    border-radius: 0px;
    max-height: 3px;
    min-height: 3px;
}}
QProgressBar#ThinProgress::chunk {{
    background-color: {tk.accent};
}}
QProgressBar#RowProgress {{
    background-color: {tk.paper_3};
    border: none;
    border-radius: 3px;
    max-height: 6px;
    min-height: 6px;
}}
QProgressBar#RowProgress::chunk {{
    background-color: {tk.accent};
    border-radius: 3px;
}}

/* ---- Minimal Scrollbars ---- */
QScrollBar:vertical {{
    background: transparent;
    width: 7px;
    margin: 2px 0;
}}
QScrollBar::handle:vertical {{
    background: {tk.rule_strong};
    border-radius: 3px;
    min-height: 28px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 7px;
    margin: 0 2px;
}}
QScrollBar::handle:horizontal {{
    background: {tk.rule_strong};
    border-radius: 3px;
    min-width: 28px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical,
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: none;
    height: 0px;
    width: 0px;
}}
"""
