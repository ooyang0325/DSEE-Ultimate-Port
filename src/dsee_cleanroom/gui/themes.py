"""Dark Studio and Clean Light Qt6 QSS themes."""

from __future__ import annotations

DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #0f1117;
    color: #e6eaf2;
    font-family: "Segoe UI", "Microsoft JhengHei UI", "PingFang TC", "Noto Sans CJK TC", sans-serif;
    font-size: 13px;
}
QWidget {
    color: #e6eaf2;
}
QFrame#HeaderCard, QFrame#TopStrip, QFrame#TransportCard {
    background-color: #161a24;
    border: 1px solid #262c3d;
    border-radius: 10px;
}
QLabel#AppTitle {
    font-size: 18px;
    font-weight: 700;
    color: #f4f7ff;
}
QLabel#AppSubtitle {
    font-size: 12px;
    color: #8f9bb3;
}
QLabel#StatusPillOk {
    background-color: #123326;
    color: #4ade80;
    border: 1px solid #1f5c41;
    border-radius: 10px;
    padding: 3px 10px;
    font-weight: 600;
    font-size: 12px;
}
QLabel#StatusPillWarn {
    background-color: #382414;
    color: #fbbf24;
    border: 1px solid #6b441f;
    border-radius: 10px;
    padding: 3px 10px;
    font-weight: 600;
    font-size: 12px;
}
QLabel#HwBadge {
    background-color: #182742;
    color: #60a5fa;
    border: 1px solid #284270;
    border-radius: 10px;
    padding: 3px 10px;
    font-weight: 600;
    font-size: 12px;
}
QGroupBox {
    background-color: #151923;
    border: 1px solid #252b3b;
    border-radius: 8px;
    margin-top: 14px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #cbd5e1;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 6px;
    color: #7dd3fc;
}
QPushButton {
    background-color: #212736;
    color: #e6eaf2;
    border: 1px solid #323a4f;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #2a3245;
    border-color: #4b5878;
}
QPushButton:pressed {
    background-color: #1a202d;
}
QPushButton:disabled {
    background-color: #171b24;
    color: #5b6478;
    border-color: #232836;
}
QPushButton#PrimaryButton {
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #3b82f6;
    font-weight: 700;
    padding: 8px 18px;
}
QPushButton#PrimaryButton:hover {
    background-color: #3b82f6;
}
QPushButton#PrimaryButton:disabled {
    background-color: #1e335c;
    color: #7c93bd;
    border-color: #233d6e;
}
QPushButton#DangerButton {
    background-color: #7f1d1d;
    color: #fecaca;
    border: 1px solid #991b1b;
}
QPushButton#DangerButton:hover {
    background-color: #991b1b;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {
    background-color: #0e1118;
    color: #e6eaf2;
    border: 1px solid #2b3245;
    border-radius: 6px;
    padding: 5px 8px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #3b82f6;
}
QComboBox QAbstractItemView {
    background-color: #161a24;
    color: #e6eaf2;
    selection-background-color: #2563eb;
    border: 1px solid #323a4f;
}
QTableWidget {
    background-color: #12151e;
    alternate-background-color: #161a25;
    gridline-color: #222838;
    border: 1px solid #252b3b;
    border-radius: 8px;
    selection-background-color: #1e3a6d;
    selection-color: #ffffff;
}
QHeaderView::section {
    background-color: #191e2b;
    color: #94a3b8;
    padding: 6px 8px;
    border: none;
    border-bottom: 1px solid #2a3142;
    font-weight: 600;
}
QTabWidget::pane {
    border: 1px solid #252b3b;
    border-radius: 8px;
    background-color: #131722;
}
QTabBar::tab {
    background-color: #171c28;
    color: #94a3b8;
    padding: 7px 14px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 3px;
}
QTabBar::tab:selected {
    background-color: #232b3e;
    color: #f8fafc;
    font-weight: 600;
}
QProgressBar {
    background-color: #0d1017;
    border: 1px solid #262e40;
    border-radius: 5px;
    text-align: center;
    color: #e2e8f0;
    font-size: 11px;
    min-height: 16px;
}
QProgressBar::chunk {
    background-color: #3b82f6;
    border-radius: 4px;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
QCheckBox {
    spacing: 7px;
}
QSplitter::handle {
    background-color: #222838;
    width: 4px;
}
"""

LIGHT_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #f3f5f9;
    color: #1e293b;
    font-family: "Segoe UI", "Microsoft JhengHei UI", "PingFang TC", "Noto Sans CJK TC", sans-serif;
    font-size: 13px;
}
QWidget {
    color: #1e293b;
}
QFrame#HeaderCard, QFrame#TopStrip, QFrame#TransportCard {
    background-color: #ffffff;
    border: 1px solid #dbe2ee;
    border-radius: 10px;
}
QLabel#AppTitle {
    font-size: 18px;
    font-weight: 700;
    color: #0f172a;
}
QLabel#AppSubtitle {
    font-size: 12px;
    color: #64748b;
}
QLabel#StatusPillOk {
    background-color: #dcfce7;
    color: #166534;
    border: 1px solid #86efac;
    border-radius: 10px;
    padding: 3px 10px;
    font-weight: 600;
    font-size: 12px;
}
QLabel#StatusPillWarn {
    background-color: #fef3c7;
    color: #92400e;
    border: 1px solid #fcd34d;
    border-radius: 10px;
    padding: 3px 10px;
    font-weight: 600;
    font-size: 12px;
}
QLabel#HwBadge {
    background-color: #dbeafe;
    color: #1d4ed8;
    border: 1px solid #93c5fd;
    border-radius: 10px;
    padding: 3px 10px;
    font-weight: 600;
    font-size: 12px;
}
QGroupBox {
    background-color: #ffffff;
    border: 1px solid #dbe2ee;
    border-radius: 8px;
    margin-top: 14px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #334155;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 6px;
    color: #2563eb;
}
QPushButton {
    background-color: #f8fafc;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #eff6ff;
    border-color: #60a5fa;
}
QPushButton#PrimaryButton {
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #1d4ed8;
    font-weight: 700;
    padding: 8px 18px;
}
QPushButton#PrimaryButton:hover {
    background-color: #1d4ed8;
}
QPushButton#DangerButton {
    background-color: #fee2e2;
    color: #991b1b;
    border: 1px solid #fca5a5;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 8px;
}
QTableWidget {
    background-color: #ffffff;
    alternate-background-color: #f8fafc;
    gridline-color: #e2e8f0;
    border: 1px solid #dbe2ee;
    border-radius: 8px;
    selection-background-color: #dbeafe;
    selection-color: #0f172a;
}
QHeaderView::section {
    background-color: #f1f5f9;
    color: #475569;
    padding: 6px 8px;
    border: none;
    border-bottom: 1px solid #cbd5e1;
    font-weight: 600;
}
QTabWidget::pane {
    border: 1px solid #dbe2ee;
    border-radius: 8px;
    background-color: #ffffff;
}
QTabBar::tab {
    background-color: #e2e8f0;
    color: #475569;
    padding: 7px 14px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 3px;
}
QTabBar::tab:selected {
    background-color: #ffffff;
    color: #0f172a;
    font-weight: 600;
}
QProgressBar {
    background-color: #e2e8f0;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    text-align: center;
    color: #0f172a;
    font-size: 11px;
    min-height: 16px;
}
QProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 4px;
}
QScrollArea {
    border: none;
    background-color: transparent;
}
"""
