"""PyQt6 GUI for PhotoGrouper."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageOps
from PyQt6.QtCore import (
    QAbstractListModel,
    QModelIndex,
    QObject,
    QPoint,
    QRect,
    QRunnable,
    QSize,
    Qt,
    QThread,
    QThreadPool,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QAction,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QImageReader,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListView,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QStatusBar,
    QStyledItemDelegate,
    QStyle,
    QVBoxLayout,
    QWidget,
)
from send2trash import send2trash

from .grouper import GroupedPhoto, PhotoGroup, SortMode, group_photos
from .scanner import PhotoRecord, scan_folder

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass


DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #13161d;
    color: #e5e9f0;
    font-family: "Inter", "Noto Sans", "Segoe UI", sans-serif;
    font-size: 13px;
}
QFrame#ToolbarFrame {
    background-color: #1a1e28;
    border-bottom: 1px solid #2a3040;
}
QFrame#PanelFrame {
    background-color: #171b24;
    border: 1px solid #262c3b;
    border-radius: 8px;
}
QPushButton {
    background-color: #242a38;
    color: #e5e9f0;
    border: 1px solid #333b4f;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #2e3648;
    border-color: #4b5675;
}
QPushButton:pressed {
    background-color: #1e2330;
}
QPushButton:disabled {
    color: #6b7280;
    background-color: #1b1f29;
    border-color: #252a36;
}
QPushButton#PrimaryBtn {
    background-color: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#PrimaryBtn:hover {
    background-color: #1d4ed8;
}
QPushButton#DangerBtn {
    background-color: #7f1d1d;
    border-color: #b91c1c;
    color: #fee2e2;
    font-weight: 600;
}
QPushButton#DangerBtn:hover {
    background-color: #991b1b;
    border-color: #dc2626;
}
QPushButton#DangerBtn:disabled {
    background-color: #261c20;
    border-color: #3b262a;
    color: #6b5257;
}
QComboBox {
    background-color: #242a38;
    border: 1px solid #333b4f;
    border-radius: 6px;
    padding: 5px 10px;
    min-width: 135px;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #1e2330;
    border: 1px solid #333b4f;
    selection-background-color: #2563eb;
}
QListView {
    background-color: #151922;
    border: none;
    outline: none;
}
QScrollBar:vertical {
    background: #151922;
    width: 10px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #2f3646;
    border-radius: 5px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #434d63;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QSlider::groove:horizontal {
    height: 5px;
    background: #2a3040;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #60a5fa;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QProgressBar {
    background-color: #1f2430;
    border: 1px solid #2e3547;
    border-radius: 4px;
    text-align: center;
    height: 16px;
    font-size: 11px;
}
QProgressBar::chunk {
    background-color: #3b82f6;
    border-radius: 3px;
}
QStatusBar {
    background-color: #181c26;
    border-top: 1px solid #2a3040;
    color: #9ca3af;
}
"""


def format_size(num_bytes: int) -> str:
    """Human-readable file size."""
    val = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(val)} B"
            return f"{val:.2f} {unit}" if val < 100 else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{num_bytes} B"


def load_qimage(path: str, max_side: Optional[int] = None) -> QImage:
    """Load an image into QImage with EXIF rotation, falling back to Pillow for HEIC/etc."""
    reader = QImageReader(path)
    reader.setAutoTransform(True)
    if max_side is not None and reader.canRead():
        sz = reader.size()
        if sz.isValid() and max(sz.width(), sz.height()) > max_side:
            scaled = sz.scaled(max_side, max_side, Qt.AspectRatioMode.KeepAspectRatio)
            reader.setScaledSize(scaled)
    img = reader.read()
    if not img.isNull():
        return img

    # Pillow fallback (e.g., HEIC, AVIF, uncommon formats)
    try:
        with Image.open(path) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGBA")
            if max_side is not None:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            data = im.tobytes("raw", "RGBA")
            qimg = QImage(data, im.width, im.height, im.width * 4, QImage.Format.Format_RGBA8888)
            return qimg.copy()
    except Exception:
        return QImage()


# ---------------------------------------------------------------------------
# Background workers (Scan + Thumbnails)
# ---------------------------------------------------------------------------


class ScanWorker(QThread):
    progress = pyqtSignal(int, int, str)
    finished_scan = pyqtSignal(list, bool)
    failed = pyqtSignal(str)

    def __init__(self, folder: Path, recursive: bool) -> None:
        super().__init__()
        self._folder = folder
        self._recursive = recursive
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            records = scan_folder(
                self._folder,
                recursive=self._recursive,
                progress_cb=lambda cur, tot, msg: self.progress.emit(cur, tot, msg),
                cancel_check=lambda: self._cancelled,
            )
            self.finished_scan.emit(records, self._cancelled)
        except Exception as exc:
            self.failed.emit(str(exc))


class _ThumbSignals(QObject):
    ready = pyqtSignal(str, QImage)


class _ThumbTask(QRunnable):
    def __init__(self, path: str, signals: _ThumbSignals) -> None:
        super().__init__()
        self.path = path
        self.signals = signals

    def run(self) -> None:
        qimg = load_qimage(self.path, max_side=160)
        if not qimg.isNull():
            self.signals.ready.emit(self.path, qimg)


# ---------------------------------------------------------------------------
# List Model & Delegate for Groups + Photos
# ---------------------------------------------------------------------------


@dataclass
class ListRow:
    kind: str  # "header" | "photo"
    group_id: int
    group_title: str = ""
    group_meta: str = ""
    group_badge: str = ""
    item: Optional[GroupedPhoto] = None
    anchor_path: str = ""


class PhotoGroupModel(QAbstractListModel):
    def __init__(self) -> None:
        super().__init__()
        self.rows: List[ListRow] = []
        self.thumbs: Dict[str, QPixmap] = {}
        self._requested: set[str] = set()
        self._pool = QThreadPool()
        self._pool.setMaxThreadCount(4)
        self._thumb_signals = _ThumbSignals()
        self._thumb_signals.ready.connect(self._on_thumb_ready)

    def set_data(
        self,
        groups: List[PhotoGroup],
        singles: List[PhotoRecord],
        show_singles: bool,
    ) -> None:
        self.beginResetModel()
        new_rows: List[ListRow] = []
        for grp in groups:
            new_rows.append(
                ListRow(
                    kind="header",
                    group_id=grp.group_id,
                    group_title=f"Group {grp.group_id}  •  {len(grp.items)} photos",
                    group_meta=(
                        f"Largest {format_size(grp.max_size_bytes)}  •  "
                        f"Total {format_size(grp.total_size_bytes)}"
                    ),
                    group_badge=grp.summary_reason,
                )
            )
            anchor_path = grp.items[0].record.path
            for gp in grp.items:
                new_rows.append(
                    ListRow(
                        kind="photo",
                        group_id=grp.group_id,
                        item=gp,
                        anchor_path=anchor_path,
                    )
                )

        if show_singles and singles:
            new_rows.append(
                ListRow(
                    kind="header",
                    group_id=-1,
                    group_title=f"Unique Photos  •  {len(singles)} photos",
                    group_meta="Sorted by size descending",
                    group_badge="No match",
                )
            )
            for rec in singles:
                new_rows.append(
                    ListRow(
                        kind="photo",
                        group_id=-1,
                        item=GroupedPhoto(record=rec, similarity=1.0, reason="Unique"),
                        anchor_path=rec.path,
                    )
                )

        self.rows = new_rows
        self.endResetModel()

    def clear(self) -> None:
        self.beginResetModel()
        self.rows.clear()
        self.thumbs.clear()
        self._requested.clear()
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        row = self.rows[index.row()]
        if row.kind == "header":
            return Qt.ItemFlag.ItemIsEnabled
        return Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row = self.rows[index.row()]
        if role == Qt.ItemDataRole.UserRole:
            return row
        if role == Qt.ItemDataRole.DisplayRole:
            return row.item.record.name if row.item else row.group_title
        return None

    def get_thumbnail(self, path: str) -> Optional[QPixmap]:
        if path in self.thumbs:
            return self.thumbs[path]
        if path not in self._requested:
            self._requested.add(path)
            self._pool.start(_ThumbTask(path, self._thumb_signals))
        return None

    def _on_thumb_ready(self, path: str, qimg: QImage) -> None:
        self.thumbs[path] = QPixmap.fromImage(qimg)
        for idx, r in enumerate(self.rows):
            if r.item and r.item.record.path == path:
                model_idx = self.index(idx)
                self.dataChanged.emit(model_idx, model_idx)

    def first_photo_index(self) -> QModelIndex:
        for i, r in enumerate(self.rows):
            if r.kind == "photo":
                return self.index(i)
        return QModelIndex()

    def find_photo_row(self, path: str) -> int:
        for i, r in enumerate(self.rows):
            if r.item and r.item.record.path == path:
                return i
        return -1

    def next_photo_row(self, current_row: int, step: int) -> int:
        n = len(self.rows)
        i = current_row + step
        while 0 <= i < n:
            if self.rows[i].kind == "photo":
                return i
            i += step
        return -1


class PhotoRowDelegate(QStyledItemDelegate):
    HEADER_H = 38
    PHOTO_H = 82

    def __init__(self, model: PhotoGroupModel, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._model = model

    def sizeHint(self, option, index: QModelIndex) -> QSize:
        row: Optional[ListRow] = index.data(Qt.ItemDataRole.UserRole)
        if row and row.kind == "header":
            return QSize(option.rect.width(), self.HEADER_H)
        return QSize(option.rect.width(), self.PHOTO_H)

    def paint(self, painter: QPainter, option, index: QModelIndex) -> None:
        row: Optional[ListRow] = index.data(Qt.ItemDataRole.UserRole)
        if row is None:
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect: QRect = option.rect

        if row.kind == "header":
            self._paint_header(painter, rect, row)
        else:
            is_selected = bool(option.state & QStyle.StateFlag.State_Selected)
            is_hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
            self._paint_photo(painter, rect, row, is_selected, is_hover)

        painter.restore()

    def _paint_header(self, painter: QPainter, rect: QRect, row: ListRow) -> None:
        bg = QColor("#1b2130") if row.group_id != -1 else QColor("#181c26")
        painter.fillRect(rect, bg)
        painter.setPen(QPen(QColor("#2c3448"), 1))
        painter.drawLine(rect.left(), rect.bottom(), rect.right(), rect.bottom())

        title_font = QFont(painter.font())
        title_font.setBold(True)
        title_font.setPointSize(10)
        painter.setFont(title_font)
        painter.setPen(QColor("#93c5fd") if row.group_id != -1 else QColor("#9ca3af"))

        left_x = rect.left() + 12
        painter.drawText(
            QRect(left_x, rect.top(), rect.width() - 24, rect.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            row.group_title,
        )

        meta_font = QFont(painter.font())
        meta_font.setBold(False)
        meta_font.setPointSize(9)
        painter.setFont(meta_font)
        painter.setPen(QColor("#9ca3af"))
        painter.drawText(
            QRect(left_x, rect.top(), rect.width() - 24, rect.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            f"{row.group_meta}  •  {row.group_badge}",
        )

    def _paint_photo(
        self,
        painter: QPainter,
        rect: QRect,
        row: ListRow,
        is_selected: bool,
        is_hover: bool,
    ) -> None:
        item = row.item
        if item is None:
            return
        rec = item.record

        card_rect = rect.adjusted(8, 3, -8, -3)
        if is_selected:
            painter.setBrush(QColor("#24334d"))
            painter.setPen(QPen(QColor("#60a5fa"), 1.5))
        elif is_hover:
            painter.setBrush(QColor("#1d2331"))
            painter.setPen(QPen(QColor("#334155"), 1))
        else:
            painter.setBrush(QColor("#171c26"))
            painter.setPen(QPen(QColor("#232938"), 1))
        painter.drawRoundedRect(card_rect, 7, 7)

        # Thumbnail box
        thumb_size = 64
        thumb_rect = QRect(
            card_rect.left() + 8,
            card_rect.top() + (card_rect.height() - thumb_size) // 2,
            thumb_size,
            thumb_size,
        )
        painter.fillRect(thumb_rect, QColor("#0f1218"))

        pix = self._model.get_thumbnail(rec.path)
        if pix and not pix.isNull():
            scaled = pix.scaled(
                thumb_rect.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            px = thumb_rect.left() + (thumb_rect.width() - scaled.width()) // 2
            py = thumb_rect.top() + (thumb_rect.height() - scaled.height()) // 2
            painter.drawPixmap(px, py, scaled)
        else:
            painter.setPen(QColor("#4b5563"))
            painter.drawText(thumb_rect, Qt.AlignmentFlag.AlignCenter, "...")

        # Text area
        text_left = thumb_rect.right() + 12
        text_right = card_rect.right() - 10
        text_w = max(40, text_right - text_left)

        name_font = QFont(painter.font())
        name_font.setBold(True)
        name_font.setPointSize(10)
        painter.setFont(name_font)
        fm_name = QFontMetrics(name_font)
        elided_name = fm_name.elidedText(rec.name, Qt.TextElideMode.ElideMiddle, text_w)
        painter.setPen(QColor("#f3f4f6"))
        painter.drawText(
            QRect(text_left, card_rect.top() + 8, text_w, 22),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            elided_name,
        )

        # Size + resolution line (size prominent!)
        sub_font = QFont(painter.font())
        sub_font.setBold(False)
        sub_font.setPointSize(9)
        painter.setFont(sub_font)
        painter.setPen(QColor("#d1d5db"))
        ext = Path(rec.path).suffix.lstrip(".").upper() or "IMG"
        info_line = f"{format_size(rec.size_bytes)}   •   {rec.width}×{rec.height}   •   {ext}"
        painter.drawText(
            QRect(text_left, card_rect.top() + 30, text_w, 20),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            info_line,
        )

        # Match / badge line
        if item.reason == "Largest":
            badge_color = QColor("#34d399")
            badge_text = "★ Largest in group"
        elif item.reason == "Unique":
            badge_color = QColor("#9ca3af")
            badge_text = "Unique"
        else:
            pct = int(round(item.similarity * 100))
            badge_color = QColor("#fbbf24") if pct < 90 else QColor("#60a5fa")
            badge_text = f"{item.reason} ({pct}%)"

        painter.setPen(badge_color)
        painter.drawText(
            QRect(text_left, card_rect.top() + 50, text_w, 20),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            badge_text,
        )


# ---------------------------------------------------------------------------
# Zoomable / Side-by-side Image Viewer
# ---------------------------------------------------------------------------


class ImageCanvas(QWidget):
    double_clicked = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 260)
        self._pix_primary: Optional[QPixmap] = None
        self._pix_compare: Optional[QPixmap] = None
        self._label_primary = ""
        self._label_compare = ""
        self._zoom = 1.0
        self._fit_mode = True
        self._pan = QPoint(0, 0)
        self._dragging = False
        self._last_pos = QPoint()

    def set_images(
        self,
        primary: Optional[QPixmap],
        primary_label: str = "",
        compare: Optional[QPixmap] = None,
        compare_label: str = "",
    ) -> None:
        self._pix_primary = primary
        self._label_primary = primary_label
        self._pix_compare = compare
        self._label_compare = compare_label
        self.reset_view()

    def reset_view(self) -> None:
        self._fit_mode = True
        self._zoom = 1.0
        self._pan = QPoint(0, 0)
        self.update()

    def zoom_by(self, factor: float) -> None:
        if self._fit_mode and self._pix_primary and not self._pix_primary.isNull():
            # Start from current fitted scale
            self._zoom = self._current_fit_scale(self._pix_primary, self._primary_rect())
            self._fit_mode = False
        self._zoom = max(0.05, min(12.0, self._zoom * factor))
        self.update()

    def set_actual_size(self) -> None:
        self._fit_mode = False
        self._zoom = 1.0
        self._pan = QPoint(0, 0)
        self.update()

    def _primary_rect(self) -> QRect:
        if self._pix_compare is not None:
            half = (self.width() - 8) // 2
            return QRect(half + 8, 0, self.width() - half - 8, self.height())
        return self.rect()

    def _current_fit_scale(self, pix: QPixmap, target: QRect) -> float:
        if pix.isNull() or pix.width() == 0 or pix.height() == 0:
            return 1.0
        avail_w = max(1, target.width() - 24)
        avail_h = max(1, target.height() - 24)
        return min(avail_w / pix.width(), avail_h / pix.height())

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            self.zoom_by(1.15 if delta > 0 else 1 / 1.15)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if self._fit_mode:
                self.double_clicked.emit()
            else:
                self.reset_view()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self._fit_mode:
            self._dragging = True
            self._last_pos = event.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self._pan += event.pos() - self._last_pos
            self._last_pos = event.pos()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging:
            self._dragging = False
            self.unsetCursor()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor("#0d1016"))

        if self._pix_primary is None or self._pix_primary.isNull():
            painter.setPen(QColor("#6b7280"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Select a photo to preview\n\nTip: Double-click or press O to open externally",
            )
            return

        if self._pix_compare is not None and not self._pix_compare.isNull():
            half = (self.width() - 6) // 2
            left_rect = QRect(0, 0, half, self.height())
            right_rect = QRect(half + 6, 0, self.width() - half - 6, self.height())
            self._draw_pix_in_rect(painter, self._pix_compare, left_rect, self._label_compare)
            painter.fillRect(QRect(half, 0, 6, self.height()), QColor("#252c3b"))
            self._draw_pix_in_rect(painter, self._pix_primary, right_rect, self._label_primary)
        else:
            self._draw_pix_in_rect(painter, self._pix_primary, self.rect(), self._label_primary)

    def _draw_pix_in_rect(
        self, painter: QPainter, pix: QPixmap, target: QRect, caption: str
    ) -> None:
        painter.save()
        painter.setClipRect(target)
        scale = self._current_fit_scale(pix, target) if self._fit_mode else self._zoom
        draw_w = max(1, int(round(pix.width() * scale)))
        draw_h = max(1, int(round(pix.height() * scale)))
        cx = target.center().x() + (0 if self._fit_mode else self._pan.x())
        cy = target.center().y() + (0 if self._fit_mode else self._pan.y())
        dest = QRect(cx - draw_w // 2, cy - draw_h // 2, draw_w, draw_h)
        painter.drawPixmap(dest, pix)

        if caption:
            pill = QRect(target.left() + 10, target.top() + 10, min(target.width() - 20, 320), 26)
            painter.setBrush(QColor(15, 18, 25, 205))
            painter.setPen(QPen(QColor("#334155"), 1))
            painter.drawRoundedRect(pill, 5, 5)
            painter.setPen(QColor("#e5e9f0"))
            painter.drawText(
                pill.adjusted(8, 0, -8, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                caption,
            )
        painter.restore()


# ---------------------------------------------------------------------------
# Main Window
# ---------------------------------------------------------------------------


class MainWindow(QMainWindow):
    def __init__(self, initial_folder: Optional[Path] = None) -> None:
        super().__init__()
        self.setWindowTitle("PhotoGrouper — Similar Photo Sorter")
        self.resize(1280, 820)

        self._current_folder: Optional[Path] = None
        self._records: List[PhotoRecord] = []
        self._groups: List[PhotoGroup] = []
        self._singles: List[PhotoRecord] = []
        self._scan_worker: Optional[ScanWorker] = None
        self._selected_row: Optional[ListRow] = None

        self._build_ui()
        self._bind_shortcuts()

        if initial_folder and initial_folder.is_dir():
            self.load_folder(initial_folder)

    def _build_ui(self) -> None:
        central = QWidget()
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # ---- Top Toolbar ----
        toolbar = QFrame()
        toolbar.setObjectName("ToolbarFrame")
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(12, 8, 12, 8)
        tb_layout.setSpacing(10)

        self.btn_open = QPushButton("Open Folder…")
        self.btn_open.setObjectName("PrimaryBtn")
        self.btn_open.clicked.connect(self._choose_folder)
        tb_layout.addWidget(self.btn_open)

        self.btn_rescan = QPushButton("Rescan")
        self.btn_rescan.setEnabled(False)
        self.btn_rescan.clicked.connect(self._rescan_current)
        tb_layout.addWidget(self.btn_rescan)

        self.chk_recursive = QCheckBox("Subfolders")
        self.chk_recursive.setChecked(True)
        self.chk_recursive.setToolTip("Include photos inside subfolders")
        tb_layout.addWidget(self.chk_recursive)

        tb_layout.addSpacing(8)

        # Similarity slider
        tb_layout.addWidget(QLabel("Similarity:"))
        self.slider_thresh = QSlider(Qt.Orientation.Horizontal)
        self.slider_thresh.setRange(60, 96)
        self.slider_thresh.setValue(72)
        self.slider_thresh.setFixedWidth(130)
        self.slider_thresh.valueChanged.connect(self._on_threshold_changed)
        tb_layout.addWidget(self.slider_thresh)

        self.lbl_thresh = QLabel("72%")
        self.lbl_thresh.setFixedWidth(36)
        tb_layout.addWidget(self.lbl_thresh)

        tb_layout.addSpacing(8)

        # Group sort selector
        tb_layout.addWidget(QLabel("Sort groups:"))
        self.combo_sort = QComboBox()
        self.combo_sort.addItem("Largest Photo ↓", "largest_file")
        self.combo_sort.addItem("Total Group Size ↓", "total_size")
        self.combo_sort.addItem("Photo Count ↓", "count")
        self.combo_sort.addItem("Space Recoverable ↓", "recoverable")
        self.combo_sort.currentIndexChanged.connect(self._recluster)
        tb_layout.addWidget(self.combo_sort)

        self.chk_show_unique = QCheckBox("Show unique")
        self.chk_show_unique.setChecked(False)
        self.chk_show_unique.toggled.connect(self._refresh_list)
        tb_layout.addWidget(self.chk_show_unique)

        tb_layout.addStretch()

        self.lbl_stats = QLabel("No folder selected")
        self.lbl_stats.setStyleSheet("color: #9ca3af;")
        tb_layout.addWidget(self.lbl_stats)

        root_layout.addWidget(toolbar)

        # ---- Progress Bar Row (hidden when idle) ----
        self.progress_bar_row = QWidget()
        pb_layout = QHBoxLayout(self.progress_bar_row)
        pb_layout.setContentsMargins(12, 6, 12, 6)
        self.progress_label = QLabel("Scanning…")
        self.progress_bar = QProgressBar()
        self.btn_cancel_scan = QPushButton("Cancel")
        self.btn_cancel_scan.clicked.connect(self._cancel_scan)
        pb_layout.addWidget(self.progress_label, 2)
        pb_layout.addWidget(self.progress_bar, 3)
        pb_layout.addWidget(self.btn_cancel_scan)
        self.progress_bar_row.hide()
        root_layout.addWidget(self.progress_bar_row)

        # ---- Main Content (Empty State OR Splitter) ----
        self.empty_state = QWidget()
        es_layout = QVBoxLayout(self.empty_state)
        es_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        es_layout.setSpacing(12)

        title = QLabel("PhotoGrouper")
        title.setStyleSheet("font-size: 24px; font-weight: 700; color: #f3f4f6;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle = QLabel(
            "Select a photo folder to find identical, edited, and cropped photos,\n"
            "grouped together and sorted largest-first so you can review and clean up easily."
        )
        subtitle.setStyleSheet("font-size: 14px; color: #9ca3af;")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)

        btn_pick_big = QPushButton("Choose Photo Folder…")
        btn_pick_big.setObjectName("PrimaryBtn")
        btn_pick_big.setMinimumSize(210, 40)
        btn_pick_big.clicked.connect(self._choose_folder)

        es_layout.addWidget(title)
        es_layout.addWidget(subtitle)
        es_layout.addSpacing(8)
        es_layout.addWidget(btn_pick_big, alignment=Qt.AlignmentFlag.AlignCenter)

        pictures_dir = Path.home() / "Pictures"
        if pictures_dir.is_dir():
            btn_pics = QPushButton(f"Open {pictures_dir}")
            btn_pics.clicked.connect(lambda: self.load_folder(pictures_dir))
            es_layout.addWidget(btn_pics, alignment=Qt.AlignmentFlag.AlignCenter)

        root_layout.addWidget(self.empty_state, 1)

        # ---- Splitter (Left List + Right Viewer) ----
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(4)

        # Left Pane
        left_panel = QFrame()
        left_panel.setObjectName("PanelFrame")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        self.model = PhotoGroupModel()
        self.list_view = QListView()
        self.list_view.setModel(self.model)
        self.list_view.setItemDelegate(PhotoRowDelegate(self.model, self.list_view))
        self.list_view.setMouseTracking(True)
        self.list_view.setUniformItemSizes(False)
        self.list_view.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.list_view.selectionModel().currentChanged.connect(self._on_row_selected)
        self.list_view.doubleClicked.connect(lambda _: self._open_external())
        left_layout.addWidget(self.list_view)

        self.splitter.addWidget(left_panel)

        # Right Pane (Viewer + Action Bar)
        right_panel = QFrame()
        right_panel.setObjectName("PanelFrame")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(8, 8, 8, 8)
        right_layout.setSpacing(8)

        # Viewer top controls
        vc_layout = QHBoxLayout()
        vc_layout.setSpacing(6)

        self.btn_prev = QPushButton("← Prev")
        self.btn_prev.clicked.connect(lambda: self._step_photo(-1))
        self.btn_next = QPushButton("Next →")
        self.btn_next.clicked.connect(lambda: self._step_photo(1))

        self.btn_compare = QPushButton("Compare w/ Largest (C)")
        self.btn_compare.setCheckable(True)
        self.btn_compare.toggled.connect(self._update_viewer)

        self.btn_zoom_out = QPushButton("−")
        self.btn_zoom_out.setFixedWidth(32)
        self.btn_zoom_out.clicked.connect(lambda: self.canvas.zoom_by(0.8))
        self.btn_zoom_fit = QPushButton("Fit")
        self.btn_zoom_fit.clicked.connect(lambda: self.canvas.reset_view())
        self.btn_zoom_100 = QPushButton("1:1")
        self.btn_zoom_100.clicked.connect(lambda: self.canvas.set_actual_size())
        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.setFixedWidth(32)
        self.btn_zoom_in.clicked.connect(lambda: self.canvas.zoom_by(1.25))

        self.btn_open_ext = QPushButton("Open Image (O)")
        self.btn_open_ext.clicked.connect(self._open_external)

        vc_layout.addWidget(self.btn_prev)
        vc_layout.addWidget(self.btn_next)
        vc_layout.addWidget(self.btn_compare)
        vc_layout.addStretch()
        vc_layout.addWidget(self.btn_zoom_out)
        vc_layout.addWidget(self.btn_zoom_fit)
        vc_layout.addWidget(self.btn_zoom_100)
        vc_layout.addWidget(self.btn_zoom_in)
        vc_layout.addWidget(self.btn_open_ext)
        right_layout.addLayout(vc_layout)

        # Canvas
        self.canvas = ImageCanvas()
        self.canvas.double_clicked.connect(self._open_external)
        right_layout.addWidget(self.canvas, 1)

        # Bottom Metadata + Delete Bar
        bottom_bar = QFrame()
        bottom_bar.setStyleSheet(
            "background-color: #1a1f2b; border: 1px solid #2b3345; border-radius: 6px;"
        )
        bb_layout = QHBoxLayout(bottom_bar)
        bb_layout.setContentsMargins(10, 8, 10, 8)
        bb_layout.setSpacing(10)

        self.lbl_photo_info = QLabel("No photo selected")
        self.lbl_photo_info.setWordWrap(True)
        self.lbl_photo_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bb_layout.addWidget(self.lbl_photo_info, 1)

        self.btn_trash_group = QPushButton("Trash Smaller in Group")
        self.btn_trash_group.setEnabled(False)
        self.btn_trash_group.clicked.connect(self._trash_smaller_in_group)
        bb_layout.addWidget(self.btn_trash_group)

        self.btn_delete = QPushButton("Move to Trash (Del)")
        self.btn_delete.setObjectName("DangerBtn")
        self.btn_delete.setEnabled(False)
        self.btn_delete.clicked.connect(self._trash_selected)
        bb_layout.addWidget(self.btn_delete)

        right_layout.addWidget(bottom_bar)
        self.splitter.addWidget(right_panel)
        self.splitter.setSizes([470, 810])
        self.splitter.hide()
        root_layout.addWidget(self.splitter, 1)

        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar())
        self.setAcceptDrops(True)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key.Key_Delete), self, self._trash_selected)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, lambda: self._step_photo(-1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, lambda: self._step_photo(1))
        QShortcut(QKeySequence("C"), self, lambda: self.btn_compare.toggle())
        QShortcut(QKeySequence("O"), self, self._open_external)
        QShortcut(QKeySequence(Qt.Key.Key_Return), self, self._open_external)
        QShortcut(QKeySequence("Ctrl+O"), self, self._choose_folder)

    # ---- Drag & Drop folder support ----

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if Path(url.toLocalFile()).is_dir():
                    event.acceptProposedAction()
                    return

    def dropEvent(self, event) -> None:
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_dir():
                self.load_folder(p)
                return

    # ---- Folder Scanning ----

    def _choose_folder(self) -> None:
        start = str(self._current_folder or Path.home() / "Pictures")
        folder = QFileDialog.getExistingDirectory(self, "Select Photo Folder", start)
        if folder:
            self.load_folder(Path(folder))

    def _rescan_current(self) -> None:
        if self._current_folder:
            self.load_folder(self._current_folder)

    def load_folder(self, folder: Path) -> None:
        if self._scan_worker and self._scan_worker.isRunning():
            self._scan_worker.cancel()
            self._scan_worker.wait(2000)

        self._current_folder = folder
        self.setWindowTitle(f"PhotoGrouper — {folder}")
        self.btn_rescan.setEnabled(True)
        self.empty_state.hide()
        self.splitter.show()

        self.progress_bar.setRange(0, 0)
        self.progress_label.setText(f"Scanning {folder.name}…")
        self.progress_bar_row.show()
        self.statusBar().showMessage(f"Scanning {folder}…")

        worker = ScanWorker(folder, recursive=self.chk_recursive.isChecked())
        worker.progress.connect(self._on_scan_progress)
        worker.finished_scan.connect(self._on_scan_finished)
        worker.failed.connect(self._on_scan_failed)
        self._scan_worker = worker
        worker.start()

    def _cancel_scan(self) -> None:
        if self._scan_worker and self._scan_worker.isRunning():
            self._scan_worker.cancel()
            self.progress_label.setText("Cancelling…")

    def _on_scan_progress(self, cur: int, tot: int, msg: str) -> None:
        if tot > 0:
            self.progress_bar.setRange(0, tot)
            self.progress_bar.setValue(cur)
        self.progress_label.setText(f"{cur}/{tot} — {msg}")

    def _on_scan_finished(self, records: List[PhotoRecord], cancelled: bool) -> None:
        self.progress_bar_row.hide()
        self._records = records
        self._recluster()
        if cancelled:
            self.statusBar().showMessage(f"Scan cancelled ({len(records)} photos processed).", 5000)
        else:
            self.statusBar().showMessage(
                f"Scanned {len(records)} photos in {self._current_folder}", 5000
            )

    def _on_scan_failed(self, err: str) -> None:
        self.progress_bar_row.hide()
        QMessageBox.critical(self, "Scan Error", f"Failed to scan folder:\n{err}")

    # ---- Grouping & UI Refresh ----

    def _on_threshold_changed(self, value: int) -> None:
        self.lbl_thresh.setText(f"{value}%")
        self._recluster()

    def _recluster(self) -> None:
        if not self._records:
            self._groups = []
            self._singles = []
            self._refresh_list()
            return

        thresh = self.slider_thresh.value() / 100.0
        sort_mode: SortMode = self.combo_sort.currentData() or "largest_file"
        self._groups, self._singles = group_photos(
            self._records, threshold=thresh, sort_mode=sort_mode
        )
        self._refresh_list()

    def _refresh_list(self, preserve_path: Optional[str] = None) -> None:
        show_singles = self.chk_show_unique.isChecked()
        # Automatically show unique photos if zero similar groups were found so the user can still browse
        if not self._groups and self._singles and not show_singles:
            self.chk_show_unique.blockSignals(True)
            self.chk_show_unique.setChecked(True)
            self.chk_show_unique.blockSignals(False)
            show_singles = True

        self.model.set_data(self._groups, self._singles, show_singles=show_singles)

        recoverable = sum(g.recoverable_bytes for g in self._groups)
        self.lbl_stats.setText(
            f"{len(self._records)} photos  •  {len(self._groups)} similar groups  •  "
            f"{format_size(recoverable)} recoverable"
        )

        target_idx = QModelIndex()
        if preserve_path:
            r = self.model.find_photo_row(preserve_path)
            if r >= 0:
                target_idx = self.model.index(r)
        if not target_idx.isValid():
            target_idx = self.model.first_photo_index()

        if target_idx.isValid():
            self.list_view.setCurrentIndex(target_idx)
        else:
            self._selected_row = None
            self._update_viewer()

    # ---- Selection & Viewer ----

    def _on_row_selected(self, current: QModelIndex, previous: QModelIndex) -> None:
        if not current.isValid():
            self._selected_row = None
            self._update_viewer()
            return
        row: Optional[ListRow] = current.data(Qt.ItemDataRole.UserRole)
        if row and row.kind == "header":
            # Jump over headers in the same direction the user was moving
            direction = -1 if (previous.isValid() and current.row() < previous.row()) else 1
            nxt = self.model.next_photo_row(current.row(), direction)
            if nxt >= 0:
                self.list_view.setCurrentIndex(self.model.index(nxt))
            return
        self._selected_row = row
        self._update_viewer()

    def _step_photo(self, direction: int) -> None:
        cur = self.list_view.currentIndex()
        cur_row = cur.row() if cur.isValid() else -1
        nxt = self.model.next_photo_row(cur_row, direction)
        if nxt >= 0:
            self.list_view.setCurrentIndex(self.model.index(nxt))
            self.list_view.scrollTo(self.model.index(nxt))

    def _update_viewer(self) -> None:
        row = self._selected_row
        if row is None or row.item is None:
            self.canvas.set_images(None)
            self.lbl_photo_info.setText("No photo selected")
            self.btn_delete.setEnabled(False)
            self.btn_trash_group.setEnabled(False)
            return

        rec = row.item.record
        qimg = load_qimage(rec.path)
        pix = QPixmap.fromImage(qimg) if not qimg.isNull() else None

        compare_pix = None
        compare_label = ""
        if self.btn_compare.isChecked() and row.anchor_path and row.anchor_path != rec.path:
            c_img = load_qimage(row.anchor_path)
            if not c_img.isNull():
                compare_pix = QPixmap.fromImage(c_img)
                compare_label = f"Largest: {Path(row.anchor_path).name}"

        primary_caption = f"{rec.name} ({format_size(rec.size_bytes)})"
        self.canvas.set_images(
            pix,
            primary_label=primary_caption,
            compare=compare_pix,
            compare_label=compare_label,
        )

        meta_parts = [
            f"<b>{rec.name}</b>",
            f"Size: <b>{format_size(rec.size_bytes)}</b>",
            f"Resolution: {rec.width}×{rec.height}",
        ]
        if rec.exif_date:
            meta_parts.append(f"Taken: {rec.exif_date}")
        if rec.exif_camera:
            meta_parts.append(f"Camera: {rec.exif_camera}")
        if row.item.reason not in ("Largest", "Unique"):
            meta_parts.append(f"Match: {row.item.reason} ({int(round(row.item.similarity * 100))}%)")
        self.lbl_photo_info.setText("  •  ".join(meta_parts) + f"<br><span style='color:#9ca3af'>{rec.path}</span>")

        self.btn_delete.setEnabled(True)
        self.btn_trash_group.setEnabled(row.group_id > 0)

    def _open_external(self) -> None:
        if not self._selected_row or not self._selected_row.item:
            return
        path = self._selected_row.item.record.path
        try:
            subprocess.Popen(["xdg-open", path], start_new_session=True)
        except Exception as exc:
            QMessageBox.warning(self, "Open Failed", f"Could not open image:\n{exc}")

    # ---- Deleting / Trashing ----

    def _trash_selected(self) -> None:
        row = self._selected_row
        if not row or not row.item:
            return
        target_path = row.item.record.path

        # Remember next/previous photo to keep navigation fluid
        cur_idx = self.list_view.currentIndex().row()
        next_row_idx = self.model.next_photo_row(cur_idx, 1)
        if next_row_idx < 0:
            next_row_idx = self.model.next_photo_row(cur_idx, -1)
        next_path = (
            self.model.rows[next_row_idx].item.record.path
            if next_row_idx >= 0 and self.model.rows[next_row_idx].item
            else None
        )

        try:
            send2trash(target_path)
        except Exception as exc:
            QMessageBox.critical(self, "Trash Failed", f"Could not move file to Trash:\n{exc}")
            return

        self._records = [r for r in self._records if r.path != target_path]
        self.statusBar().showMessage(f"Moved to Trash: {Path(target_path).name}", 4000)

        thresh = self.slider_thresh.value() / 100.0
        sort_mode: SortMode = self.combo_sort.currentData() or "largest_file"
        self._groups, self._singles = group_photos(
            self._records, threshold=thresh, sort_mode=sort_mode
        )
        self._refresh_list(preserve_path=next_path)

    def _trash_smaller_in_group(self) -> None:
        row = self._selected_row
        if not row or row.group_id <= 0:
            return
        grp = next((g for g in self._groups if g.group_id == row.group_id), None)
        if not grp or len(grp.items) < 2:
            return

        keep = grp.items[0].record
        to_trash = [gp.record for gp in grp.items[1:]]
        total_freed = sum(r.size_bytes for r in to_trash)

        reply = QMessageBox.question(
            self,
            "Trash Smaller Duplicates",
            (
                f"Keep largest photo:\n  {keep.name} ({format_size(keep.size_bytes)})\n\n"
                f"Move {len(to_trash)} smaller similar photo(s) to Trash "
                f"({format_size(total_freed)} freed)?"
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        trashed_paths = set()
        for rec in to_trash:
            try:
                send2trash(rec.path)
                trashed_paths.add(rec.path)
            except Exception as exc:
                QMessageBox.warning(self, "Trash Error", f"Failed on {rec.name}:\n{exc}")

        if trashed_paths:
            self._records = [r for r in self._records if r.path not in trashed_paths]
            self.statusBar().showMessage(
                f"Moved {len(trashed_paths)} photo(s) to Trash ({format_size(total_freed)}).",
                5000,
            )
            self._recluster()


def run_app(initial_folder: Optional[Path] = None) -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("PhotoGrouper")
    app.setDesktopFileName("photogrouper")
    app.setStyleSheet(DARK_STYLESHEET)

    win = MainWindow(initial_folder=initial_folder)
    win.show()
    return app.exec()
