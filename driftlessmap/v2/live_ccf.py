"""Display-only CCF contours for DriftlessMap V2 2.11.0. No project writes.

Use the active volume label plane (including rotations) and the engine's
own pixel-coordinate transforms. All access to the scene stays on the GUI
thread. Only the unique vertices of the label boundaries need to be moved.
"""

import time
import traceback

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QRectF, QTimer, QObject
from PyQt6.QtGui import QPainter, QPainterPath, QPen, QColor, QKeySequence
from PyQt6.QtWidgets import QLabel, QToolButton, QComboBox, QSlider, QSizePolicy
from ..triangulation import (
    build_piecewise_affine_registration,
    transform_points_piecewise,
    TriangulationError,
)


def interfaces(labels):
    """One edge per unequal neighbour pair, including background vs tissue.

    Image coordinates put the centre of column j at j + 0.5. Thus its
    border with column j+1 is at j+1, never at the centre of either cell.
    Deduplicate neighbouring segments' endpoints in linear time.
    """
    height, width = labels.shape
    stride = width + 1
    y, x = np.nonzero(labels[:, 1:] != labels[:, :-1])
    v = y * stride + (x + 1)
    y, x = np.nonzero(labels[1:, :] != labels[:-1, :])
    h = (y + 1) * stride + x
    edges = np.concatenate((np.column_stack((v, v + stride)), np.column_stack((h, h + 1))))
    ids = np.zeros((height + 1) * stride, dtype=np.int32)
    ids[edges] = 1
    used = np.flatnonzero(ids)
    ids[used] = np.arange(len(used), dtype=np.int32)
    points = np.column_stack((used % stride, used // stride)).astype(float)
    # DriftlessMap accepts [0, size), including the last half-pixel.
    np.minimum(points, np.nextafter([float(width), float(height)], 0.0), out=points)
    return points, ids[edges]


def project_edges(geometry, registration):
    points, edges = geometry
    xy, valid, _ = transform_points_piecewise(points, registration, "atlas_to_histology")
    if not valid.all():
        edges = edges[valid[edges[:, 0]] & valid[edges[:, 1]]]
    return xy[edges.reshape(-1)]


class ContourItem(pg.GraphicsObject):
    """Click-through vector overlay. A cosmetic pen stays thin when zooming."""

    def __init__(self):
        super().__init__()
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setAcceptHoverEvents(False)
        self.rect = QRectF()
        self.path = QPainterPath()
        self.pen = QPen()
        self.pen.setCosmetic(True)
        # Qt's raster engine is dramatically faster with square line caps for
        # paths made of thousands of tiny separate segments.
        self.pen.setCapStyle(Qt.PenCapStyle.SquareCap)
        self.hide()

    def boundingRect(self):
        return self.rect

    def shape(self):
        return QPainterPath()  # pyqtgraph hit testing must reach the original items

    def set_lines(self, vertices, size):
        rect = QRectF(0, 0, float(size[1]), float(size[0]))
        if rect != self.rect:
            self.prepareGeometryChange()
            self.rect = rect
        self.path = pg.arrayToQPath(
            vertices[:, 0], vertices[:, 1], connect="pairs", finiteCheck=False
        )
        self.show()
        self.update()

    def paint(self, painter, option, widget=None):
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(self.pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self.path)
        painter.restore()


class LiveCCF(QObject):
    """One controller per V2Window. No changes to engine tools or save format."""

    def __init__(self, window, bar):
        super().__init__(window)
        self.window = window
        self.item = ContourItem()
        self._stack = None
        self._labels = self._geometry = self._key = None
        self.frames = 0
        self.last_ms = 0.0
        self.last_error = None
        bar.addSpacing(16)
        self.button = QToolButton()
        self.button.setObjectName("Segment")
        self.button.setText("CCF lines")
        self.button.setCheckable(True)
        self.button.setChecked(True)
        self.button.setToolTip(
            "Show CCF borders on the section ("
            + QKeySequence("Ctrl+Shift+L").toString(QKeySequence.SequenceFormat.NativeText)
            + "). Use P to drag a landmark in either view."
        )
        self.color = QComboBox()
        for name, rgb in [
            ("Cyan", "#48eaff"),
            ("White", "#ffffff"),
            ("Gold", "#ffda64"),
            ("Pink", "#ff91c7"),
        ]:
            self.color.addItem(name, rgb)
        self.color.setToolTip("Line colour")
        self.width = QComboBox()
        for title, px in [("Fine", 1.0), ("Normal", 1.5), ("Bold", 2.5)]:
            self.width.addItem(title, px)
        self.width.setCurrentIndex(0)
        self.width.setToolTip("Line width in the view")
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(5, 100)
        self.opacity.setValue(65)
        self.opacity.setFixedWidth(110)
        self.opacity.setToolTip("Line opacity")
        self.percent = QLabel()
        self.percent.setMinimumWidth(40)
        self.status = QLabel()
        self.status.setObjectName("Muted")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        for obj in (self.button, self.color, self.width, self.opacity, self.percent):
            bar.addWidget(obj)
        self.color.currentIndexChanged.connect(self._style)
        self.width.currentIndexChanged.connect(self._style)
        self.opacity.valueChanged.connect(self._style)
        self.button.toggled.connect(self.refresh)
        self._style()
        # Sample the most recent pose only. This also handles undo, page/angle
        # changes and switching files, without building a queue of old frames.
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(24)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    def _style(self):
        self.item.pen.setColor(QColor(self.color.currentData()))
        self.item.pen.setWidthF(self.width.currentData())
        self.item.setOpacity(self.opacity.value() / 100.0)
        self.percent.setText(f"{self.opacity.value()}%")
        self.item.update()

    def _hide(self, text, detail=""):
        if self.item.isVisible():
            self.item.hide()
        if self.status.text() != text:
            self.status.setText(text)
        self.status.setToolTip(detail)
        self._key = None

    def refresh(self):
        if not self.window.isVisible() or self.window.isMinimized():
            return
        try:
            self._refresh()
            self.last_error = None
        except TriangulationError as error:
            self._hide("Paused · check landmark pairs", str(error))
        except Exception as error:
            # A failed preview must never interrupt editing or leave stale lines.
            if repr(error) != self.last_error:
                traceback.print_exc()
            self.last_error = repr(error)
            self._hide("Preview unavailable", str(error))

    def _refresh(self):
        e = self.window.engine
        if not self.button.isChecked():
            return self._hide("Off")
        if (
            e.current_atlas != "volume"
            or e.atlas_view.slice_size is None
            or e.image_view.img_size is None
            or getattr(e, "_project_loading", False)
        ):
            return self._hide("Open a section and volume atlas")
        if e.a2h_transferred or e.h2a_transferred:
            return self._hide("Turn off Warp preview for live lines")
        n = len(e.histo_tri_inside_data)
        if n != len(e.atlas_tri_inside_data) or len(e.histo_tri_data) != len(e.atlas_tri_data):
            return self._hide("Waiting for the other point")
        if not n:
            return self._hide("Add paired landmarks first")
        a = e.atlas_view
        labels = a.working_atlas.label_img.image
        if labels is None or labels.ndim != 2 or labels.shape != tuple(a.slice_size):
            return self._hide("Waiting for the label plane")
        stack = e.image_view.img_stacks
        if stack is not self._stack:
            if self._stack is not None:
                self._stack.vb.removeItem(self.item)
            stack.vb.addItem(self.item, ignoreBounds=True)
            # Above the raw channels, below all of the editable point items.
            self.item.stackBefore(stack.image_dict["img-overlay"])
            self._stack = stack
            self._key = None
        simplices = (
            e.tri_simplices
            if e.triangulation_topology_point_count == len(e.atlas_tri_data)
            else None
        )
        mesh = e.landmarks.cache_key(a.slice_size, e.image_view.img_size, simplices)
        key = (e.section_id, e.atlas_display, mesh)
        t0 = time.perf_counter()
        # Compare against a copy, including in-place changes of the label image.
        if self._labels is None or not np.array_equal(labels, self._labels):
            self._geometry = interfaces(labels)
            self._labels = labels.copy()
        elif key == self._key:
            return

        reg = e.triangulation_registration
        if reg is None or mesh != e.landmarks.registration_cache_key:
            # During a section change a native cache can be temporarily absent.
            # Build a read-only registration with the same topology, never
            # replacing the saved mesh or changing the user's dirty state.
            reg = build_piecewise_affine_registration(
                e.atlas_tri_data,
                e.histo_tri_data,
                atlas_shape=a.slice_size,
                histology_shape=e.image_view.img_size,
                simplices=simplices,
                allow_unsafe=True,
            )
        if reg["errors"]:
            return self._hide("Paused · invalid mesh", " ".join(reg["errors"]))
        vertices = project_edges(self._geometry, reg)
        if not len(vertices):
            return self._hide("No visible region borders")
        self.item.set_lines(vertices, reg["histology_shape"])
        self._key = key
        self.frames += 1
        self.last_ms = (time.perf_counter() - t0) * 1000
        warning = "  ·  mesh warning" if reg["warnings"] else ""
        self.status.setText(f"Live on section  ·  {n} pairs" + warning)
        self.status.setToolTip(
            " ".join(reg["warnings"])
            or "Display only. P moves landmarks. Section pixels are unchanged."
        )
