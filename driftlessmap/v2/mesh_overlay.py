"""Read-only registration guide for DriftlessMap V2. No scene hit testing or file writes."""

from math import atan2, cos, hypot, sin
import traceback

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QObject, QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QToolButton

from ..triangulation import TriangulationError, build_piecewise_affine_registration
from ..mesh_advice import invalid, near_limit, recommend


RED, AMBER, LIME = "#ff5f72", "#ffcb59", "#63f1be"
INK = "#111921"
NO_MOUSE = Qt.MouseButton.NoButton


class Markers(pg.GraphicsObject):
    """A non-interactive layer. Use viewport pixels for readable numbers at all zooms."""

    def __init__(self):
        super().__init__()
        self.setAcceptedMouseButtons(NO_MOUSE)
        self.setAcceptHoverEvents(False)
        self.setZValue(250)
        self.rect = QRectF()
        self.hide()

    def boundingRect(self):
        return self.rect

    def shape(self):
        return QPainterPath()

    def show_marks(self, shape, points, triangles, tagged, level, hint):
        self.prepareGeometryChange()
        self.rect = QRectF(0, 0, float(shape[1]), float(shape[0]))
        self.points = np.array(points, float, copy=True)
        self.faces, self.tagged = list(triangles), dict(tagged)
        self.level, self.hint = level, hint
        self.setVisible(bool(tagged) or bool(self.faces))
        self.update()

    def paint(self, painter, option, widget=None):
        painter.save()
        try:
            matrix = painter.worldTransform()
            painter.resetTransform()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            convert = lambda p: matrix.map(QPointF(float(p[0]), float(p[1])))
            positions = {i: convert(p) for i, p in enumerate(self.points)}
            colour = RED if self.level in ("fold", "duplicate") else AMBER
            fill = QColor(colour)
            fill.setAlpha(38)
            for face in self.faces:
                poly = QPolygonF([positions[int(v)] for v in face])
                painter.setBrush(fill)
                painter.setPen(QPen(QColor(INK), 4.3))
                painter.drawPolygon(poly)
                painter.setPen(QPen(QColor(colour), 2.1))
                painter.drawPolygon(poly)

            # Arrow head at the proposed location. It follows the image through zoom/pan.
            occupied = [
                QRectF(p.x() - 8, p.y() - 8, 16, 16)
                for i, p in positions.items()
                if i in self.tagged
            ]
            if self.hint is not None:
                idx, dest = self.hint
                start, end = positions[idx], convert(dest)
                dx, dy = end.x() - start.x(), end.y() - start.y()
                length = hypot(dx, dy)
                angle = atan2(dy, dx)
                vec = QPointF(cos(angle), sin(angle))
                perp = QPointF(-sin(angle), cos(angle))
                occupied.append(QRectF(end.x() - 10, end.y() - 10, 20, 20))
                if length > 1:
                    # For a tiny correction at low zoom, draw a longer tail through the source.
                    head = end
                    tail = start + vec * 9 if length >= 29 else end - vec * 32
                    for w, c in ((6, INK), (3, LIME)):
                        painter.setPen(
                            QPen(QColor(c), w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
                        )
                        painter.drawLine(tail, head)
                        painter.drawLine(head, head - vec * 9 + perp * 5)
                        painter.drawLine(head, head - vec * 9 - perp * 5)
                    if length > 28:
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        painter.setPen(QPen(QColor(LIME), 1.6, Qt.PenStyle.DashLine))
                        painter.drawEllipse(end, 9.0, 9.0)

            font = QFont("Segoe UI")
            font.setPixelSize(13)
            font.setBold(True)
            painter.setFont(font)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            tagged = list(self.tagged.items())
            for i, number in tagged:
                p = positions[i]
                selected = self.hint is not None and i == self.hint[0]
                ring = LIME if selected else colour
                painter.setBrush(Qt.BrushStyle.NoBrush)
                for pen, width in ((INK, 4.4), (ring, 2.4)):
                    painter.setPen(QPen(QColor(pen), width))
                    painter.drawEllipse(p, 8.0, 8.0)
                # Avoid occluding nearby points, even in tightly clustered groups.
                if number is None or len(occupied) > 120:
                    continue
                text = str(number)
                width = max(23, painter.fontMetrics().horizontalAdvance(text) + 10)
                for radius in (26, 43, 63, 87):
                    for ux, uy in (
                        (-1, -0.55),
                        (1, -0.62),
                        (-1, 0.52),
                        (1, 0.60),
                        (0, -1.05),
                        (0, 1.1),
                        (-1.28, 0),
                        (1.25, 0),
                    ):
                        center = p + QPointF(radius * ux, radius * uy)
                        box = QRectF(center.x() - width / 2, center.y() - 10, width, 20)
                        if not any(box.adjusted(-2, -2, 2, 2).intersects(r) for r in occupied):
                            break
                    else:
                        continue
                    break
                occupied.append(box)
                painter.setPen(QPen(QColor(ring), 1.2))
                diff = center - p
                painter.drawLine(p + diff * (9 / max(1.0, hypot(diff.x(), diff.y()))), center)
                painter.setBrush(QColor(INK))
                painter.drawRoundedRect(box, 5, 5)
                painter.setPen(QColor(ring))
                painter.drawText(box, int(Qt.AlignmentFlag.AlignCenter), text)
        finally:
            painter.restore()


class MeshGuide(QObject):
    """Uses the native drag signal and a low cost watcher for section and pairing changes."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.e = window.engine
        self.layers = {}
        self.attached = {}
        self.connected = set()
        self._last = self.last_error = self._moving = None
        self._views = None
        self.mode, self.hint, self.issues, self.numbers = "", None, [], ()
        self.bar = QFrame()
        row = QHBoxLayout(self.bar)
        row.setContentsMargins(10, 3, 9, 3)
        row.setSpacing(10)
        self.toggle = QToolButton()
        self.toggle.setText("网格提示")
        self.toggle.setToolTip("显示或隐藏翻折、拖动预警和建议位置。不会替你改点。")
        self.toggle.setCheckable(True)
        self.toggle.setChecked(True)
        self.toggle.toggled.connect(self.refresh)
        self.status = QLabel()
        self.detail = QLabel()
        self.detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.locate = QToolButton()
        self.locate.setText("定位")
        self.locate.setToolTip("放大相关地标。再点一次恢复之前的视野。")
        self.locate.clicked.connect(self.zoom)
        row.addWidget(self.toggle)
        row.addWidget(self.status)
        row.addWidget(self.detail, 1)
        row.addWidget(self.locate)
        self.bar.setStyleSheet(
            "QFrame { background:#16212b; border:0; }"
            "QLabel { color:#dae6f0; font-size:13px; font-weight:500; }"
            "QToolButton { padding:3px 10px; color:#dce9f6; font-size:13px;"
            "border:1px solid #486074; border-radius:4px; background:#223447; }"
            "QToolButton:checked { background:#194c4b; border-color:#44887e; color:#99f0d6; }"
            "QToolButton:hover { background:#34546a; }"
            "QToolButton:disabled { color:#718393; background:#192831; }"
        )
        self.timer = QTimer(self)
        self.timer.setInterval(32)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    def _connect(self, side, stack):
        if self.attached.get(side) is stack:
            return
        if side in self.attached:
            self.attached[side].vb.removeItem(self.layers[side])
        item = Markers()
        self.attached[side], self.layers[side] = stack, item
        stack.vb.addItem(item, ignoreBounds=True)
        dots = stack.image_dict["tri_pnts"]
        if dots not in self.connected:
            dots.mouseDragged.connect(lambda pair: self._drag(side, dots, int(pair[1])))
            self.connected.add(dots)
        self._last = None

    def _drag(self, side, dots, index):
        side_stack = self.attached.get(side)
        if side_stack is None or side_stack.image_dict["tri_pnts"] is not dots:
            return
        offset = len(
            self.e.atlas_tri_onside_data if side == "Atlas" else self.e.histo_tri_onside_data
        )
        if index >= offset:
            self._moving = (side, index - offset + 1, dots)
            # Native slots have already updated the data and the connectivity.
            self.refresh()

    def _hide_layers(self):
        for layer in self.layers.values():
            layer.hide()

    def _message(self, mode, title, text, tooltip=""):
        self.mode = mode
        color = {
            "fold": RED,
            "duplicate": RED,
            "danger": AMBER,
            "unpaired": AMBER,
            "bad": AMBER,
            "good": LIME,
        }.get(mode, "#aabbcc")
        self.status.setStyleSheet("color:" + color + ";font-weight:700;font-size:13px;")
        self.status.setText(title)
        self.detail.setText(text)
        for lab in (self.status, self.detail):
            lab.setToolTip(tooltip or text)
        self.locate.setEnabled(self._views is not None or bool(self.numbers))

    def _reset_zoom(self):
        self._views = None
        self.locate.setText("定位")

    def zoom(self):
        if self._views is not None:
            for side, ranges in self._views.items():
                self.attached[side].vb.setRange(xRange=ranges[0], yRange=ranges[1], padding=0)
            self._reset_zoom()
            self.locate.setEnabled(bool(self.numbers))
            return
        if not self.numbers:
            return
        if self.mode in ("unpaired", "duplicate") and any(
            layer.isVisible() and not self.attached[side].isVisible()
            for side, layer in self.layers.items()
        ):
            self.window.set_view("compare")
        # Reveal the row but leave the selection (and Delete target) up to the user.
        table = self.window.panels["register"].table
        number = self.hint.number if self.hint else self.numbers[0]
        if 0 < number <= table.rowCount() and table.item(number - 1, 0) is not None:
            table.scrollToItem(table.item(number - 1, 0))
        self._views = {key: stack.vb.viewRange() for key, stack in self.attached.items()}
        for key, stack in self.attached.items():
            source = (
                self.e.atlas_tri_inside_data if key == "Atlas" else self.e.histo_tri_inside_data
            )
            points = [source[n - 1] for n in self.numbers if 0 < n <= len(source)]
            if self.hint and key == self.hint.side:
                points.append(self.hint.target)
            if not points:
                continue
            xy = np.array(points, float)
            x, y = (xy.max(0) + xy.min(0)) * 0.5
            size = self.e.atlas_view.slice_size if key == "Atlas" else self.e.image_view.img_size
            radius = max(np.ptp(xy, axis=0).max() * 1.14, 0.062 * min(size[:2]))
            stack.vb.setRange(
                xRange=(x - radius, x + radius), yRange=(y - radius, y + radius), padding=0
            )
        self.locate.setText("恢复视野")

    def refresh(self):
        try:
            self._refresh()
            self.last_error = None
        except Exception as exc:
            if self.last_error != repr(exc):
                traceback.print_exc()
            self.last_error = repr(exc)
            self._last = None
            self._hide_layers()
            self._message("bad", "暂停提示", "请检查地标或切片状态", str(exc))

    def _refresh(self):
        w, e = self.window, self.e
        active = w.stack.currentWidget() is w.panels["register"]
        if active == self.bar.isHidden():
            self.bar.setVisible(active)
        if (
            not active
            or not self.toggle.isChecked()
            or w.isMinimized()
            or not w.isVisible()
            or getattr(e, "_project_loading", False)
        ):
            self._hide_layers()
            self._last = self._moving = None
            self.numbers, self.issues, self.hint = (), [], None
            if active and not self.toggle.isChecked() and self.mode != "off":
                self._message("off", "已关闭", "不影响配准或 CCF 边界开关")
            return
        av, iv = e.atlas_view, e.image_view
        if (
            e.current_atlas != "volume"
            or av.slice_size is None
            or iv.img_size is None
            or av.working_atlas is None
        ):
            self._last = None
            self._hide_layers()
            self.numbers, self.issues, self.hint = (), [], None
            self._message("off", "等待", "请加载图谱和切片")
            return
        self._connect("Atlas", av.working_atlas)
        self._connect("Section", iv.img_stacks)
        section = (e.section_id, e.atlas_display, id(av.working_atlas), id(iv.img_stacks))
        if getattr(self, "_section", None) != section:
            self._section = section
            self._moving = None
            self._reset_zoom()
        if self._moving and self._moving[2].dragPoint is None:
            self._moving = None
        drag = self._moving[:2] if self._moving else None
        frame, hf = len(e.atlas_tri_onside_data), len(e.histo_tri_onside_data)
        na, nh = len(e.atlas_tri_inside_data), len(e.histo_tri_inside_data)
        tri = (
            e.tri_simplices
            if e.triangulation_topology_point_count == len(e.atlas_tri_data)
            else None
        )
        key = e.landmarks.cache_key(av.slice_size, iv.img_size, tri)
        default_side = (
            "Atlas" if av.working_atlas.isVisible() and not iv.img_stacks.isVisible() else "Section"
        )
        state = (section, frame, hf, na, nh, key, drag, default_side)
        if state == self._last:
            return
        self._last = state
        self._hide_layers()
        self.numbers, self.issues, self.hint = (), [], None
        if na != nh:
            self._partial(na, nh)
            return
        if (
            not na
            or frame != hf
            or len(e.atlas_tri_data) != frame + na
            or len(e.histo_tri_data) != hf + nh
        ):
            self._message("off", "等待配对", "在 Atlas 和 Section 选取对应位置")
            return
        reg = e.triangulation_registration
        if reg is None or key != e.landmarks.registration_cache_key:
            try:
                reg = build_piecewise_affine_registration(
                    e.atlas_tri_data,
                    e.histo_tri_data,
                    atlas_shape=av.slice_size,
                    histology_shape=iv.img_size,
                    simplices=tri,
                    allow_unsafe=True,
                )
            except TriangulationError as exc:
                self._bad_input(str(exc))
                return
        self._diagnose(reg, frame, drag, default_side)

    def _partial(self, na, nh):
        e = self.e
        side, missing = ("Atlas", "Section") if na > nh else ("Section", "Atlas")
        pts = e.atlas_tri_inside_data if na > nh else e.histo_tri_inside_data
        shape = e.atlas_view.slice_size if na > nh else e.image_view.img_size
        tail = list(range(min(na, nh), max(na, nh)))
        marks = {i: i + 1 for i in tail}
        duplicate = []
        xy = np.asarray(pts, float)
        for i in tail:
            for j in np.flatnonzero(np.linalg.norm(xy[:i] - xy[i], axis=1) < 0.5):
                marks[int(j)] = int(j) + 1
                duplicate.append(f"#{i + 1} 与 #{j + 1} 重合")
        self.numbers = tuple(marks.values())
        self.layers[side].show_marks(shape, pts, [], marks, "unpaired", None)
        msg = "、".join(f"#{i + 1}" for i in tail)
        explanation = (
            "，".join(duplicate) + "，请先核对重复点"
            if duplicate
            else "请在 " + missing + " 补全对应点，或检查是否误点"
        )
        self._message("unpaired", "缺少配对", f"{side} {msg} 缺 {missing}   ·   " + explanation)

    def _bad_input(self, error):
        ids = set()
        for side, pts, shape in (
            ("Atlas", self.e.atlas_tri_inside_data, self.e.atlas_view.slice_size),
            ("Section", self.e.histo_tri_inside_data, self.e.image_view.img_size),
        ):
            xy = np.array(pts, float)
            tags = {}
            for i, point in enumerate(xy):
                for j in np.flatnonzero(np.linalg.norm(xy[:i] - point, axis=1) < 0.5):
                    tags[i], tags[int(j)] = i + 1, int(j) + 1
            if tags:
                ids.update(tags.values())
                self.layers[side].show_marks(shape, xy, [], tags, "duplicate", None)
        self.numbers = tuple(sorted(ids))
        if ids:
            self._message(
                "duplicate", "地标重合", "请核对点号  " + "、".join(map(str, self.numbers)), error
            )
        else:
            self._message("bad", "网格不可用", error)

    def _diagnose(self, reg, frame, drag, default_side):
        bad = invalid(reg)
        if bad.any():
            level = "fold"
            mask = bad
            self.hint = recommend(reg, frame, self.e.np_onside, drag, default_side)
        else:
            mask = near_limit(reg, frame, drag)
            if not mask.any():
                review = reg["quality"]["summary"]["review_count"]
                msg = f"{review} 个三角形需复核" if review else "仍需核对解剖位置"
                self._message("good", "无翻折", msg)
                return
            level = "danger"

        faces = reg["simplices"][mask]
        indices = sorted(map(int, np.unique(faces)))
        tags = {i: (i - frame + 1 if i >= frame else None) for i in indices}
        self.numbers = tuple(x for x in tags.values() if x is not None)
        self.issues = [tuple(tags[int(i)] for i in row) for row in faces]
        for side, key in (("Section", "histology"), ("Atlas", "atlas")):
            arrow = None
            if self.hint and side == self.hint.side:
                arrow = (frame + self.hint.number - 1, self.hint.target)
            self.layers[side].show_marks(
                reg[key + "_shape"], reg[key + "_points"], faces, tags, level, arrow
            )
        desc = "  /  ".join("–".join(str(n) if n else "框" for n in t) for t in self.issues)
        ids = "、".join(map(str, self.numbers[:8])) + ("…" if len(self.numbers) > 8 else "")
        if level == "danger":
            self._message(
                level,
                "接近翻折",
                f"{drag[0]} #{drag[1]}   ·   局部网格受压，请减小位移   ·   点 {ids}",
                desc,
            )
            return
        stats = reg["quality"]["summary"]
        parts = []
        if stats["folded_count"]:
            parts.append(f"翻折 {stats['folded_count']}")
        if stats["degenerate_count"]:
            parts.append(f"退化 {stats['degenerate_count']}")
        note = f"涉及点 {ids}" if ids else "请检查边框"
        if self.hint:
            hint = self.hint
            pt = reg["histology_points" if hint.side == "Section" else "atlas_points"][
                frame + hint.number - 1
            ]
            dx, dy = np.rint(np.array(hint.target) - pt).astype(int)
            delta = " ".join(
                (("右" if v > 0 else "左") if j == 0 else ("下" if v > 0 else "上")) + str(abs(v))
                for j, v in enumerate((dx, dy))
                if v
            )
            target = f"{hint.side} #{hint.number}  建议{delta} px  →  {hint.target}"
            left = f"   ·   预计仍有 {hint.remaining} 处" if hint.remaining else ""
            note = target + "   ·   " + note + left
            desc += "\n仅作几何参考，需核对解剖位置。绿箭头指向根据其余地标推算的候选点。"
        else:
            note += "   ·   未找到安全的单点建议，请核对对应关系"
        self._message(level, "  ·  ".join(parts), note, desc)
