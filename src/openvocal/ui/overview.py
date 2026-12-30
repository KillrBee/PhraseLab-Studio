import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QWidget


class Overview(QWidget):
    seek = pyqtSignal(float)
    select = pyqtSignal(float, float)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(86)
        self.pos = 0
        self.a = 0
        self.b = 0
        self.duration = 0
        self.drag = None
        self.points = None
        self.wave = None
        self.edits = []
        self.setToolTip(
            "Click to navigate. Drag for a source range. The amber cursor follows playback."
        )

    def load(self, session):
        self.duration = session.project.duration
        self.wave = session.wave
        self.points = None
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        w = self.width()
        p.fillRect(self.rect(), QColor("#10181d"))
        if not self.duration:
            p.setPen(QColor("#adbec8"))
            p.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Open a mix or drop a vocal recording here",
            )
            return
        if self.points is None or len(self.points) != w:
            self.points = [
                max(1, np.sqrt(level.max()) * 30) if len(level) else 0
                for level in np.array_split(self.wave, w)
            ]
        sx = w / self.duration
        p.fillRect(
            QRectF(self.a * sx, 0, max(2, (self.b - self.a) * sx), self.height()),
            QColor("#29484a"),
        )
        p.setPen(QColor("#65c8bd"))
        for i, y in enumerate(self.points):
            p.drawLine(QPointF(i, 35 - y), QPointF(i, 35 + y))
        for op in self.edits:
            x = op["a"] * sx
            size = 3 if op["kind"] == "pause" else max(2, (op["b"] - op["a"]) * sx)
            p.fillRect(QRectF(x, 0, size, 4), QColor("#caabff"))
        p.setPen(QColor("#a2b0b8"))
        n = max(2, w // 110)
        for i in range(n):
            t = i * self.duration / n
            p.drawText(int(i * w / n) + 4, 80, f"{int(t // 60)}:{int(t % 60):02d}")
        p.setPen(QPen(QColor("#ffb05a"), 2))
        p.drawLine(round(sx * self.pos), 0, round(sx * self.pos), 65)

    def seconds(self, e):
        return max(
            0, min(e.position().x() / self.width() * self.duration, self.duration)
        )

    def mousePressEvent(self, e):
        if self.duration:
            self.drag = self.seconds(e)

    def mouseMoveEvent(self, e):
        if self.drag is not None:
            self.a, self.b = sorted((self.drag, self.seconds(e)))
            self.update()

    def mouseReleaseEvent(self, e):
        if self.drag is None:
            return
        t = self.seconds(e)
        if abs(t - self.drag) < 0.06:
            self.seek.emit(t)
        else:
            self.select.emit(*sorted((self.drag, t)))
        self.drag = None
