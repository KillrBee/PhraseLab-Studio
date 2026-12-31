"""A focused, reversible listening pass over the current OpenVocal project."""

import numpy as np
from PyQt6.QtCore import Qt, QTimer, QRectF, QPointF
from PyQt6.QtGui import QColor, QPainter, QPen, QShortcut, QKeySequence
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
    QLabel,
    QSlider,
    QPushButton,
    QListWidget,
    QListWidgetItem,
    QSizePolicy,
    QScrollArea,
)

from .. import producer
from ..playback import Player
from .main_window import Worker, fmt
from .tutorial import open_tutorial
from .stem_panel import describe


def action(text, fn, kind=""):
    b = QPushButton(text)
    b.setAutoDefault(False)
    if kind:
        b.setObjectName(kind)
    b.clicked.connect(lambda: fn())
    return b


def caption(text="", style=""):
    w = QLabel(text)
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setObjectName(style)
    w.setWordWrap(True)
    w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return w


def line(parent, *widgets):
    row = QHBoxLayout()
    for w in widgets:
        if w is None:
            row.addStretch()
        else:
            row.addWidget(w)
    parent.addLayout(row)
    return row


class PhraseWave(QWidget):
    """Overview in original seconds, including the context used by both loops."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(82)
        self.levels = None
        self.pos = None
        self.setToolTip(
            "The colored interval is the edit. The loop also plays the lead-in and the following words."
        )

    def show_region(self, s, item):
        self.lo, self.hi = item.context(s)
        self.a, self.b = item.op["a"], item.op["b"]
        x = s.x[round(self.lo * s.s) : round(self.hi * s.s)]
        self.levels = np.array(
            [float(np.max(abs(chunk))) for chunk in np.array_split(x, 420)]
        )
        self.pos = None
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        w = self.width()
        p.fillRect(self.rect(), QColor("#10181d"))
        if self.levels is None:
            return
        sx = lambda at: (at - self.lo) * w / (self.hi - self.lo)
        p.fillRect(
            QRectF(sx(self.a), 0, max(2, sx(self.b) - sx(self.a)), 60),
            QColor("#235652"),
        )
        p.setPen(QColor("#a1b7c5"))
        for i, y in enumerate(self.levels):
            x = i * w / len(self.levels)
            v = max(1, min(28, np.sqrt(y) * 27))
            p.setPen(QColor("#90edcf" if sx(self.a) <= x <= sx(self.b) else "#708591"))
            p.drawLine(QPointF(x, 30 - v), QPointF(x, 30 + v))
        p.setPen(QColor("#b6c8d2"))
        p.drawText(5, 76, fmt(self.lo))
        p.drawText(w - 66, 76, fmt(self.hi))
        if self.pos is not None:
            p.setPen(QPen(QColor("#ffc47c"), 2))
            p.drawLine(QPointF(sx(self.pos), 0), QPointF(sx(self.pos), 60))


class ReviewDialog(QDialog):
    def __init__(self, editor):
        super().__init__(editor)
        self.editor = editor
        self.s = editor.session
        self.items = self.s.production
        scope = describe(self.s.active_target)
        self.active = None
        self.player = Player()
        self.timer = QTimer(self)
        self.timer.setInterval(35)
        self.timer.timeout.connect(self.tick)
        self.job = None
        self.pair = None
        self.side = "B"
        self.setWindowTitle("OpenVocal   /   Production assistant")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setStyleSheet("""
        QDialog{background:#171d23}
        QLabel#heading{font:600 16pt 'Segoe UI';color:#f1f7f9}
        QLabel#kicker{color:#87e4cd;font:600 10pt 'Segoe UI'}
        QLabel#detail{color:#b6c9d2;font:10pt 'Segoe UI'}
        QLabel#proposal{color:#ffca88;font:600 13pt 'Segoe UI'}
        QLabel#tip{color:#e0e8eb;background:#202b34;border-radius:5px;padding:9px}
        QListWidget#queue{background:#11191e;border:1px solid #33414b;border-radius:6px}
        QListWidget#queue::item{padding:8px;border-bottom:1px solid #26333b}
        QListWidget#queue::item:selected{background:#254744;color:white;border-left:3px solid #84e3ce}
        QPushButton{padding:7px 11px}
        QPushButton#decline{color:#ffbaab;border-color:#775349}
        QPushButton:disabled{color:#71818a}
        """)
        self.resize(
            min(997, editor.screen().availableGeometry().width() - 45),
            min(755, editor.screen().availableGeometry().height() - 80),
        )
        self.body = QWidget()
        box = QVBoxLayout(self)
        box.addWidget(self.body)
        layout = QVBoxLayout(self.body)
        layout.setContentsMargins(8, 6, 8, 5)
        layout.setSpacing(10)
        head = QLabel("Production assistant")
        head.setObjectName("heading")
        self.count = QLabel()
        self.count.setObjectName("kicker")
        line(layout, head, None, self.count)
        self.source = caption(
            self.s.project.name
            + "    /    Original vocal analysis    /    New edits · "
            + scope,
            "detail",
        )
        layout.addWidget(self.source)
        content = QHBoxLayout()
        content.setSpacing(18)
        layout.addLayout(content, 1)
        self.queue = QListWidget()
        self.queue.setMinimumWidth(264)
        self.queue.setObjectName("queue")
        content.addWidget(self.queue, 34)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content.addWidget(scroll, 66)
        page = QWidget()
        scroll.setWidget(page)
        self.scroll = scroll
        pane = QVBoxLayout(page)
        pane.setContentsMargins(0, 3, 9, 2)
        pane.setSpacing(9)
        self.tag = caption("", "kicker")
        self.title = caption("", "heading")
        self.reason = caption("", "detail")
        self.tip = caption("", "tip")
        self.value = caption("", "proposal")
        self.wave = PhraseWave()
        for w in [self.tag, self.title, self.reason, self.wave, self.value]:
            pane.addWidget(w)
        self.weight = QSlider(Qt.Orientation.Horizontal)
        self.weight.setRange(25, 150)
        self.weight.setSingleStep(5)
        self.weight.setValue(100)
        self.weightLabel = QLabel()
        self.weightLabel.setMinimumWidth(52)
        self.resetStrength = action("100%", lambda: self.weight.setValue(100))
        h = line(
            pane, QLabel("Strength"), self.weight, self.weightLabel, self.resetStrength
        )
        h.setStretch(1, 1)
        self.without = action("A   Current", lambda: self.listen("A"))
        self.withProposal = action("B   With edit", lambda: self.listen("B"))
        for b in [self.without, self.withProposal]:
            b.setCheckable(True)
        self.stopButton = action("Stop", self.stop)
        h = line(pane, self.without, self.withProposal, self.stopButton)
        h.setStretch(0, 1)
        h.setStretch(1, 1)
        pane.addWidget(self.tip)
        self.notice = caption("", "detail")
        self.notice.setMinimumHeight(38)
        pane.addWidget(self.notice)
        pane.addStretch()
        self.acceptButton = action(
            "Accept edit", lambda: self.choose("Accepted"), "primary"
        )
        self.rejectButton = action("Reject", lambda: self.choose("Rejected"), "decline")
        self.reopenButton = action("Reopen", lambda: self.choose("Pending"))
        line(pane, self.reopenButton, None, self.rejectButton, self.acceptButton)
        self.undoButton = action("Undo", lambda: self.history(False))
        self.redoButton = action("Redo", lambda: self.history(True))
        self.saveButton = action("Save session", self.save_session)
        self.doneButton = action("Back to editor", self.accept)
        line(
            layout,
            self.undoButton,
            self.redoButton,
            None,
            action("Video tutorial (F1)", self.show_tutorial),
            self.saveButton,
            self.doneButton,
        )
        self.queue.currentRowChanged.connect(self.select)
        self.weight.valueChanged.connect(self.update_amount)
        self.keys = []
        for key, fn in [
            ("F1", self.show_tutorial),
            ("A", lambda: self.listen("A")),
            ("B", lambda: self.listen("B")),
            ("Space", self.toggle),
            ("Ctrl+Z", lambda: self.history(False)),
            ("Ctrl+Y", lambda: self.history(True)),
            ("Ctrl+S", self.save_session),
        ]:
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(fn)
            self.keys.append(sc)
        initial = next(
            (i for i, it in enumerate(self.items) if it.state(self.s) == "Pending"), 0
        )
        self.populate(initial)

    def show_tutorial(self):
        if not self.job:
            open_tutorial(self, self.stop)

    def keyPressEvent(self, event):
        # Direct key events can arrive before the window shortcut map gains focus.
        if event.modifiers() == Qt.KeyboardModifier.NoModifier:
            if event.key() in (Qt.Key.Key_A, Qt.Key.Key_B):
                self.listen("A" if event.key() == Qt.Key.Key_A else "B")
                event.accept()
                return
            if event.key() == Qt.Key.Key_Space:
                self.toggle()
                event.accept()
                return
        super().keyPressEvent(event)

    def populate(self, i):
        self.queue.blockSignals(True)
        self.queue.clear()
        accepted = rejected = 0
        for it in self.items:
            state = it.state(self.s)
            accepted += int(state == "Accepted")
            rejected += int(state == "Rejected")
            title = it.location or it.title
            row = QListWidgetItem(f"{fmt(it.op['a'])}     {state}\n{title}")
            row.setToolTip(it.title + "   /   " + producer.describe(it.op))
            row.setForeground(
                QColor(
                    {
                        "Accepted": "#87e4cd",
                        "Rejected": "#98a6b3",
                        "Pending": "#e2ecf2",
                    }[state]
                )
            )
            self.queue.addItem(row)
        self.count.setText(
            f"{len(self.items) - accepted - rejected} pending     {accepted} accepted     {rejected} rejected"
        )
        self.queue.setCurrentRow(i)
        self.queue.blockSignals(False)
        self.select(i)
        self.undoButton.setEnabled(bool(self.s.undos))
        self.redoButton.setEnabled(bool(self.s.redos))

    def select(self, i):
        if i < 0 or self.job:
            return
        self.stop()
        self.pair = None
        self.side = "B"
        self.active = it = self.items[i]
        self.scroll.verticalScrollBar().setValue(0)
        self.wave.show_region(self.s, it)
        state = it.state(self.s)
        accepted = state == "Accepted"
        self.tag.setText(
            f"{it.category.upper()}     /     {fmt(it.op['a'])} to {fmt(it.op['b'])}     /     {state}"
        )
        self.title.setText(it.title)
        self.reason.setText(it.evidence)
        self.tip.setText(it.listen)
        self.weight.setEnabled(not accepted)
        self.resetStrength.setEnabled(not accepted)
        op = next((op for op in self.s.ops if op.get("proposal") == it.id), {})
        self.weight.blockSignals(True)
        self.weight.setValue(int(op.get("weight", 100)))
        self.weight.blockSignals(False)
        self.without.setText("A   Without edit" if accepted else "A   Current")
        self.acceptButton.setEnabled(not accepted)
        self.rejectButton.setEnabled(state != "Rejected")
        self.reopenButton.setEnabled(state != "Pending")
        self.update_amount()

    def update_amount(self, *_):
        self.stop()
        self.pair = None
        self.value.setText(producer.describe(self.active.trial(self.weight.value())))
        self.weightLabel.setText(f"{self.weight.value()}%")
        self.hint()

    def hint(self):
        warning = producer.conflicts(self.s, self.active)
        self.notice.setText(
            warning
            or "A and B loop in context at the same gain. Only this suggestion changes. Space stops or replays."
        )

    def prepare(self, then):
        if self.job:
            return
        if self.pair is not None:
            then()
            return
        it = self.active
        weight = self.weight.value()
        self.notice.setText("Rendering both versions with your current edits...")
        self.body.setEnabled(False)
        self.after = then
        self.job = Worker(lambda progress: producer.compare(self.s, it, weight))
        self.job.finished.connect(self.ready)
        self.job.start()

    def ready(self):
        job = self.job
        self.job = None
        self.body.setEnabled(True)
        job.deleteLater()
        if job.error:
            self.stop()
            self.notice.setText(job.error)
            return
        self.pair = job.result
        self.after()

    def listen(self, side):
        if self.job:
            return
        self.side = side
        self.prepare(self.play)

    def play(self):
        try:
            at = self.player.position if self.player.stream else self.pair.region[0]
            self.pair.start(self.player, self.side, at)
            self.without.setChecked(self.side == "A")
            self.withProposal.setChecked(self.side == "B")
            self.timer.start()
            self.hint()
        except Exception as ex:
            self.stop()
            self.notice.setText(f"Playback error. {ex}")

    def tick(self):
        self.wave.pos = self.player.position
        self.wave.update()

    def stop(self):
        self.timer.stop()
        if self.player.stream:
            self.player.stop()
        self.without.setChecked(False)
        self.withProposal.setChecked(False)
        self.wave.pos = None
        self.wave.update()

    def toggle(self):
        if self.player.stream:
            self.stop()
        else:
            self.listen(self.side)

    def choose(self, choice):
        if self.job:
            return
        self.stop()
        if choice == "Accepted":
            self.prepare(lambda: self.apply_decision(choice))
        else:
            self.apply_decision(choice)

    def apply_decision(self, choice):
        i = self.queue.currentRow()
        try:
            producer.decide(self.s, self.active, choice, self.weight.value())
        except Exception as ex:
            self.notice.setText(str(ex))
            return
        if choice != "Pending":
            i = next(
                (
                    j % len(self.items)
                    for j in range(i + 1, i + len(self.items))
                    if self.items[j % len(self.items)].state(self.s) == "Pending"
                ),
                i,
            )
        self.sync(i)

    def sync(self, i):
        self.editor.refresh(True)
        self.editor.switch("B" if self.s.instructions() else "A")
        self.populate(i)

    def history(self, redo):
        if self.job:
            return
        self.stop()
        before = [it.state(self.s) for it in self.items]
        self.s.undo(redo)
        i = next(
            (i for i, it in enumerate(self.items) if it.state(self.s) != before[i]),
            self.queue.currentRow(),
        )
        self.sync(i)

    def save_session(self):
        if self.job:
            return
        self.stop()
        self.editor.save()
        if not self.s.dirty:
            self.notice.setText(
                "Review decisions and edits are saved with the session."
            )

    def done(self, result):
        if self.job:
            return
        self.stop()
        self.pair = None
        self.editor.focus(*self.active.context(self.s))
        self.editor.switch("B" if self.s.instructions() else "A")
        super().done(result)

    def closeEvent(self, event):
        if self.job:
            event.ignore()
        else:
            super().closeEvent(event)
