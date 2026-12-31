"""OpenVocal desktop with PhraseLab rendering and native stereo playback."""

import json
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..playback import Player
from .. import routing
from .stem_panel import StemPanel, StemOptions, describe
from ..session import NoteBlob, Session, separate
from .overview import Overview
from .tutorial import open_tutorial
from .widgets.piano_roll import PianoRoll
from .widgets.pitch_canvas import PitchCanvas
from .widgets.toolbar import EditorToolbar
from .widgets.transport import TransportBar

TOOLS = {
    "shift": (
        "Transpose",
        1,
        -6,
        6,
        0.1,
        " st",
        "Shift the chosen range in semitones. Vocals use Praat. Other stems and full mix use Rubber Band.",
    ),
    "duck": (
        "Make space   /   Backing gain",
        -2,
        -12,
        0,
        0.5,
        " dB",
        "Make the backing quieter under a word. Timing stays fixed.",
    ),
    "pause": (
        "Insert a pause",
        0.18,
        0.01,
        4,
        0.01,
        " s",
        "Insert silence at In across both channels. Later music moves with the vocal.",
    ),
    "stretch": (
        "Stretch phrase",
        0.2,
        -4,
        4,
        0.01,
        " s",
        "Add or subtract time across the stereo mix. Use 68% to 150% of the original duration.",
    ),
    "gain": (
        "Mix gain",
        -1.5,
        -12,
        9,
        0.1,
        " dB",
        "Adjust both channels with a short fade at each edge.",
    ),
    "offset": (
        "Nudge vocal",
        0.06,
        -0.5,
        0.5,
        0.01,
        " s",
        "Move only this vocal earlier or later. Include the consonants and leave space in the destination.",
    ),
    "deess": (
        "Soften sibilance",
        -3,
        -9,
        0,
        0.25,
        " dB",
        "Reduce vocal energy above 5.4 kHz on a selected consonant.",
    ),
    "voicelevel": (
        "Vocal gain",
        1,
        -12,
        9,
        0.1,
        " dB",
        "Lift or soften the voice. Check for choir leakage.",
    ),
    "tune": (
        "Vocal glide",
        75,
        0,
        100,
        1,
        " %",
        "Pull pitch toward the selected notes. Use a single sung vowel and keep shifts within six semitones.",
    ),
    "snap": (
        "Tune to scale",
        35,
        0,
        100,
        1,
        " %",
        "Pull individual pitch frames toward a major or minor scale.",
    ),
    "modulation": (
        "Vibrato depth",
        65,
        0,
        175,
        1,
        " %",
        "Change rapid pitch variations around the slower pitch curve. Original depth is 100%.",
    ),
    "drive": (
        "Energized",
        40,
        0,
        100,
        1,
        " %",
        "Add presence and soft saturation to the voice.",
    ),
    "air": (
        "Ethereal",
        40,
        0,
        100,
        1,
        " %",
        "Send the selection to a stereo reverb. The tail trails into the next phrase.",
    ),
    "soft": (
        "Subdued",
        50,
        0,
        100,
        1,
        " %",
        "Attenuate highs and reduce vocal level for a softer delivery.",
    ),
}

STYLE = """
QWidget{background:#171d23;color:#e6eeee;font:10pt 'Segoe UI'}
QMainWindow,QMenuBar,QStatusBar{background:#12171d}
QLabel#brand{font:bold 15pt 'Segoe UI';color:#86e6cf}
QLabel#muted{color:#a9b9c4;font-size:9pt}
QLabel#title{font:600 12pt 'Segoe UI';color:#f3f6f5}
QPushButton,QToolButton,QComboBox,QDoubleSpinBox{border:1px solid #39444d;background:#212c34;padding:5px;border-radius:4px}
QPushButton:hover,QToolButton:hover{border-color:#83e7cc}
QPushButton:checked,QToolButton:checked,QPushButton#primary{background:#80e1ca;color:#142527;font-weight:600}
QPushButton:disabled{color:#748088}
QListWidget{background:#12171d;border:1px solid #33414b;border-radius:4px}
QListWidget::item{padding:5px}
QListWidget::item:selected{background:#29514d}
QSlider::groove:horizontal{height:4px;background:#435360}
QSlider::handle:horizontal{background:#81dcc9;width:11px;border-radius:5px;margin:-4px 0}
QScrollArea{border:none}
QToolTip{color:#ffffff;background:#253539}
"""


class Worker(QThread):
    progress = pyqtSignal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.error = None

    def run(self):
        try:
            self.result = self.fn(self.progress.emit)
        except Exception as e:
            self.error = str(e) or type(e).__name__


def label(text, style="muted"):
    w = QLabel(text)
    w.setObjectName(style)
    w.setWordWrap(True)
    return w


def row(*widgets):
    w = QWidget()
    layout = QHBoxLayout(w)
    layout.setContentsMargins(0, 0, 0, 0)
    for child in widgets:
        if child is None:
            layout.addStretch()
        else:
            layout.addWidget(child)
    return w


def button(text, fn, primary=False):
    w = QPushButton(text)
    w.clicked.connect(lambda: fn())
    if primary:
        w.setObjectName("primary")
    return w


def spin(low, high, val, step, suffix=""):
    w = QDoubleSpinBox()
    w.setDecimals(3 if step <= 0.01 else 1 if step < 1 else 0)
    w.setRange(low, high)
    w.setSingleStep(step)
    w.setValue(val)
    w.setSuffix(suffix)
    w.setKeyboardTracking(False)
    return w


def fmt(t):
    return f"{int(t // 60)}:{t % 60:05.2f}"


def meter_text(m):
    return f"{m['lufs']:.1f} LUFS    {m['peak']:.1f} dBTP    {m['lra']:.1f} LU range"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.session = None
        self.review_window = None
        self.open_review_on_load = False
        self.project = None
        self.job = None
        self.pos = 0
        self.player = Player()
        self.mode = "A"
        self.setWindowTitle("PhraseLab Studio")
        self.setAcceptDrops(True)
        self.resize(1410, 890)
        self.setStyleSheet(STYLE)
        central = QWidget()
        self.setCentralWidget(central)
        box = QVBoxLayout(central)
        box.setContentsMargins(14, 6, 14, 8)
        self.title = label("Open a track to begin", "title")
        self.title.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.labels = label("Stereo   /   Local processing")
        self.labels.setWordWrap(False)
        box.addWidget(
            row(
                label("PhraseLab Studio", "brand"),
                button("Open stems", self.open_stems, True),
                button("Open mix", self._on_open),
                button("Open solo", lambda: self._on_open("solo")),
                *(
                    [
                        button(
                            separate.DEMO_INFO.get("label", "Demo"),
                            lambda: self.load_audio(separate.DEMO),
                        )
                    ]
                    if separate.DEMO and separate.DEMO.is_file()
                    else []
                ),
                button("Production assistant", self.production_assistant, True),
                None,
                button("Undo", self._on_undo),
                button("Redo", self._on_redo),
                button("Save session", self.save),
                button("Export", self._on_export),
            )
        )
        self.panel = QWidget()
        layout = QHBoxLayout(self.panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        box.addWidget(self.panel, 1)
        l = QVBoxLayout()
        layout.addLayout(l, 1)
        l.addWidget(row(self.title, self.labels))
        l.itemAt(0).widget().layout().setStretch(0, 1)
        self.stems = StemPanel()
        self.stems.write.clicked.connect(self.export_stems)
        self.stems.changed.connect(self.target_changed)
        l.addWidget(self.stems)
        self.overview = Overview()
        self.overview.seek.connect(self.go)
        self.overview.select.connect(self.focus)
        l.addWidget(self.overview)
        self.toolbar = EditorToolbar(self)
        l.addWidget(self.toolbar)
        self.pitch_canvas = c = PitchCanvas(self)
        self.piano_roll = PianoRoll(self)
        self.piano_roll.setFixedWidth(60)
        l.addWidget(row(self.piano_roll, c), 1)
        l.addWidget(
            row(
                button("−", c.zoom_out),
                button("+", c.zoom_in),
                button("Fit range", self.fit),
                button("All", c.zoom_fit),
                label(
                    "Ctrl + drag for a range   •   Wheel to pan   •   Ctrl + wheel to zoom"
                ),
                None,
            )
        )
        self.modes = {}
        audition = row()
        for k, title in [
            ("A", "A   Original"),
            ("B", "B   Edited"),
            ("Vocals", "Vocals"),
            ("Backing", "Backing"),
            ("Stem A", "Solo original"),
            ("Stem B", "Solo edited"),
        ]:
            w = button(title, lambda k=k: self.switch(k))
            w.setCheckable(True)
            self.modes[k] = w
            if k.startswith("Stem"):
                w.hide()
            audition.layout().addWidget(w)
        audition.layout().addWidget(button("Play range", self.play_range))
        self.modes["A"].setChecked(True)
        l.addWidget(audition)
        self.transport = t = TransportBar()
        l.addWidget(t)
        self.hint = label(
            "Open stems separates instruments locally. Open mix isolates vocals. Open solo treats the entire track as a voice."
        )
        self.hint.setMinimumHeight(27)
        box.addWidget(self.hint)
        sidebar = QScrollArea()
        sidebar.setWidgetResizable(True)
        sidebar.setFixedWidth(306)
        layout.addWidget(sidebar)
        side = QWidget()
        sidebar.setWidget(side)
        s = QVBoxLayout(side)
        s.setContentsMargins(4, 4, 8, 8)
        s.setSpacing(8)
        s.addWidget(label("PhraseLab", "title"))
        self.mark = QComboBox()
        self.mark.activated.connect(self.jump)
        s.addWidget(self.mark)
        self.a = spin(0, 1000, 0, 0.01)
        self.b = spin(0, 1000, 1, 0.01)
        for w in [self.a, self.b]:
            w.editingFinished.connect(self.fields)
        s.addWidget(row(QLabel("In"), self.a, QLabel("Out"), self.b))
        self.span = label("Source seconds")
        s.addWidget(self.span)
        self.tool = QComboBox()
        for k, info in TOOLS.items():
            self.tool.addItem(info[0], k)
        self.tool.setCurrentIndex(self.tool.findData("duck"))
        self.tool.currentIndexChanged.connect(self.configure)
        s.addWidget(self.tool)
        self.desc = label("")
        self.desc.setMinimumHeight(47)
        s.addWidget(self.desc)
        self.notes = [QComboBox(), QComboBox()]
        for pick in self.notes:
            for m in range(38, 81):
                pick.addItem(NoteBlob.midi_to_note_name(m), m)
        for pick in self.notes:
            pick.currentIndexChanged.connect(self.update_glide)
        self.glide = row(self.notes[0], QLabel("to"), self.notes[1])
        s.addWidget(self.glide)
        self.root = QComboBox()
        self.root.addItems(
            ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
        )
        self.scale = QComboBox()
        self.scale.addItems(["minor", "major"])
        self.keyrow = row(self.root, self.scale)
        s.addWidget(self.keyrow)
        self.amount = spin(0, 100, 1, 1)
        s.addWidget(row(QLabel("Amount"), self.amount))
        self.apply_btn = button("Apply and audition", self.apply, True)
        s.addWidget(self.apply_btn)
        self.log = QListWidget()
        self.log.setMinimumHeight(75)
        self.log.setMaximumHeight(164)
        self.log.itemClicked.connect(self.show_edit)
        s.addWidget(label("Edit list", "title"))
        s.addWidget(self.log, 1)
        self.master = QCheckBox("Master with constant gain")
        self.master.setChecked(True)
        s.addWidget(self.master)
        self.target = spin(-30, -8, -14, 0.1, " LUFS")
        self.ceiling = spin(-6, -0.3, -1.5, 0.1, " dBTP")
        self.master.toggled.connect(self.master_changed)
        self.target.valueChanged.connect(self.master_changed)
        self.ceiling.valueChanged.connect(self.master_changed)
        s.addWidget(row(self.target, self.ceiling))
        s.addWidget(label("Peak ceiling takes priority. Turn off for a raw edit."))
        s.addWidget(button("Export 24-bit WAV or FLAC", self._on_export))
        s.addStretch()
        self.configure()
        self.panel.setEnabled(False)
        self.toolbar.info_label.hide()
        t.play_clicked.connect(self._on_play)
        t.stop_clicked.connect(self._on_stop)
        t.pause_clicked.connect(self.pause)
        t.loop_toggled.connect(self.loop_change)
        t.position_changed.connect(self.go)
        c.view_changed.connect(self.piano_roll.update_view)
        c.blob_selected.connect(self.selected)
        c.blob_modified.connect(self.changed)
        c.range_requested.connect(self.setrange)
        c.seek_requested.connect(self.seek)
        c.status_message.connect(self.tell)
        self.toolbar.tool_changed.connect(c.set_tool)
        self.toolbar.snap_mode_changed.connect(c.set_snap_mode)
        self.toolbar.scale_changed.connect(c.set_scale)
        self.toolbar.correct_pitch_requested.connect(c.correct_pitch)
        self.toolbar.correct_slider.setValue(70)
        self.timer = QTimer(self)
        self.timer.setInterval(32)
        self.timer.timeout.connect(self.tick)
        self.menus()

    def menus(self):
        def entry(menu, title, key, fn):
            action = QAction(title, self)
            action.triggered.connect(lambda: fn())
            if key:
                action.setShortcut(QKeySequence(key))
            menu.addAction(action)

        file = self.menuBar().addMenu("File")
        for name, key, fn in [
            ("Open stems", "Ctrl+Alt+O", self.open_stems),
            ("Open mix", "Ctrl+O", self._on_open),
            ("Open mix with aligned vocal stem", "", self.import_pair),
            ("Open session", "Ctrl+Shift+O", self.open_session),
            ("Save session", "Ctrl+S", self.save),
            ("Import PhraseLab JSON", "", self.import_recipe),
            ("Export audio", "Ctrl+E", self._on_export),
            ("Export note guide MIDI", "", self.guide),
            ("Quit", "Ctrl+Q", self.close),
        ]:
            entry(file, name, key, fn)
        edit = self.menuBar().addMenu("Edit")
        for name, key, fn in [
            ("Undo", "Ctrl+Z", self._on_undo),
            ("Redo", "Ctrl+Y", self._on_redo),
            ("Select all notes", "Ctrl+A", self.select_all),
            ("Correct pitch", "Ctrl+Shift+P", self.toolbar.correct_btn.click),
            ("Zoom to fit", "Ctrl+0", self.pitch_canvas.zoom_fit),
            ("Play / Pause", "Space", self.toggle),
            ("Stop", "Escape", self._on_stop),
            ("Loop", "L", self.transport.loop_btn.click),
            ("Original", "A", lambda: self.switch("A")),
            ("Edited", "B", lambda: self.switch("B")),
        ]:
            entry(edit, name, key, fn)
        tools = self.menuBar().addMenu("Tools")
        entry(tools, "Production assistant", "Ctrl+R", self.production_assistant)
        for i, w in enumerate(self.toolbar.tool_group.buttons()):
            entry(tools, w.text(), str(i + 1), w.click)
        entry(
            tools,
            "Cycle snapping",
            "S",
            lambda: self.toolbar.snap_combo.setCurrentIndex(
                (self.toolbar.snap_combo.currentIndex() + 1) % 3
            ),
        )
        help_menu = self.menuBar().addMenu("Help")
        entry(
            help_menu,
            "Watch video tutorial (4:20)",
            "F1",
            lambda: open_tutorial(self, self.pause),
        )
        entry(help_menu, "Open tutorial folder", "", lambda: open_tutorial(self))
        help_menu.addSeparator()
        entry(
            help_menu,
            "About OpenVocal",
            "",
            lambda: QMessageBox.information(
                self,
                "OpenVocal 0.3",
                "Windows stereo edition with PhraseLab. Vocal pitch assumes one voice. Choir and instrument leakage can affect the result.",
            ),
        )

    def tell(self, text, err=False):
        self.hint.setText(str(text))
        self.hint.setStyleSheet("color:" + ("#ffa788" if err else "#97ddce"))

    def busy(self, fn, then, msg):
        if self.job:
            return
        self.pause()
        self.centralWidget().setEnabled(False)
        self.menuBar().setEnabled(False)
        self.tell(msg)
        self.job = Worker(fn)
        self.after = then
        self.job.progress.connect(self.tell)
        self.job.finished.connect(self.finished)
        self.job.start()

    def finished(self):
        job = self.job
        self.job = None
        self.centralWidget().setEnabled(True)
        self.menuBar().setEnabled(True)
        if job.error:
            self.tell(job.error, True)
        else:
            try:
                self.after(job.result)
            except Exception as ex:
                self.tell(str(ex), True)
        job.deleteLater()

    def confirm(self):
        return (
            not self.session
            or not self.session.dirty
            or QMessageBox.question(
                self,
                "Unsaved edits",
                "Discard unsaved edits?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            == QMessageBox.StandardButton.Yes
        )

    def choose(self, title):
        return QFileDialog.getOpenFileName(
            self, title, "", "Audio (*.wav *.flac *.mp3 *.ogg *.aiff)"
        )[0]

    def _on_open(self, mode="ai"):
        path = self.choose("Choose recording")
        if path:
            self.load_audio(path, mode)

    def open_stems(self):
        if self.job or self.review_window:
            return
        path = self.choose("Choose a mix for stem separation")
        if path:
            dialog = StemOptions(self)
            if dialog.exec():
                self.load_audio(path, options=dialog.options())

    def target_changed(self):
        if not self.session or not self.session.parts:
            return
        self.pause()
        self.session.active_target = self.stems.target()
        self.scope_hint()

    def scope_hint(self):
        k = self.tool.currentData()
        if not k:
            return
        hint = TOOLS[k][-1]
        if (
            self.session
            and self.session.parts
            and self.session.active_target is not None
        ):
            hint = (
                describe(self.session.active_target)
                + "   /   "
                + {
                    "gain": "Change level with short edge fades.",
                    "duck": "Attenuate the target range.",
                    "voicelevel": "Change level with short edge fades.",
                    "pause": "Insert silence at In. Later audio on the target moves.",
                    "offset": "Move this range earlier or later within the track.",
                    "stretch": "Change duration. Later audio on the target moves.",
                    "deess": "Reduce energy above 5.4 kHz.",
                    "tune": "Pitch glide needs a single clear pitched voice.",
                    "snap": "Scale correction needs one clear pitch.",
                    "modulation": "Vibrato editing needs one clear pitch.",
                    "shift": "Transpose the target by up to six semitones.",
                    "drive": "Apply saturation and presence.",
                    "soft": "Attenuate highs and reduce level.",
                    "air": "Add a stereo reverb tail.",
                }[k]
            )
        self.desc.setText(hint)

    def export_stems(self):
        if self.job or not self.session or not self.session.parts:
            return
        target = QFileDialog.getSaveFileName(
            self,
            "New folder for pre-bus WAV stems",
            self.project.name + " stems",
            "All files (*)",
        )[0]
        if target:
            selected = self.stems.selected()
            self.busy(
                lambda _: routing.export_parts(self.session, target, selected),
                lambda p: self.tell(
                    "Exported "
                    + describe(selected)
                    + " before full-mix processing to "
                    + str(p)
                ),
                "Writing aligned 32-bit float stems…",
            )

    def import_pair(self):
        p = self.choose("Choose original mix")
        if p:
            stem = self.choose("Choose synchronized vocal")
            if stem:
                self.load_audio(p, stem)

    def load_audio(self, path, stem="ai", recipe=None, *, options=None):
        if self.job or self.review_window or not self.confirm():
            return

        def read(progress):
            ses = Session(path, stem, progress, options=options)
            if recipe:
                ses.apply_recipe(recipe)
            return ses

        self.busy(read, self.install, "Reading recording")

    def master_changed(self, *_):
        if self.session:
            self.session.mastering = dict(
                master=self.master.isChecked(),
                target=self.target.value(),
                ceiling=self.ceiling.value(),
            )
            self.update_title()

    def update_title(self):
        self.setWindowTitle(
            "PhraseLab Studio   /   "
            + self.project.name
            + (" *" if self.session.dirty else "")
        )

    def install(self, session):
        self.session = session
        self.stems.configure(session)
        for k in ("Stem A", "Stem B"):
            self.modes[k].setVisible(bool(session.parts))
        self.scope_hint()
        self.project = p = session.project
        settings = session.mastering.copy()
        self.master.setChecked(settings["master"])
        self.target.setValue(settings["target"])
        self.ceiling.setValue(settings["ceiling"])
        self.panel.setEnabled(True)
        self.title.setText(p.name)
        self.labels.setText(meter_text(session.source))
        self.transport.set_duration(p.duration)
        self.overview.load(session)
        self.mark.clear()
        self.mark.addItem("Jump to a phrase…")
        for name, a, b, k in session.reviews:
            self.mark.addItem(fmt(a) + "   " + name)
        self.a.setMaximum(p.duration - 0.06)
        self.b.setMaximum(p.duration)
        self.pitch_canvas.set_project(p)
        self.refresh()
        self.transport.loop_btn.setChecked(False)
        if (
            session.key == separate.DEMO_INFO.get("key")
            and "focus" in separate.DEMO_INFO
        ):
            self.toolbar.scale_type_combo.setCurrentIndex(1)
            self.focus(*separate.DEMO_INFO["focus"])
            self.tool.setCurrentIndex(
                self.tool.findData("tune" if not session.instructions() else "duck")
            )
        else:
            self.focus(0, min(8, p.duration))
        self.switch("A")
        self.tell(
            f"{len(p.blobs)} note segments  •  {session.s} Hz  •  Drag notes to pitch, edges to stretch the stereo timeline. Check solo for choir bleed."
        )

        if session.parts:
            self.tell(
                "The piano roll shows vocal timing. Highlight stems for edits and solo. Full mix processes the result after stem edits."
            )
        if self.open_review_on_load:
            self.open_review_on_load = False
            QTimer.singleShot(0, self.production_assistant)

    def production_assistant(self):
        if self.job:
            return
        if not self.session:
            self.tell("Open a recording first, then choose Production assistant.")
            return
        self.pause()
        if self.session.production is not None:
            self.show_review(self.session.production)
            return
        from ..producer import analyse

        self.busy(
            lambda progress: analyse(self.session, progress),
            self.show_review,
            "Analyzing the recording locally...",
        )

    def show_review(self, items):
        from .producer_dialog import ReviewDialog

        self.session.production = items
        if not items:
            self.tell(
                "No clear candidates found. Use a longer vocal section or check your stem."
            )
            return
        self.tell(
            "Review the suggestions individually. Save the session to keep your decisions."
        )
        dialog = ReviewDialog(self)
        self.review_window = dialog
        dialog.finished.connect(self.close_review)
        dialog.open()

    def close_review(self, *_):
        dialog = self.review_window
        self.review_window = None
        dialog.deleteLater()
        if self.session.dirty:
            self.tell("Save the session to keep your edits and review decisions.")

    def fields(self):
        if self.session:
            self.setrange(self.a.value(), self.b.value())

    def setrange(self, a, b):
        if not self.session:
            return
        self.pause()
        a = min(self.project.duration - 0.06, max(0, a))
        b = max(a + 0.06, min(self.project.duration, b))
        self.a.setValue(a)
        self.b.setValue(b)
        self.overview.a = a
        self.overview.b = b
        self.span.setText(f"{b - a:.3f} s selected   /   original time")
        self.pitch_canvas.band_range(a, b)
        self.seek(a)
        self.guess()

    def focus(self, a, b):
        self.setrange(a, b)
        self.fit()

    def fit(self):
        if not self.project:
            return
        a, b = self.overview.a, self.overview.b
        self.pitch_canvas.focus_time(a - 0.2, b + 0.2)

    def go(self, t):
        self.pause()
        self.seek(t)
        c = self.pitch_canvas
        c.view_transform.x_offset = (
            t * c.view_transform.pixels_per_second - c.width() * 0.25
        )
        c.refresh()

    def seek(self, t):
        if self.player.stream:
            self.pause()
        self.pos = t
        self.transport.set_position(t)
        self.pitch_canvas.set_playhead_position(t)
        self.overview.pos = t
        self.overview.update()

    def jump(self, i):
        if not i:
            return
        _, a, b, k = self.session.reviews[i - 1]
        self.focus(a, b)
        self.tool.setCurrentIndex(self.tool.findData(k))

    def guess(self):
        if self.project:
            a = self.overview.a
            b = self.overview.b
            blobs = self.project.get_blobs_in_range(a, b)
            pitch = (
                round(
                    max(
                        blobs, key=lambda n: min(n.end_time, b) - max(n.start_time, a)
                    ).shifted_midi
                )
                if blobs
                else 60
            )
            pitch = max(40, min(pitch, 80))
            self.notes[0].setCurrentIndex(pitch - 38)
            self.notes[1].setCurrentIndex(max(0, pitch - 41))
        self.update_glide()

    def selected(self, id):
        b = self.project.get_blob_by_id(id)
        self.setrange(b.start_time, b.end_time)
        self.toolbar.set_info(NoteBlob.midi_to_note_name(round(b.shifted_midi)))
        self.tell(
            f"Note {id}     {b.shift_semitones:+.2f} semitones     {b.stretch_ratio:.3f}x length"
        )

    def select_all(self):
        if self.project:
            for b in self.project.blobs:
                b.select()
            self.pitch_canvas.viewport().update()

    def update_glide(self, *_):
        self.pitch_canvas.draft_glide = (
            (
                self.overview.a,
                self.overview.b,
                self.notes[0].currentData(),
                self.notes[1].currentData(),
            )
            if self.project and self.tool.currentData() == "tune"
            else None
        )
        self.pitch_canvas.viewport().update()

    def configure(self):
        k = self.tool.currentData()
        _, val, lo, hi, step, unit, hint = TOOLS[k]
        self.scope_hint()
        self.amount.setDecimals(2 if step < 0.1 else 1 if step < 1 else 0)
        self.amount.setRange(lo, hi)
        self.amount.setSingleStep(step)
        self.amount.setSuffix(unit)
        self.amount.setValue(val)
        self.glide.setVisible(k == "tune")
        self.keyrow.setVisible(k == "snap")
        self.guess()

    def show_edit(self, item):
        op = self.overview.edits[self.log.row(item)]
        self.focus(op["a"], op["b"])
        k = op["kind"]
        if self.session.parts:
            self.session.active_target = op.get("target")
            self.stems.configure(self.session)
            self.scope_hint()
        self.tool.setCurrentIndex(self.tool.findData(k))
        if k == "tune":
            self.notes[0].setCurrentIndex(round(op["amount"]) - 38)
            self.notes[1].setCurrentIndex(round(op["endPitch"]) - 38)
        if k == "snap":
            self.root.setCurrentIndex(op.get("root", 0))
            self.scale.setCurrentText(op.get("scale", "minor"))
        self.amount.setValue(op.get("strength", op["amount"]))
        self.tell("Reviewing an applied edit. Apply again stacks another pass.")

    def apply(self):
        k = self.tool.currentData()
        val = self.amount.value()
        op = dict(a=self.overview.a, b=self.overview.b, amount=val, kind=k)
        if k == "tune":
            op.update(
                amount=self.notes[0].currentData(),
                endPitch=self.notes[1].currentData(),
                strength=val,
            )
        if k == "snap":
            op.update(root=self.root.currentIndex(), scale=self.scale.currentText())
        if (
            k == "offset"
            and not 0 <= op["a"] + val < op["b"] + val <= self.project.duration
        ):
            return self.tell("Moved phrase would exceed the track.", True)
        self.session.ops.append(self.session.targeted(op))
        if self.changed():
            self.play_range()

    def changed(self, *args):
        self.pause()
        try:
            self.session.capture_note_targets()
            if not self.session.commit():
                return False
        except Exception as exc:
            self.refresh(True)
            self.tell(str(exc), True)
            return False
        self.refresh()
        self.switch("B")
        self.tell("Edit queued. Press Space to hear B. Undo removes the latest change.")
        return True

    def refresh(self, rebuild=False):
        s = self.session
        if rebuild:
            c = self.pitch_canvas
            v = c.view_transform
            prev = (v.pixels_per_second, v.x_offset, v.y_offset, v.pixels_per_semitone)
            c.set_project(self.project)
            v.pixels_per_second, v.x_offset, v.y_offset, v.pixels_per_semitone = prev
            c.refresh()
        self.log.clear()
        self.overview.edits = s.instructions()
        self.overview.update()
        for o in self.overview.edits:
            name = (
                "Shift" if o["kind"] == "shift" else TOOLS[o["kind"]][0].split("   ")[0]
            )
            amount = f"{o['amount']:+.2f}" + (
                " st" if o["kind"] == "shift" else TOOLS[o["kind"]][5]
            )
            if o["kind"] == "tune":
                note = NoteBlob.midi_to_note_name
                amount = f"{note(int(o['amount']))} to {note(int(o['endPitch']))}  {o['strength']:.0f}%"
            dest = (
                describe(routing.destinations(o, s.parts)) + "   /   "
                if s.parts
                else ""
            )
            self.log.addItem(f"{fmt(o['a'])}   {dest}{name}   {amount}")
            self.log.item(self.log.count() - 1).setToolTip(dest + name + "   " + amount)
            self.log.item(self.log.count() - 1).setData(
                Qt.ItemDataRole.UserRole, [o["a"], o["b"]]
            )
        self.log.scrollToBottom()
        self.update_title()
        self.labels.setText("A   " + meter_text(s.source))

    def _on_undo(self, redo=False):
        if self.session:
            self.pause()
            self.session.undo(redo)
            self.refresh(True)
            self.switch("B" if self.session.instructions() else "A")
            self.tell("Redo" if redo else "Undo")

    def _on_redo(self):
        self._on_undo(True)

    def save(self):
        if not self.session:
            return
        path = QFileDialog.getSaveFileName(
            self.review_window or self,
            "Save session",
            self.project.name + ".ovp",
            "OpenVocal (*.ovp)",
        )[0]
        if path:

            def saved(_):
                self.refresh()
                self.tell("Saved " + path)

            if self.session.parts and not self.review_window:
                self.busy(
                    lambda _: self.session.save(path),
                    saved,
                    "Saving project and verifying original stem files…",
                )
                return
            try:
                self.session.save(path)
                saved(None)
            except Exception as ex:
                self.tell(ex, True)

    def open_session(self):
        path = QFileDialog.getOpenFileName(
            self, "Open saved session", "", "OpenVocal (*.ovp)"
        )[0]
        if path:
            self.open_path(path)

    def open_path(self, path):
        if Path(path).suffix.lower() != ".ovp":
            self.load_audio(path)
            return
        try:
            if self.job or self.review_window or not self.confirm():
                return
            self.busy(
                lambda progress: Session.reopen(path, progress),
                self.install,
                "Checking recording and linked stems…",
            )
        except Exception as ex:
            self.tell(ex, True)

    def import_recipe(self):
        if not self.session:
            return self.tell("Open the corresponding mix first.")
        path = QFileDialog.getOpenFileName(
            self, "Import PhraseLab edits", "", "PhraseLab (*.json)"
        )[0]
        if path:
            try:
                obj = json.loads(Path(path).read_text(encoding="utf-8-sig"))
                if obj["version"] != 1:
                    raise ValueError("Choose a PhraseLab v1 recipe.")
                self.pause()
                self.session.apply_recipe(obj)
                self.target.setValue(float(obj.get("target", -14)))
                self.ceiling.setValue(float(obj.get("ceiling", -1.5)))
                self.refresh()
                self.switch("B")
                if self.session.ops:
                    self.show_edit(self.log.item(self.log.count() - 1))
                self.tell("Imported phrase operations. Undo reverses import.")
            except Exception as ex:
                self.tell(ex, True)

    def guide(self):
        if not self.session:
            return
        from ..midi import write_guide

        path = QFileDialog.getSaveFileName(
            self,
            "Export selected notes or all if none selected",
            self.project.name + " notes.mid",
            "MIDI (*.mid)",
        )[0]
        if path:
            try:
                write_guide(self.session, path)
                self.tell("Saved note centers to " + path)
            except Exception as ex:
                self.tell(ex, True)

    def _on_export(self):
        if not self.session:
            return
        path = QFileDialog.getSaveFileName(
            self,
            "Export to a new file",
            self.project.name + " - OpenVocal.wav",
            "24-bit WAV (*.wav);;24-bit FLAC (*.flac)",
            options=QFileDialog.Option.DontConfirmOverwrite,
        )[0]
        if path:
            self.export_to(path)

    def export_to(self, path):
        settings = (self.ceiling.value(), self.target.value(), self.master.isChecked())
        self.busy(
            lambda _: self.session.export(path, *settings),
            lambda m: self.tell("Verified   " + meter_text(m) + "   •   " + str(path)),
            "Rendering and checking stereo output…",
        )

    def switch(self, mode):
        if not self.session:
            return
        resume = bool(self.player.stream)
        self.pause()
        self.mode = mode
        if mode in ["A", "B"]:
            m = self.session.source if mode == "A" else self.session.level
            self.labels.setText(
                mode + "   " + meter_text(m) if m else "B   Render on play"
            )
        else:
            self.labels.setText("Source   /   " + mode)
        for k, w in self.modes.items():
            w.setChecked(k == mode)
        if resume:
            self._on_play()

    def play_range(self):
        self.pause()
        self.transport.loop_btn.setChecked(True)
        self.seek(self.overview.a)
        self._on_play()

    def toggle(self):
        if self.player.stream:
            self.pause()
        else:
            self._on_play()

    def loop_change(self, *_):
        if self.player.stream:
            self.pause()
            self._on_play()

    def _on_play(self):
        if not self.session or self.job:
            return
        if (
            self.mode in ["A", "B"]
            and self.session.preview is None
            and self.session.instructions()
        ):
            self.busy(
                lambda _: self.session.render(),
                lambda _: self._on_play(),
                "Rendering notes and matching loudness…",
            )
            return
        if self.mode in ("Stem A", "Stem B"):
            names = self.stems.selected()
            edited = self.mode == "Stem B"
            self.busy(
                lambda _: self.session.audition_stems(names, edited),
                lambda pair: self.start_audio(*pair),
                "Rendering selected stems before full-mix effects…",
            )
            return
        try:
            self.start_audio(*self.session.audition(self.mode))
        except Exception as exc:
            self.pause()
            self.tell("Playback error. " + str(exc), True)

    def start_audio(self, x, gain):
        try:
            region = (
                (self.overview.a, self.overview.b)
                if self.transport.loop_btn.isChecked()
                else None
            )
            self.player.start(
                x,
                self.session.s,
                gain,
                self.pos,
                region,
                self.session.timeline() if self.mode == "B" else [],
            )
            self.transport.set_playing(True)
            self.timer.start()
            if self.mode in ["A", "B"]:
                m = self.session.source if self.mode == "A" else self.session.level
                self.labels.setText(self.mode + "   " + meter_text(m))
            if self.mode in ("Stem A", "Stem B"):
                self.tell(
                    "Playing "
                    + describe(self.stems.selected())
                    + "   /   "
                    + (
                        "Edited before mix effects"
                        if self.mode == "Stem B"
                        else "Original stems"
                    )
                )
                return
            self.tell(
                "Playing "
                + self.mode
                + "   •   A and B use matched loudness. Vocals and Backing play the original separation."
            )
        except Exception as exc:
            self.pause()
            self.tell("Playback error. " + str(exc), True)

    def tick(self):
        self.pos = self.player.position
        self.transport.set_position(self.pos)
        self.pitch_canvas.set_playhead_position(self.pos)
        self.overview.pos = self.pos
        self.overview.update()
        if self.player.finished:
            self._on_stop()
        elif not self.transport.loop_btn.isChecked():
            c = self.pitch_canvas
            v = c.view_transform
            if not 0 <= v.time_to_x(self.pos) < c.width():
                v.x_offset = self.pos * v.pixels_per_second - c.width() * 0.1
                c.refresh()

    def pause(self):
        self.timer.stop()
        if self.player.stream:
            self.pos = self.player.position
            self.player.stop()
        self.transport.set_playing(False)

    def _on_stop(self):
        self.pause()
        self.seek(0)

    def dragEnterEvent(self, e):
        if not self.job and e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        if e.mimeData().hasUrls():
            self.open_path(e.mimeData().urls()[0].toLocalFile())

    def closeEvent(self, e):
        if self.job or self.review_window or not self.confirm():
            e.ignore()
            return
        self.pause()
        e.accept()
