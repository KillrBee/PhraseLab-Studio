"""Controls for multistem projects. Inference and file I/O run in the main window worker."""

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QWidget,
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QCheckBox,
    QLabel,
    QPushButton,
    QComboBox,
    QDialogButtonBox,
)
from .. import stems, compute


def text(t, style="muted"):
    label = QLabel(t)
    label.setWordWrap(True)
    label.setObjectName(style)
    return label


def combo(options):
    widget = QComboBox()
    for value, label in options.items():
        widget.addItem(label, value)
    return widget


def describe(target):
    if target == "mix":
        return "Full mix"
    if target is None:
        return "Tool default"
    return " + ".join(k.title() for k in target)


class StemOptions(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("PhraseLab Studio  /  Separate stems")
        self.resize(510, 450)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(9)
        layout.addWidget(text("Separate this recording", "title"))
        layout.addWidget(
            text(
                "All audio stays on this computer. New checkpoints are verified and cached locally. First use can download up to 518 MiB of weights."
            )
        )
        self.engine = combo(stems.ENGINES)
        self.profile = combo(stems.PROFILES)
        self.device = combo(
            {
                "auto": "All NVIDIA GPUs if available, otherwise CPU",
                "cuda": "Require CUDA · all visible GPUs",
                "single": "Require CUDA · first GPU only",
                "cpu": "CPU only",
            }
        )
        self.device.setCurrentIndex(self.device.findData(compute.default_mode()))
        for title, widget in [
            ("Separation engine", self.engine),
            ("Music profile", self.profile),
            ("Compute", self.device),
        ]:
            layout.addWidget(QLabel(title))
            layout.addWidget(widget)
        self.tip = text("")
        self.tip.setMinimumHeight(62)
        layout.addWidget(self.tip)
        self.offline = QCheckBox("Offline · only use installed models")
        layout.addWidget(self.offline)
        layout.addWidget(text("Model folder   /   " + str(stems.cache())))
        b = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        b.button(QDialogButtonBox.StandardButton.Ok).setText("Separate")
        b.accepted.connect(self.accept)
        b.rejected.connect(self.reject)
        layout.addWidget(b)
        self.engine.currentIndexChanged.connect(self.describe)
        self.profile.currentIndexChanged.connect(self.describe)
        self.describe()

    def describe(self):
        engine = self.engine.currentData()
        self.profile.setEnabled(engine == "adaptive")
        info = {
            "adaptive": {
                "auto": "A short six-source analysis estimates instrument balance and picks a profile. This is a heuristic. Choose a profile manually for mixed arrangements.",
                "voice": "Fine-tuned four-stem separation with a second MDX vocal estimate. The blend favours bins where both estimates agree.",
                "rhythm": "Four fine-tuned stems with extra HTDemucs estimates for drums and bass.",
                "band": "Six stems with extra fine-tuned vocal, bass and drum estimates. Check for bleed in piano.",
                "balanced": "Four specialist models for vocals, drums, bass and other.",
            }[self.profile.currentData()],
            "fast": "One four-source model. Useful for a quick check of the arrangement.",
            "fine": "Four models. Each supplies its specialist stem.",
            "six": "One six-source model adds guitar and piano. Check piano for bleed.",
            "max": "Six stems with fine-tuned drums, bass and vocals plus MDX vocal refinement. Check guitar and piano for bleed.",
        }
        self.tip.setText(info[engine])

    def options(self):
        return stems.Options(
            self.profile.currentData(),
            self.engine.currentData(),
            self.device.currentData(),
            self.offline.isChecked(),
        )


class StemPanel(QWidget):
    changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.buttons = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        self.info = text("")
        outer.addWidget(self.info)
        line = QHBoxLayout()
        outer.addLayout(line)
        line.addWidget(QLabel("Apply to"))
        self.scope = combo(
            {"default": "Tool default", "stems": "Selected stems", "mix": "Full mix"}
        )
        line.addWidget(self.scope)
        self.scope.currentIndexChanged.connect(self.select)
        self.selection = QHBoxLayout()
        line.addLayout(self.selection, 1)
        self.write = QPushButton("Export stems")
        self.write.setToolTip(
            "Write highlighted stems as aligned 32-bit float WAV files before full-mix processing."
        )
        line.addWidget(self.write)
        self.hide()

    def configure(self, session):
        self.blockSignals(True)
        for w in self.buttons.values():
            self.selection.removeWidget(w)
            w.hide()
            w.deleteLater()
        self.buttons.clear()
        self.setVisible(bool(session.parts))
        if session.parts:
            meta = session.separation
            profile = stems.PROFILES.get(meta["profile"], "Manual")
            compute_text = ", ".join(meta["devices"]).upper()
            self.info.setText(
                f'{stems.ENGINES[meta["engine"]]}   /   {profile}   /   {compute_text}'
            )
            self.info.setToolTip(
                "Model passes   /   "
                + " + ".join(meta["models"])
                + "\nDevice allocation   /   "
                + str(meta.get("allocation", {}))
            )
            active = session.active_target
            for k in session.parts:
                w = QPushButton(k.title())
                w.setCheckable(True)
                w.setChecked(k in active if isinstance(active, list) else k == "vocals")
                w.setToolTip(
                    "Click to add or remove this stem. The highlighted group is used for solo and stem export."
                )
                w.clicked.connect(self.toggle)
                self.selection.addWidget(w)
                self.buttons[k] = w
            self.scope.setCurrentIndex(
                0 if active is None else 2 if active == "mix" else 1
            )
            self.select()
        self.blockSignals(False)

    def selected(self):
        return [k for k, b in self.buttons.items() if b.isChecked()]

    def target(self):
        return [None, self.selected(), "mix"][self.scope.currentIndex()]

    def toggle(self):
        if self.scope.currentIndex() != 1:
            for button in self.buttons.values():
                button.setChecked(button == self.sender())
            self.scope.setCurrentIndex(1)
        else:
            if not self.selected():
                self.sender().setChecked(True)
            self.select()

    def select(self):
        self.scope.setToolTip(
            "The target is recorded with each new edit. Full mix runs after all stem changes."
        )
        for b in self.buttons.values():
            b.setStyleSheet(
                ""
                if self.scope.currentIndex() == 1
                else "QPushButton:checked{background:#365952;color:white}"
            )
        self.changed.emit()
