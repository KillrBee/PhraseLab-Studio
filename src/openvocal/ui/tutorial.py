"""Open the local tutorial independently of the launcher's working directory."""

from pathlib import Path

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QMessageBox

VIDEO = "OpenVocal-Tutorial.mp4"
DROPBOX = Path.home() / "Dropbox" / "Python_Stuff" / "OpenVocal"


def tutorial_directory():
    local = Path(__file__).resolve().parents[3]
    if (local / VIDEO).is_file() or not (DROPBOX / VIDEO).is_file():
        return local
    return DROPBOX


def open_tutorial(parent, pause=None):
    """Pause the caller for playback. With no pause callback, show the folder."""
    folder = tutorial_directory()
    target = folder / VIDEO if pause else folder
    if not (target.is_file() if pause else target.is_dir()):
        QMessageBox.warning(
            parent,
            "Tutorial unavailable",
            f"OpenVocal could not find {target}.\n\n"
            "Place the tutorial MP4 beside Start-OpenVocal.cmd and make it available offline.",
        )
        return
    if pause:
        pause()
    if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(target))):
        message = (
            "Make the video available offline and open it with an MP4 player."
            if pause
            else "Open this folder in File Explorer."
        )
        QMessageBox.warning(parent, "Could not open tutorial", f"{message}\n\n{target}")
