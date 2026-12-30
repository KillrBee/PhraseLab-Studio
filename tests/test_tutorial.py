"""OpenVocal video help. Never launch a player or start audio during these tests."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from openvocal.ui import tutorial
from openvocal.ui.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_video_and_folder_actions(app, tmp_path, monkeypatch):
    media = tmp_path / "Tutorial files #1"
    media.mkdir()
    video = media / tutorial.VIDEO
    video.touch()
    monkeypatch.setattr(tutorial, "DROPBOX", media)
    monkeypatch.setattr(
        tutorial, "__file__", str(tmp_path / "src/openvocal/ui/tutorial.py")
    )
    window = MainWindow()
    menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "Help")
    play, folder, divider, about = menu.actions()
    assert play.shortcut().toString() == "F1"
    assert divider.isSeparator() and about.text() == "About OpenVocal"
    with (
        patch.object(window, "pause") as pause,
        patch.object(tutorial.QDesktopServices, "openUrl", return_value=True) as send,
    ):
        play.trigger()
        assert Path(send.call_args.args[0].toLocalFile()) == video
        assert send.call_args.args[0] == QUrl.fromLocalFile(str(video))
        folder.trigger()
        assert Path(send.call_args.args[0].toLocalFile()) == media
        pause.assert_called_once()
        window.show()
        window.activateWindow()
        QTest.qWait(80)
        QTest.keyClick(window, Qt.Key.Key_F1)
        assert send.call_count == 3
        assert Path(send.call_args.args[0].toLocalFile()) == video
    window.close()


def test_missing_video_and_no_player(app, tmp_path, monkeypatch):
    monkeypatch.setattr(tutorial, "tutorial_directory", lambda: tmp_path)
    pause = Mock()
    with (
        patch.object(tutorial.QMessageBox, "warning") as warn,
        patch.object(tutorial.QDesktopServices, "openUrl", return_value=False) as send,
    ):
        tutorial.open_tutorial(None, pause)
        pause.assert_not_called()
        send.assert_not_called()
        assert tutorial.VIDEO in warn.call_args.args[2]
        (tmp_path / tutorial.VIDEO).touch()
        tutorial.open_tutorial(None, pause)
        pause.assert_called_once()
        send.assert_called_once()
        assert "MP4 player" in warn.call_args.args[2]
