"""Entry point for OpenVocal application."""

import sys


def main() -> int:
    """Main entry point for the OpenVocal application."""
    from PyQt6.QtWidgets import QApplication

    from openvocal.ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("OpenVocal")
    app.setApplicationVersion("0.3.0")
    app.setOrganizationName("OpenVocal")

    window = MainWindow()
    screen = app.primaryScreen().availableGeometry()
    window.resize(min(1410, screen.width() - 40), min(890, screen.height() - 75))
    window.show()
    if len(sys.argv) > 1:
        from openvocal.separate import DEMO

        window.open_review_on_load = sys.argv[1] == "--review"
        source = (
            sys.argv[2]
            if window.open_review_on_load and len(sys.argv) > 2
            else sys.argv[1]
        )
        if source in ("--demo", "--review"):
            if DEMO and DEMO.is_file():
                window.open_path(DEMO)
            else:
                window._on_open()
        else:
            window.open_path(source)

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
