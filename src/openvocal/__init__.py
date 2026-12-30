"""OpenVocal, the desktop editor in PhraseLab Studio.

Edit vocal pitch, timing and mix balance, compare production suggestions,
and save reversible edits alongside the original recording.
"""

__version__ = "0.3.0"
__author__ = "OpenVocal Contributors"

from openvocal.models.note_blob import NoteBlob
from openvocal.models.project import Project

__all__ = ["NoteBlob", "Project", "__version__"]
