"""Single-track SMF guide of detected note centers. Timing in 1 ms ticks."""

import struct
from pathlib import Path

from .session import map_time


def vlq(n):
    b = bytearray([n & 127])
    while n > 127:
        n >>= 7
        b.insert(0, 128 | (n & 127))
    return b


def write_guide(session, path):
    notes = session.project.get_selected_blobs() or session.project.blobs
    if not notes:
        raise ValueError("There are no detected notes.")
    timeline = session.timeline()
    seq = bytearray.fromhex("00 ff 51 03 07 a1 20")
    last = 0
    for note in notes:
        start = round(1000 * map_time(note.start_sample, timeline) / session.s)
        end = round(1000 * map_time(note.end_sample, timeline) / session.s)
        start = max(last, start)
        end = max(start + 1, end)
        key = max(0, min(127, round(note.shifted_midi)))
        seq += (
            vlq(start - last)
            + bytes([144, key, 90])
            + vlq(end - start)
            + bytes([128, key, 0])
        )
        last = end
    seq += bytes.fromhex("00 ff 2f 00")
    with Path(path).open("xb") as f:
        f.write(struct.pack(">4sIHHH4sI", b"MThd", 6, 0, 1, 500, b"MTrk", len(seq)))
        f.write(seq)
