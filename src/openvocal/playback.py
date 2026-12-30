"""Stereo PortAudio transport. Never run DSP or disk I/O inside the callback."""

from collections import deque

import numpy as np

from .session import map_time


class Player:
    def __init__(self):
        self.stream = None
        self.cursor = 0
        self.finished = False
        self.frames_sent = 0
        self.timeline = []
        self.sample_rate = 48000
        self._switches = deque(maxlen=1)

    def start(self, audio, rate, gain, at, region, timeline):
        import sounddevice as sd

        self.stop()
        self.audio = audio
        self.gain = gain
        self.sample_rate = rate
        self.timeline = timeline
        self.loop = None
        self.cursor = map_time(round(at * rate), timeline)
        if region:
            self.loop = tuple(map_time(round(t * rate), timeline) for t in region)
            if self.loop[0] >= self.loop[1]:
                raise ValueError("Empty loop")
            if not self.loop[0] <= self.cursor < self.loop[1]:
                self.cursor = self.loop[0]
        if self.cursor >= len(audio):
            self.cursor = 0
        self.finished = False
        self.frames_sent = 0
        self.stream = sd.OutputStream(
            samplerate=rate, channels=2, dtype="float32", callback=self.fill
        )
        self.stream.start()

    def switch_loop(self, audio, gain, region, timeline):
        """Queue a loop change on the active device. Allocate fade buffers on the UI thread."""
        loop = tuple(map_time(round(t * self.sample_rate), timeline) for t in region)
        if not 0 <= loop[0] < loop[1] <= len(audio):
            raise ValueError("Empty comparison loop.")
        size = max(2, round(self.sample_rate * 0.005))
        ramp = np.linspace(0, 1, size, dtype="f")[:, None]
        self._switches.append(
            (audio, gain, loop, timeline, ramp, 1 - ramp, np.empty((size, 2), "f"))
        )

    def _swap(self, frames):
        if not self._switches:
            return None
        data, gain, loop, plan, up, down, old = self._switches.popleft()
        if self.audio is data and self.timeline == plan:
            return None
        at = self.cursor
        if self.timeline != plan:
            at = map_time(map_time(at, self.timeline, True), plan)
        if not loop[0] <= at < loop[1]:
            at = loop[0]
        n = min(frames, len(up), self.loop[1] - self.cursor, loop[1] - at)
        if n > 1:
            np.multiply(
                self.audio[self.cursor : self.cursor + n], self.gain, out=old[:n]
            )
        self.cursor, self.audio, self.gain, self.timeline, self.loop = (
            at,
            data,
            gain,
            plan,
            loop,
        )
        return (n, up, down, old) if n > 1 else None

    def fill(self, out, frames, timing, status):
        transition = self._swap(frames)
        out[:] = 0
        j = 0
        while j < frames and not self.finished:
            limit = min(self.loop[1], len(self.audio)) if self.loop else len(self.audio)
            n = min(limit - self.cursor, frames - j)
            if n > 0:
                np.multiply(
                    self.audio[self.cursor : self.cursor + n],
                    self.gain,
                    out=out[j : j + n],
                )
                self.cursor += n
                j += n
                self.frames_sent += n
            if self.cursor >= limit:
                if self.loop and self.loop[0] < limit:
                    self.cursor = self.loop[0]
                else:
                    self.finished = True

        if transition is not None:
            size, up, down, old = transition
            # Use a full ramp even when PortAudio requests a small block.
            if size < len(up):
                np.multiply(up[:size], (len(up) - 1) / (size - 1), out=up[:size])
                np.subtract(1, up[:size], out=down[:size])
            np.multiply(out[:size], up[:size], out=out[:size])
            np.multiply(old[:size], down[:size], out=old[:size])
            np.add(out[:size], old[:size], out=out[:size])

    @property
    def position(self):
        return map_time(self.cursor, self.timeline, True) / self.sample_rate

    def stop(self):
        if self.stream:
            self.stream.abort()
            self.stream.close()
        self.stream = None
        self.audio = None
        self._switches.clear()
