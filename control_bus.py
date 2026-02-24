from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Iterable
import time

import mido

from midimix_model import MIDIMIX_MUTE_NOTES


def clamp127(v: int) -> int:
    return max(0, min(127, int(v)))


@dataclass
class ControlState:
    value: int = 0
    last_change_t: float = 0.0


class ControlBus:
    """
    Raw control state + optional hardware side-effects (LEDs).

    Backwards-compatible with older code that calls:
      - set_cc(..., msg=...)
      - set_note(..., msg=...)
    """

    def __init__(self):
        self.cc_state: Dict[int, ControlState] = {}
        self.note_pressed: Dict[int, bool] = {}
        self.last_midi_msg: Optional[object] = None

        # Optional MIDI output (set by main)
        self.outport: Optional[mido.ports.BaseOutput] = None

        # Track last LED state to avoid spamming MIDI (nice-to-have)
        self._led_state: Dict[int, bool] = {}

    # -----------------------
    # Output port management
    # -----------------------
    def attach_outport(self, outport: Optional[mido.ports.BaseOutput], *, clear_mute_leds: bool = True) -> None:
        """
        Preferred way to set the MIDI output.
        Optionally clears mute LEDs immediately.
        """
        self.outport = outport
        if clear_mute_leds:
            self.clear_all_mute_leds()

    # -----------------------
    # LED output (optional)
    # -----------------------
    def send_led(self, note: int, on: bool, *, channel: int = 0, force: bool = False) -> None:
        """
        MIDImix LEDs are typically controlled via NOTE_ON with velocity 127/0.
        """
        note = int(note)
        on = bool(on)

        if self.outport is None:
            return

        # avoid spamming (but allow override)
        if not force and self._led_state.get(note) == on:
            return

        vel = 127 if on else 0
        msg = mido.Message("note_on", channel=int(channel), note=note, velocity=int(vel))
        self.outport.send(msg)
        self._led_state[note] = on

    def clear_all_mute_leds(self) -> None:
        if self.outport is None:
            return
        for note in MIDIMIX_MUTE_NOTES:
            self.send_led(int(note), False, force=True)

    # -----------------------
    # State updates
    # -----------------------
    def ensure_ccs(self, ccs: Iterable[int]) -> None:
        for cc in ccs:
            cc = int(cc)
            if cc not in self.cc_state:
                self.cc_state[cc] = ControlState(0, 0.0)

    def set_cc(
        self,
        cc: int,
        value: int,
        now: Optional[float] = None,
        msg: Optional[object] = None,   # <-- BACKCOMPAT
    ) -> None:
        now = time.time() if now is None else float(now)
        cc = int(cc)
        value = clamp127(value)

        st = self.cc_state.get(cc)
        if st is None:
            st = ControlState()
            self.cc_state[cc] = st

        st.value = value
        st.last_change_t = now

        if msg is not None:
            self.last_midi_msg = msg

    def set_note(
        self,
        note: int,
        down: bool,
        now: Optional[float] = None,
        msg: Optional[object] = None,   # <-- BACKCOMPAT
    ) -> None:
        now = time.time() if now is None else float(now)
        note = int(note)
        self.note_pressed[note] = bool(down)

        if msg is not None:
            self.last_midi_msg = msg

    # -----------------------
    # Debug / UI snapshot
    # -----------------------
    def snapshot_raw(self) -> dict:
        return {
            "cc_state": {
                cc: {"value": st.value, "last_change_t": st.last_change_t}
                for cc, st in self.cc_state.items()
            },
            "note_pressed": dict(self.note_pressed),
            "last_midi_msg": None if self.last_midi_msg is None else str(self.last_midi_msg),
        }
