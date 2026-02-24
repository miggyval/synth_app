# app_router.py
from __future__ import annotations
import threading
from typing import Optional

from control_bus import ControlBus
from synth_interpreter import SynthInterpreter


class AppRouter:
    def __init__(self, bus: ControlBus, interp: SynthInterpreter, engine):
        self.bus = bus
        self.interp = interp
        self.engine = engine
        self._lock = threading.Lock()

        # expose for viewer
        self.cc_state = self.bus.cc_state
        self.note_pressed = self.bus.note_pressed
        self.last_midi_msg: Optional[object] = None

        # things main/viewer poke
        self.keystation_connected = False
        self.edit_target = 0
        self.harm_on_L = None
        self.harm_on_R = None

    # ---- REQUIRED for sounddevice ----
    def audio_callback(self, outdata, frames, time_info, status) -> None:
        return self.engine.audio_callback(outdata, frames, time_info, status)

    def _push_to_engine(self):
        # param-push mode (future)
        p = self.interp.params_copy()
        if hasattr(self.engine, "set_params"):
            self.engine.set_params(p)

        # mirror a few fields for viewer direct getattr()
        self.edit_target = int(getattr(p, "edit_target", 0))
        self.harm_on_L = getattr(p, "harm_on_L", None)
        self.harm_on_R = getattr(p, "harm_on_R", None)

    # ---- called by MIDImixMouse (GUI) ----
    def process_midimix_cc(self, cc: int, val: int, now: float, source: str = "GUI") -> None:
        with self._lock:
            self.bus.set_cc(cc, val, now)
            self.last_midi_msg = f"{source}: CC{cc}={val}"

            # interpreter path (new)
            self.interp.handle_midimix_cc(cc, val)

            # LEGACY passthrough (so old SynthModel engine actually updates + makes sound)
            if hasattr(self.engine, "process_midimix_cc"):
                self.engine.process_midimix_cc(int(cc), int(val), float(now), source=source)

            self._push_to_engine()

    def process_midimix_note(self, note: int, is_down: bool, now: float, source: str = "GUI") -> None:
        with self._lock:
            self.bus.set_note(note, is_down, now)
            self.last_midi_msg = f"{source}: NOTE {note} {'ON' if is_down else 'OFF'}"

            # interpreter path (new)
            self.interp.handle_midimix_note(note, is_down)

            # LEGACY passthrough
            if hasattr(self.engine, "process_midimix_note"):
                self.engine.process_midimix_note(int(note), bool(is_down), float(now), source=source)

            self._push_to_engine()

    # ---- called by main loop for MIDI devices ----
    def process_keystation_msg(self, msg, now: float) -> None:
        mtype = getattr(msg, "type", None)
        with self._lock:
            self.bus.last_midi_msg = msg
            self.last_midi_msg = msg

            # interpreter path (new)
            if mtype == "control_change":
                cc = int(getattr(msg, "control", 0))
                val = int(getattr(msg, "value", 0))
                self.interp.handle_keystation_cc(cc, val)

            elif mtype in ("note_on", "note_off"):
                note = int(getattr(msg, "note", 0))
                vel = int(getattr(msg, "velocity", 0))
                down = (mtype == "note_on" and vel > 0)
                if mtype == "note_off" or (mtype == "note_on" and vel == 0):
                    down = False
                self.interp.handle_keystation_note(note, down)

            # LEGACY passthrough (so old SynthModel keystation poly/lead mode works)
            if hasattr(self.engine, "process_keystation_msg"):
                self.engine.process_keystation_msg(msg, float(now))

            self._push_to_engine()

    def snapshot_for_ui(self) -> dict:
        with self._lock:
            snap = self.interp.snapshot_for_ui()

            # normalize keys your existing main() expects
            if "held_notes_for_ui" not in snap:
                if "held_ui" in snap:
                    snap["held_notes_for_ui"] = snap["held_ui"]
                elif "held_notes" in snap:
                    snap["held_notes_for_ui"] = snap["held_notes"]
                else:
                    snap["held_notes_for_ui"] = []
            snap.setdefault("held_notes", snap["held_notes_for_ui"])

            snap.setdefault("keystation_present", bool(getattr(self, "keystation_connected", False)))
            snap["last_midi_msg"] = self.last_midi_msg
            return snap
