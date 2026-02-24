# synth_interpreter.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Set
import numpy as np

from midimix_model import (
    NOTE_MIN, NOTE_MAX,
    CC_NOTE_KNOB, CC_DETUNE_KNOB, DETUNE_RANGE_CENTS,
    CC_CH_GAIN_L, CC_CH_GAIN_R, CC_FADERS, CC_MASTER,
    PHASE_CC_TO_IDX,
    MIDIMIX_MUTE_NOTES,
    MODE_TOGGLE_NOTE, PRESET_PREV_NOTE, PRESET_NEXT_NOTE,
    TARGET_BOTH, TARGET_LEFT, TARGET_RIGHT,
    KEY_CC_SUSTAIN, KEY_CC_GLIDE,
    PRESETS, CC_CLIP_L, CC_CLIP_R,
    cc_to_piano_note, detune_cc_to_cents, phase_cc_to_radians, glide_cc_to_tau_seconds,
    preset_name_from_idx,
)

def cc_to_unit(v: int) -> float:
    return max(0, min(127, int(v))) / 127.0

@dataclass
class SynthParams:
    # edit target
    edit_target: int = TARGET_BOTH

    # per-channel pitch & gains
    base_note_L: int = NOTE_MIN
    base_note_R: int = NOTE_MIN
    detune_cents_L: float = 0.0
    detune_cents_R: float = 0.0
    ch_gain_L: float = 1.0
    ch_gain_R: float = 1.0

    # harmonics
    harmonics_L: np.ndarray = None
    harmonics_R: np.ndarray = None
    phases_L: np.ndarray = None
    phases_R: np.ndarray = None
    harm_on_L: np.ndarray = None
    harm_on_R: np.ndarray = None

    # presets
    preset_idx_L: int = 0
    preset_idx_R: int = 0

    # master
    master_scale: float = 0.0

    # keystation intent
    keystation_connected: bool = False
    sustain_on: bool = False
    glide_cc7: int = 0
    glide_tau_s: float = 0.0
    
    clip_L: float = 1.0
    clip_R: float = 1.0
    
    held_notes: List[int] = None
    lead_note: Optional[int] = None

class SynthInterpreter:
    """
    Interprets raw CC/note events into SynthParams.
    No audio. No OpenCV. No sounddevice. Reusable.
    """
    def __init__(self, num_harmonics: int):
        self.p = SynthParams(
            harmonics_L=np.zeros(num_harmonics, dtype=np.float32),
            harmonics_R=np.zeros(num_harmonics, dtype=np.float32),
            phases_L=np.zeros(num_harmonics, dtype=np.float32),
            phases_R=np.zeros(num_harmonics, dtype=np.float32),
            harm_on_L=np.ones(num_harmonics, dtype=np.float32),
            harm_on_R=np.ones(num_harmonics, dtype=np.float32),
            glide_tau_s=glide_cc_to_tau_seconds(0),
            held_notes=[],
        )

        self._keys_held: Set[int] = set()
        self._held_order: List[int] = []

    def _targets_include_left(self) -> bool:
        return self.p.edit_target in (TARGET_LEFT, TARGET_BOTH)

    def _targets_include_right(self) -> bool:
        return self.p.edit_target in (TARGET_RIGHT, TARGET_BOTH)

    def _toggle_harm(self, arr: np.ndarray, idx: int) -> None:
        arr[idx] = 0.0 if float(arr[idx]) > 0.5 else 1.0

    def handle_midimix_cc(self, cc: int, val: int) -> None:
        cc = int(cc); val = int(val)

        if cc == CC_NOTE_KNOB:
            nn = cc_to_piano_note(val)
            if self._targets_include_left():  self.p.base_note_L = nn
            if self._targets_include_right(): self.p.base_note_R = nn

        elif cc == CC_DETUNE_KNOB:
            cents = detune_cc_to_cents(val, DETUNE_RANGE_CENTS)
            if self._targets_include_left():  self.p.detune_cents_L = float(cents)
            if self._targets_include_right(): self.p.detune_cents_R = float(cents)

        elif cc == CC_CH_GAIN_L:
            self.p.ch_gain_L = float(cc_to_unit(val))

        elif cc == CC_CH_GAIN_R:
            self.p.ch_gain_R = float(cc_to_unit(val))

        elif cc in CC_FADERS:
            idx = CC_FADERS.index(cc)
            a = float(cc_to_unit(val))
            if self._targets_include_left():  self.p.harmonics_L[idx] = a
            if self._targets_include_right(): self.p.harmonics_R[idx] = a

        elif cc in PHASE_CC_TO_IDX:
            idx = PHASE_CC_TO_IDX[cc]
            phi = phase_cc_to_radians(val)
            if self._targets_include_left():  self.p.phases_L[idx] = float(phi)
            if self._targets_include_right(): self.p.phases_R[idx] = float(phi)

        elif cc == CC_CLIP_L:
            self.p.clip_L = float(cc_to_unit(val))
        elif cc == CC_CLIP_R:
            self.p.clip_R = float(cc_to_unit(val))
        elif cc == CC_MASTER:
            self.p.master_scale = float(cc_to_unit(val))

    def handle_midimix_note(self, note: int, down: bool) -> None:
        note = int(note)
        down = bool(down)
        if not down:
            return

        # mute buttons = harmonic enable masks
        if note in MIDIMIX_MUTE_NOTES:
            idx = MIDIMIX_MUTE_NOTES.index(note)
            if self._targets_include_left():  self._toggle_harm(self.p.harm_on_L, idx)
            if self._targets_include_right(): self._toggle_harm(self.p.harm_on_R, idx)
            return

        # mode toggle
        if note == MODE_TOGGLE_NOTE:
            if self.p.edit_target == TARGET_BOTH:
                self.p.edit_target = TARGET_LEFT
            elif self.p.edit_target == TARGET_LEFT:
                self.p.edit_target = TARGET_RIGHT
            else:
                self.p.edit_target = TARGET_BOTH

        # preset browsing
        elif note == PRESET_PREV_NOTE:
            if self._targets_include_left():
                self.p.preset_idx_L = (int(self.p.preset_idx_L) - 1) % len(PRESETS)
            if self._targets_include_right():
                self.p.preset_idx_R = (int(self.p.preset_idx_R) - 1) % len(PRESETS)

        elif note == PRESET_NEXT_NOTE:
            if self._targets_include_left():
                self.p.preset_idx_L = (int(self.p.preset_idx_L) + 1) % len(PRESETS)
            if self._targets_include_right():
                self.p.preset_idx_R = (int(self.p.preset_idx_R) + 1) % len(PRESETS)

    def handle_keystation_cc(self, cc: int, val: int) -> None:
        cc = int(cc); val = int(val)
        self.p.keystation_connected = True

        if cc == KEY_CC_SUSTAIN:
            self.p.sustain_on = bool(val >= 64)
            # lead note derived below in _recompute_intent()

        elif cc == KEY_CC_GLIDE:
            self.p.glide_cc7 = max(0, min(127, int(val)))
            self.p.glide_tau_s = glide_cc_to_tau_seconds(self.p.glide_cc7)

        self._recompute_intent()

    def handle_keystation_note(self, note: int, down: bool) -> None:
        note = int(note)
        down = bool(down)
        self.p.keystation_connected = True

        if down:
            self._keys_held.add(note)
            if note in self._held_order:
                self._held_order.remove(note)
            self._held_order.append(note)
        else:
            self._keys_held.discard(note)
            if note in self._held_order:
                self._held_order.remove(note)

        self._recompute_intent()

    def _recompute_intent(self) -> None:
        self.p.held_notes = sorted(self._keys_held)
        if self.p.keystation_connected and self.p.sustain_on and len(self._held_order) > 0:
            self.p.lead_note = int(self._held_order[-1])
        else:
            self.p.lead_note = None

    def snapshot_for_ui(self) -> dict:
        """
        Matches the keys your main loop expects today (so you don’t rewrite the app).
        """
        lead_mode = bool(self.p.keystation_connected and self.p.sustain_on)
        held = list(self.p.held_notes)

        if lead_mode and self.p.lead_note is not None:
            rep = int(self.p.lead_note)
            pitch_source = "LEAD"
        elif held:
            rep = int(held[0])
            pitch_source = "KEYS"
        else:
            rep = None
            pitch_source = "CC16"

        note_L = int(rep if rep is not None else self.p.base_note_L)
        note_R = int(rep if rep is not None else self.p.base_note_R)

        return {
            "edit_target": int(self.p.edit_target),

            "held_notes_for_ui": held,
            "pitch_source": pitch_source,

            "keystation_present": bool(self.p.keystation_connected),
            "lead_mode": lead_mode,
            "lead_note": self.p.lead_note,

            "note_L": note_L,
            "cents_L": float(self.p.detune_cents_L),
            "gain_L": float(self.p.ch_gain_L),
            "A_L": self.p.harmonics_L.copy(),
            "Phi_L": self.p.phases_L.copy(),
            "presetL": preset_name_from_idx(int(self.p.preset_idx_L)),

            "note_R": note_R,
            "cents_R": float(self.p.detune_cents_R),
            "gain_R": float(self.p.ch_gain_R),
            "A_R": self.p.harmonics_R.copy(),
            "Phi_R": self.p.phases_R.copy(),
            "presetR": preset_name_from_idx(int(self.p.preset_idx_R)),

            "master": float(self.p.master_scale),

            "sustain_on": bool(self.p.sustain_on),
            "glide_tau_s": float(self.p.glide_tau_s),
            "glide_cc7": int(self.p.glide_cc7),

            "harm_on_L": self.p.harm_on_L.copy(),
            "harm_on_R": self.p.harm_on_R.copy(),
            "clip_L": float(self.p.clip_L),
            "clip_R": float(self.p.clip_R),
        }

    def params_copy(self) -> SynthParams:
        # for the audio engine thread
        q = self.p
        out = SynthParams(
            edit_target=q.edit_target,
            base_note_L=q.base_note_L, base_note_R=q.base_note_R,
            detune_cents_L=q.detune_cents_L, detune_cents_R=q.detune_cents_R,
            ch_gain_L=q.ch_gain_L, ch_gain_R=q.ch_gain_R,
            harmonics_L=q.harmonics_L.copy(), harmonics_R=q.harmonics_R.copy(),
            phases_L=q.phases_L.copy(), phases_R=q.phases_R.copy(),
            harm_on_L=q.harm_on_L.copy(), harm_on_R=q.harm_on_R.copy(),
            preset_idx_L=q.preset_idx_L, preset_idx_R=q.preset_idx_R,
            master_scale=q.master_scale,
            keystation_connected=q.keystation_connected,
            sustain_on=q.sustain_on,
            glide_cc7=q.glide_cc7,
            glide_tau_s=q.glide_tau_s,
            held_notes=list(q.held_notes),
            lead_note=q.lead_note,
            clip_L=q.clip_L,
            clip_R=q.clip_R,
        )
        return out
