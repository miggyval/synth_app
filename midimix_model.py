#!/usr/bin/env python3
import math
import time
import threading
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional, Set

import numpy as np

# =========================
# CONFIG
# =========================
SAMPLE_RATE = 44100
BLOCKSIZE = 512

WIN_FS = "Fourier Series Synth (MIDImix)"
WIN_MM = "MIDImix Visualiser"

MASTER_GAIN = 0.25  # final safety gain (post-normalisation)

# MIDImix CC mapping
CC_NOTE_KNOB = 16          # coarse pitch (fallback/manual)
CC_DETUNE_KNOB = 20        # detune cents
DETUNE_RANGE_CENTS = 50.0  # +/- 50 cents

# Channel gain knobs (top row, 1-indexed knobs 3 and 4 on the MIDImix = CC24 and CC28)
CC_CH_GAIN_L = 24          # knob 3, top row -> LEFT channel gain (pre-master)
CC_CH_GAIN_R = 28          # knob 4, top row -> RIGHT channel gain (pre-master)

CC_FADERS = [19, 23, 27, 31, 49, 53, 57, 61]   # 8 harmonics A1..A8
CC_MASTER = 62

NUM_HARMONICS = 8

# Keystation controls
KEY_CC_SUSTAIN = 64  # CC64 sustain pedal
KEY_CC_GLIDE = 7     # CC7 "volume" repurposed as glide-speed control

# =========================
# MIDImix NOTE mapping (actual device mapping)
# Source: published mapping 
# =========================
MIDIMIX_MUTE_NOTES   = [1, 4, 7, 10, 13, 16, 19, 22]
MIDIMIX_RECARM_NOTES = [3, 6, 9, 12, 15, 18, 21, 24]
MIDIMIX_BANK_LEFT_NOTE  = 25
MIDIMIX_BANK_RIGHT_NOTE = 26
MIDIMIX_SOLO_NOTE       = 27

# You were using these three buttons for your own actions:
MODE_TOGGLE_NOTE = MIDIMIX_SOLO_NOTE          # physical label "SOLO"
PRESET_PREV_NOTE = MIDIMIX_BANK_LEFT_NOTE     # physical label "BANK LEFT"
PRESET_NEXT_NOTE = MIDIMIX_BANK_RIGHT_NOTE    # physical label "BANK RIGHT"

# Preset list (per-channel, independent)
PRESET_ARB = "ARB/FS"
PRESET_SINE = "SINE"
PRESET_SQUARE = "SQUARE"
PRESET_TRIANGLE = "TRIANGLE"
PRESET_SAW = "SAWTOOTH"
PRESETS = [PRESET_ARB, PRESET_SINE, PRESET_SQUARE, PRESET_TRIANGLE, PRESET_SAW]

# Knobs grid for MIDImix visualiser
KNOBS_ROW1 = [16, 20, 24, 28, 46, 50, 54, 58]
KNOBS_ROW2 = [17, 21, 25, 29, 47, 51, 55, 59]
KNOBS_ROW3 = [18, 22, 26, 30, 48, 52, 56, 60]
ALL_KNOBS = [KNOBS_ROW1, KNOBS_ROW2, KNOBS_ROW3]
PHASE_CC_TO_IDX = {cc: i for i, cc in enumerate(KNOBS_ROW3)}  # CC -> harmonic index

# Piano note range: A0..C8
NOTE_MIN = 21   # A0
NOTE_MAX = 108  # C8

# Digital clip thresholds (linear 0..1)
CC_CLIP_L = KNOBS_ROW1[4]  # 46, top-row knob 5
CC_CLIP_R = KNOBS_ROW1[5]  # 50, top-row knob 6

# =========================
# Stereo control target
# =========================
TARGET_BOTH = 0
TARGET_LEFT = 1
TARGET_RIGHT = 2


def target_name(t: int) -> str:
    if t == TARGET_LEFT:
        return "LEFT"
    if t == TARGET_RIGHT:
        return "RIGHT"
    return "BOTH"


def targets_include_left(t: int) -> bool:
    return t in (TARGET_LEFT, TARGET_BOTH)


def targets_include_right(t: int) -> bool:
    return t in (TARGET_RIGHT, TARGET_BOTH)


# =========================
# Utility helpers
# =========================
def clamp127(v: int) -> int:
    return max(0, min(127, int(v)))


def cc_to_unit(v: int) -> float:
    return clamp127(v) / 127.0


def cc_to_piano_note(cc_val: int) -> int:
    u = cc_to_unit(cc_val)
    note = int(round(NOTE_MIN + u * (NOTE_MAX - NOTE_MIN)))
    return max(NOTE_MIN, min(NOTE_MAX, note))


def midi_note_to_name(note: int) -> str:
    names = ["C", "C#", "D", "D#", "E", "F",
             "F#", "G", "G#", "A", "A#", "B"]
    name = names[note % 12]
    octave = (note // 12) - 1
    return f"{name}{octave}"


def midi_note_to_freq(note: int) -> float:
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def detune_cc_to_cents(cc_val: int, cents_range: float = DETUNE_RANGE_CENTS) -> float:
    v = clamp127(cc_val)
    if v >= 64:
        if v >= 64 + 50:
            return +float(cents_range)
        return (v - 64) / 50.0 * float(cents_range)
    else:
        if v <= 64 - 50:
            return -float(cents_range)
        return (v - 64) / 50.0 * float(cents_range)


def apply_detune(freq_hz: float, cents: float) -> float:
    return freq_hz * (2.0 ** (cents / 1200.0))


def phase_cc_to_radians(cc_val: int) -> float:
    v = clamp127(cc_val)
    u = (v - 64) / 63.0
    u = max(-1.0, min(1.0, u))
    return float(u * math.pi)


def glide_cc_to_tau_seconds(cc_val: int) -> float:
    u = cc_to_unit(cc_val)
    tau_min = 0.002
    tau_max = 0.12
    return float(tau_min + (u * u) * (tau_max - tau_min))


def preset_name_from_idx(i: int) -> str:
    i = max(0, min(len(PRESETS) - 1, int(i)))
    return PRESETS[i]


# =========================
# Control state
# =========================
@dataclass
class ControlState:
    value: int = 0
    last_change_t: float = 0.0


# =========================
# Rendering helpers
# =========================
def _render_note_arb(
    frames: int,
    note: int,
    cents: float,
    A: np.ndarray,
    Phi: np.ndarray,
    ch_gain: float,
    m: float,
    phase_in: float
) -> Tuple[np.ndarray, float]:
    if m <= 0.0 or ch_gain <= 0.0:
        return np.zeros(frames, dtype=np.float32), phase_in

    f0 = apply_detune(midi_note_to_freq(int(note)), float(cents))
    if f0 <= 0.0:
        return np.zeros(frames, dtype=np.float32), phase_in

    t = np.arange(frames, dtype=np.float32)
    omega0 = 2.0 * math.pi * f0 / SAMPLE_RATE
    phases = phase_in + omega0 * t

    y = np.zeros(frames, dtype=np.float32)
    for k in range(1, NUM_HARMONICS + 1):
        ak = float(A[k - 1])
        if ak <= 0.0:
            continue
        phi_k = float(Phi[k - 1])
        y += ak * np.sin(k * phases + phi_k)

    y *= float(ch_gain)
    y *= float(m)

    phase_out = float((phases[-1] + omega0) % (2.0 * math.pi))
    return y.astype(np.float32), phase_out


def _render_note_preset(
    frames: int,
    note: int,
    cents: float,
    preset_name: str,
    ch_gain: float,
    m: float,
    phase_in: float
) -> Tuple[np.ndarray, float]:
    if m <= 0.0 or ch_gain <= 0.0:
        return np.zeros(frames, dtype=np.float32), phase_in

    f0 = apply_detune(midi_note_to_freq(int(note)), float(cents))
    if f0 <= 0.0:
        return np.zeros(frames, dtype=np.float32), phase_in

    omega0 = 2.0 * math.pi * f0 / SAMPLE_RATE
    t = np.arange(frames, dtype=np.float32)
    ph = (phase_in + omega0 * t).astype(np.float32)

    if preset_name == PRESET_SINE:
        y = np.sin(ph)
    elif preset_name == PRESET_SQUARE:
        y = np.sign(np.sin(ph))
    elif preset_name == PRESET_TRIANGLE:
        y = (2.0 / math.pi) * np.arcsin(np.sin(ph))
    elif preset_name == PRESET_SAW:
        phase_wrapped = ((ph + math.pi) % (2.0 * math.pi)) - math.pi
        y = phase_wrapped / math.pi
    else:
        y = np.sin(ph)

    y = y.astype(np.float32)
    y *= float(ch_gain)
    y *= float(m)

    phase_out = float((ph[-1] + omega0) % (2.0 * math.pi))
    return y.astype(np.float32), phase_out


def _render_lead_block(
    frames: int,
    note: int,
    cents: float,
    preset_name: str,
    A: np.ndarray,
    Phi: np.ndarray,
    ch_gain: float,
    m: float,
    phase_in: float,
    freq_cur_in: float,
    tau_s: float
) -> Tuple[np.ndarray, float, float]:
    if m <= 0.0 or ch_gain <= 0.0:
        return np.zeros(frames, dtype=np.float32), phase_in, freq_cur_in

    f_target = apply_detune(midi_note_to_freq(int(note)), float(cents))
    if f_target <= 0.0:
        return np.zeros(frames, dtype=np.float32), phase_in, freq_cur_in

    tau_s = float(max(1e-5, tau_s))
    if tau_s <= 0.001:
        f_arr = np.full(frames, float(f_target), dtype=np.float32)
        freq_cur_out = float(f_target)
    else:
        k = np.arange(frames, dtype=np.float32)
        a = np.exp(-k / (tau_s * SAMPLE_RATE)).astype(np.float32)
        f0 = float(freq_cur_in) if float(freq_cur_in) > 1e-6 else float(f_target)
        f_arr = (float(f_target) + (f0 - float(f_target)) * a).astype(np.float32)

        a_end = float(np.exp(-frames / (tau_s * SAMPLE_RATE)))
        freq_cur_out = float(f_target + (f0 - f_target) * a_end)

    omega = (2.0 * math.pi * f_arr / SAMPLE_RATE).astype(np.float32)

    phase_samples = (float(phase_in) + np.cumsum(omega) - omega).astype(np.float32)
    phase_out = float((float(phase_in) + float(np.sum(omega))) % (2.0 * math.pi))

    if preset_name == PRESET_ARB:
        y = np.zeros(frames, dtype=np.float32)
        for kk in range(1, NUM_HARMONICS + 1):
            ak = float(A[kk - 1])
            if ak <= 0.0:
                continue
            phi_k = float(Phi[kk - 1])
            y += ak * np.sin(kk * phase_samples + phi_k)
    elif preset_name == PRESET_SINE:
        y = np.sin(phase_samples)
    elif preset_name == PRESET_SQUARE:
        y = np.sign(np.sin(phase_samples))
    elif preset_name == PRESET_TRIANGLE:
        y = (2.0 / math.pi) * np.arcsin(np.sin(phase_samples))
    elif preset_name == PRESET_SAW:
        phase_wrapped = ((phase_samples + math.pi) % (2.0 * math.pi)) - math.pi
        y = phase_wrapped / math.pi
    else:
        y = np.sin(phase_samples)

    y = y.astype(np.float32)
    y *= float(ch_gain)
    y *= float(m)

    return y.astype(np.float32), phase_out, freq_cur_out


# =========================
# Model
# =========================
class SynthModel:
    def __init__(self):
        self.state_lock = threading.Lock()

        # Active edit target (BOTH by default)
        self.edit_target = TARGET_BOTH

        # Per-channel pitch controls (fallback/manual)
        self.base_note_L = NOTE_MIN
        self.base_note_R = NOTE_MIN
        self.detune_cents_L = 0.0
        self.detune_cents_R = 0.0

        # Per-channel pre-master gain (from CC24/CC28)
        self.ch_gain_L = 1.0
        self.ch_gain_R = 1.0

        # Keyboard polyphony: held notes
        self.keys_held: Set[int] = set()
        self.held_order: List[int] = []

        # Lead-mode control
        self.keystation_connected = False
        self.sustain_on = False
        self.glide_cc7 = 0
        self.glide_tau_s = glide_cc_to_tau_seconds(self.glide_cc7)
        self.lead_active_note: Optional[int] = None

        # Lead oscillator per-channel state
        self.lead_phase_L = 0.0
        self.lead_phase_R = 0.0
        self.lead_freq_cur_L = 0.0
        self.lead_freq_cur_R = 0.0

        # Per-channel per-note phase accumulators (poly mode)
        self.note_phase_L: Dict[int, float] = {}
        self.note_phase_R: Dict[int, float] = {}

        # Per-channel harmonic controls (ARB/FS)
        self.harmonics_L = np.zeros(NUM_HARMONICS, dtype=np.float32)
        self.harmonics_R = np.zeros(NUM_HARMONICS, dtype=np.float32)
        self.phases_L = np.zeros(NUM_HARMONICS, dtype=np.float32)
        self.phases_R = np.zeros(NUM_HARMONICS, dtype=np.float32)
        
        # Harmonic enable masks (1 = on, 0 = muted)
        self.harm_on_L = np.ones(NUM_HARMONICS, dtype=np.float32)
        self.harm_on_R = np.ones(NUM_HARMONICS, dtype=np.float32)

        # Digital clipping thresholds (linear, 1.0 = no clipping)
        self.clip_L = 1.0
        self.clip_R = 1.0
        
        # Per-channel preset selection
        self.preset_idx_L = 0
        self.preset_idx_R = 0

        # Master (global)
        self.master_scale = 0.0

        # Visualiser highlighting (MIDImix controls only)
        self.cc_state: Dict[int, ControlState] = {}
        for cc in CC_FADERS + [CC_MASTER] + KNOBS_ROW1 + KNOBS_ROW2 + KNOBS_ROW3:
            self.cc_state[cc] = ControlState(0, 0.0)

        # defaults for gain knobs
        self.cc_state[CC_CH_GAIN_L] = ControlState(127, 0.0)
        self.cc_state[CC_CH_GAIN_R] = ControlState(127, 0.0)

        # Note pressed state
        self.note_pressed: Dict[int, bool] = {}
        self.last_midi_msg: Optional[object] = None

    # -------------------------
    # Preset browsing
    # -------------------------
    def _cycle_preset(self, idx: int, direction: int) -> int:
        n = len(PRESETS)
        if n <= 0:
            return 0
        return (idx + direction) % n

    def apply_preset_change(self, direction: int):
        with self.state_lock:
            t = int(self.edit_target)
            
            if targets_include_left(t):
                self.preset_idx_L = self._cycle_preset(int(self.preset_idx_L), direction)
            if targets_include_right(t):
                self.preset_idx_R = self._cycle_preset(int(self.preset_idx_R), direction)

    # -------------------------
    # MIDImix handlers
    # -------------------------
    def process_midimix_cc(self, cc: int, val: int, now: float, source: str = "MIDI") -> None:
        cc = int(cc)
        val = clamp127(int(val))

        with self.state_lock:
            self.last_midi_msg = f"{source}: CC{cc}={val}"

            if cc in self.cc_state:
                self.cc_state[cc].value = val
                self.cc_state[cc].last_change_t = now
            else:
                # allow tracking gain knobs too
                if cc in (CC_CH_GAIN_L, CC_CH_GAIN_R):
                    self.cc_state[cc] = ControlState(val, now)

            t = int(self.edit_target)

            if cc == CC_NOTE_KNOB:
                nn = cc_to_piano_note(val)
                if targets_include_left(t):
                    self.base_note_L = nn
                if targets_include_right(t):
                    self.base_note_R = nn

            elif cc == CC_DETUNE_KNOB:
                cents = detune_cc_to_cents(val, DETUNE_RANGE_CENTS)
                if targets_include_left(t):
                    self.detune_cents_L = float(cents)
                if targets_include_right(t):
                    self.detune_cents_R = float(cents)

            elif cc == CC_CH_GAIN_L:
                self.ch_gain_L = float(cc_to_unit(val))

            elif cc == CC_CH_GAIN_R:
                self.ch_gain_R = float(cc_to_unit(val))

            elif cc in CC_FADERS:
                idx = CC_FADERS.index(cc)
                a = float(cc_to_unit(val))
                if targets_include_left(t):
                    self.harmonics_L[idx] = a
                if targets_include_right(t):
                    self.harmonics_R[idx] = a

            elif cc in PHASE_CC_TO_IDX:
                idx = PHASE_CC_TO_IDX[cc]
                phi = phase_cc_to_radians(val)
                if targets_include_left(t):
                    self.phases_L[idx] = float(phi)
                if targets_include_right(t):
                    self.phases_R[idx] = float(phi)


            elif cc == CC_CLIP_L:
                self.clip_L = float(cc_to_unit(val))

            elif cc == CC_CLIP_R:
                self.clip_R = float(cc_to_unit(val))
            
            elif cc == CC_MASTER:
                self.master_scale = float(cc_to_unit(val))

    def process_midimix_note(self, note: int, is_down: bool, now: float, source: str = "MIDI") -> None:
        note = int(note)
        is_down = bool(is_down)

        with self.state_lock:
            self.last_midi_msg = f"{source}: NOTE {note} {'ON' if is_down else 'OFF'}"
            self.note_pressed[note] = is_down

        if not is_down:
            return

        # --- NEW: MUTE buttons toggle harmonic enable (1..8) ---
        if note in MIDIMIX_MUTE_NOTES:
            idx = MIDIMIX_MUTE_NOTES.index(note)  # 0..7 => harmonic 1..8
            with self.state_lock:
                t = int(self.edit_target)

                def _toggle(arr: np.ndarray, i: int):
                    arr[i] = 0.0 if arr[i] > 0.5 else 1.0

                if targets_include_left(t):
                    _toggle(self.harm_on_L, idx)
                if targets_include_right(t):
                    _toggle(self.harm_on_R, idx)

            return  # consume press

        # Actions on press (your custom mapping)
        if note == MODE_TOGGLE_NOTE:
            with self.state_lock:
                if self.edit_target == TARGET_BOTH:
                    self.edit_target = TARGET_LEFT
                elif self.edit_target == TARGET_LEFT:
                    self.edit_target = TARGET_RIGHT
                else:
                    self.edit_target = TARGET_BOTH

        elif note == PRESET_PREV_NOTE:
            self.apply_preset_change(direction=-1)

        elif note == PRESET_NEXT_NOTE:
            self.apply_preset_change(direction=+1)

        # other buttons (MUTE/REC ARM/etc) are currently visual-only for your synth

    # -------------------------
    # Keystation handlers
    # -------------------------
    def process_keystation_msg(self, msg, now: float):
        # msg is a mido Message; we avoid importing mido here
        mtype = getattr(msg, "type", None)
        if mtype == "control_change":
            cc = int(getattr(msg, "control", 0))
            val = int(getattr(msg, "value", 0))

            with self.state_lock:
                if cc == KEY_CC_SUSTAIN:
                    prev = bool(self.sustain_on)
                    self.sustain_on = bool(val >= 64)

                    if (not prev) and self.sustain_on:
                        if len(self.held_order) > 0:
                            self.lead_active_note = int(self.held_order[-1])
                        else:
                            self.lead_active_note = None

                        if self.lead_active_note is not None:
                            ref = midi_note_to_freq(int(self.lead_active_note))
                            self.lead_freq_cur_L = float(apply_detune(ref, self.detune_cents_L))
                            self.lead_freq_cur_R = float(apply_detune(ref, self.detune_cents_R))

                elif cc == KEY_CC_GLIDE:
                    self.glide_cc7 = clamp127(val)
                    self.glide_tau_s = glide_cc_to_tau_seconds(self.glide_cc7)

        elif mtype in ("note_on", "note_off"):
            note = int(getattr(msg, "note", 0))
            vel = int(getattr(msg, "velocity", 0))
            is_down = (mtype == "note_on" and vel > 0)
            if mtype == "note_off" or (mtype == "note_on" and vel == 0):
                is_down = False

            with self.state_lock:
                if is_down:
                    self.keys_held.add(note)
                    if note in self.held_order:
                        self.held_order.remove(note)
                    self.held_order.append(note)

                    if note not in self.note_phase_L:
                        self.note_phase_L[note] = 0.0
                    if note not in self.note_phase_R:
                        self.note_phase_R[note] = 0.0

                    if self.sustain_on:
                        self.lead_active_note = int(note)

                else:
                    if note in self.keys_held:
                        self.keys_held.remove(note)
                    if note in self.held_order:
                        self.held_order.remove(note)

                    if note in self.note_phase_L:
                        del self.note_phase_L[note]
                    if note in self.note_phase_R:
                        del self.note_phase_R[note]

                    if self.sustain_on and self.lead_active_note == note:
                        if len(self.held_order) > 0:
                            self.lead_active_note = int(self.held_order[-1])
                        else:
                            self.lead_active_note = None

    # -------------------------
    # Audio callback
    # -------------------------
    def audio_callback(self, outdata, frames, time_info, status):
        with self.state_lock:
            held = sorted(self.keys_held)
            mono_L = int(self.base_note_L)
            mono_R = int(self.base_note_R)

            cL = float(self.detune_cents_L)
            cR = float(self.detune_cents_R)

            gL = float(self.ch_gain_L)
            gR = float(self.ch_gain_R)

            AL = self.harmonics_L.copy()
            AR = self.harmonics_R.copy()
            PL = self.phases_L.copy()
            PR = self.phases_R.copy()
            
            harmL = self.harm_on_L.copy()
            harmR = self.harm_on_R.copy()
            
            
            clipL = float(self.clip_L)
            clipR = float(self.clip_R)


            presetL = preset_name_from_idx(int(self.preset_idx_L))
            presetR = preset_name_from_idx(int(self.preset_idx_R))

            m = float(self.master_scale)

            lead_on = bool(self.keystation_connected and self.sustain_on)
            ln = self.lead_active_note

            phL_map = dict(self.note_phase_L)
            phR_map = dict(self.note_phase_R)

            tau = float(self.glide_tau_s)
            ph_lead_L = float(self.lead_phase_L)
            ph_lead_R = float(self.lead_phase_R)
            fcur_L = float(self.lead_freq_cur_L)
            fcur_R = float(self.lead_freq_cur_R)

        if self.keystation_connected:
            if lead_on:
                if ln is None:
                    outdata[:, 0] = 0.0
                    if outdata.shape[1] > 1:
                        outdata[:, 1] = 0.0
                    return
                
                AL_lead = (AL * harmL).astype(np.float32) if presetL == PRESET_ARB else AL
                AR_lead = (AR * harmR).astype(np.float32) if presetR == PRESET_ARB else AR

                yL, ph_out_L, f_out_L = _render_lead_block(
                    frames, int(ln), cL, presetL, AL_lead, PL, gL, m, ph_lead_L, fcur_L, tau
                )
                yR, ph_out_R, f_out_R = _render_lead_block(
                    frames, int(ln), cR, presetR, AR_lead, PR, gR, m, ph_lead_R, fcur_R, tau
                )


                peak = float(max(np.max(np.abs(yL)) if yL.size else 0.0,
                                 np.max(np.abs(yR)) if yR.size else 0.0))
                if peak > 1.0:
                    yL /= peak
                    yR /= peak
                    
                    
                # Digital hard clip (linear threshold)
                print(clipL)
                if clipL < 0.999:
                    yL = np.clip(yL, -clipL, +clipL).astype(np.float32)
                if clipR < 0.999:
                    yR = np.clip(yR, -clipR, +clipR).astype(np.float32)
                
                yL *= MASTER_GAIN
                yR *= MASTER_GAIN

                outdata[:, 0] = yL
                if outdata.shape[1] > 1:
                    outdata[:, 1] = yR

                with self.state_lock:
                    self.lead_phase_L = float(ph_out_L)
                    self.lead_phase_R = float(ph_out_R)
                    self.lead_freq_cur_L = float(f_out_L)
                    self.lead_freq_cur_R = float(f_out_R)
                return

            if len(held) == 0:
                outdata[:, 0] = 0.0
                if outdata.shape[1] > 1:
                    outdata[:, 1] = 0.0
                with self.state_lock:
                    self.note_phase_L.clear()
                    self.note_phase_R.clear()
                return

            yL = np.zeros(frames, dtype=np.float32)
            yR = np.zeros(frames, dtype=np.float32)
            updated_phL: Dict[int, float] = {}
            updated_phR: Dict[int, float] = {}
            
            AeffL = (AL * harmL).astype(np.float32) if presetL == PRESET_ARB else AL
            AeffR = (AR * harmR).astype(np.float32) if presetR == PRESET_ARB else AR


            for n in held:
                ph_in_L = float(phL_map.get(n, 0.0))
                ph_in_R = float(phR_map.get(n, 0.0))

                if presetL == PRESET_ARB:
                    ynL, ph_out_L = _render_note_arb(frames, n, cL, AeffL, PL, gL, m, ph_in_L)
                else:
                    ynL, ph_out_L = _render_note_preset(frames, n, cL, presetL, gL, m, ph_in_L)

                if presetR == PRESET_ARB:
                    ynR, ph_out_R = _render_note_arb(frames, n, cR, AeffR, PR, gR, m, ph_in_R)
                else:
                    ynR, ph_out_R = _render_note_preset(frames, n, cR, presetR, gR, m, ph_in_R)

                yL += ynL
                yR += ynR
                updated_phL[n] = ph_out_L
                updated_phR[n] = ph_out_R

            peak = float(max(np.max(np.abs(yL)) if yL.size else 0.0,
                             np.max(np.abs(yR)) if yR.size else 0.0))
            if peak > 1.0:
                yL /= peak
                yR /= peak
                
                
            # Digital hard clip (linear threshold)
            print(clipL)
            if clipL < 0.999:
                yL = np.clip(yL, -clipL, +clipL).astype(np.float32)
            if clipR < 0.999:
                yR = np.clip(yR, -clipR, +clipR).astype(np.float32)

            yL *= MASTER_GAIN
            yR *= MASTER_GAIN

            outdata[:, 0] = yL
            if outdata.shape[1] > 1:
                outdata[:, 1] = yR

            with self.state_lock:
                self.note_phase_L.clear()
                self.note_phase_R.clear()
                self.note_phase_L.update(updated_phL)
                self.note_phase_R.update(updated_phR)
            return

        # No keystation: fallback mono CC16 continuous (always playing)
        ph_in_L = float(phL_map.get(mono_L, 0.0))
        ph_in_R = float(phR_map.get(mono_R, 0.0))
        
        AeffL = (AL * harmL).astype(np.float32) if presetL == PRESET_ARB else AL
        AeffR = (AR * harmR).astype(np.float32) if presetR == PRESET_ARB else AR


        if presetL == PRESET_ARB:
            yL, ph_out_L = _render_note_arb(frames, mono_L, cL, AeffL, PL, gL, m, ph_in_L)
        else:
            yL, ph_out_L = _render_note_preset(frames, mono_L, cL, presetL, gL, m, ph_in_L)

        if presetR == PRESET_ARB:
            yR, ph_out_R = _render_note_arb(frames, mono_R, cR, AeffR, PR, gR, m, ph_in_R)
        else:
            yR, ph_out_R = _render_note_preset(frames, mono_R, cR, presetR, gR, m, ph_in_R)

        peak = float(max(np.max(np.abs(yL)) if yL.size else 0.0,
                         np.max(np.abs(yR)) if yR.size else 0.0))
        if peak > 1.0:
            yL /= peak
            yR /= peak
            
            
        # Digital hard clip (linear threshold)
        if clipL < 0.999:
            yL = np.clip(yL, -clipL, +clipL).astype(np.float32)
        if clipR < 0.999:
            yR = np.clip(yR, -clipR, +clipR).astype(np.float32)

        yL *= MASTER_GAIN
        yR *= MASTER_GAIN

        outdata[:, 0] = yL
        if outdata.shape[1] > 1:
            outdata[:, 1] = yR

        with self.state_lock:
            self.note_phase_L.clear()
            self.note_phase_R.clear()
            self.note_phase_L[mono_L] = float(ph_out_L)
            self.note_phase_R[mono_R] = float(ph_out_R)

    # -------------------------
    # UI snapshots
    # -------------------------
    def snapshot_for_ui(self):
        with self.state_lock:
            t = int(self.edit_target)
            held_ui = sorted(self.keys_held)
            held = list(snap.get("held_notes_for_ui", snap.get("held_notes", [])) or [])

            lead_mode = bool(self.keystation_connected and self.sustain_on)
            ln = self.lead_active_note

            if lead_mode and ln is not None:
                rep_note = int(ln)
            else:
                rep_note = held_ui[0] if held_ui else None

            nL = int(rep_note if rep_note is not None else self.base_note_L)
            nR = int(rep_note if rep_note is not None else self.base_note_R)

            snap = {
                "edit_target": t,
                "held_notes_for_ui": held_ui,
                "held_ui": held_ui,
                "lead_mode": lead_mode,
                "lead_note": ln,

                "note_L": nL,
                "cents_L": float(self.detune_cents_L),
                "gain_L": float(self.ch_gain_L),
                "A_L": self.harmonics_L.copy(),
                "Phi_L": self.phases_L.copy(),
                "presetL": preset_name_from_idx(int(self.preset_idx_L)),

                "note_R": nR,
                "cents_R": float(self.detune_cents_R),
                "gain_R": float(self.ch_gain_R),
                "A_R": self.harmonics_R.copy(),
                "Phi_R": self.phases_R.copy(),
                "presetR": preset_name_from_idx(int(self.preset_idx_R)),

                "master": float(self.master_scale),

                "sustain_on": bool(self.sustain_on),
                "glide_tau_s": float(self.glide_tau_s),
                "glide_cc7": int(self.glide_cc7),

                "last_midi_msg": self.last_midi_msg,
                "cc_state": dict(self.cc_state),
                "note_pressed": dict(self.note_pressed),
                
                "harm_on_L": self.harm_on_L.copy(),
                "harm_on_R": self.harm_on_R.copy(),
                
                "clip_L": float(self.clip_L),
                "clip_R": float(self.clip_R),

            }
            return snap
