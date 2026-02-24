#!/usr/bin/env python3
import math
from typing import Dict, Tuple, List, Optional, Any

import numpy as np
import cv2

from midimix_model import (
    # config + constants
    WIN_FS, WIN_MM,
    SAMPLE_RATE, NUM_HARMONICS,
    CC_MASTER, CC_FADERS, CC_CH_GAIN_L, CC_CH_GAIN_R,
    PRESET_ARB, PRESET_SINE, PRESET_SQUARE, PRESET_TRIANGLE, PRESET_SAW,
    ALL_KNOBS,
    midi_note_to_name, midi_note_to_freq, apply_detune,
    target_name,
)

def _apply_gradient_background(
    img: np.ndarray,
    top_bgr: Tuple[int, int, int] = (30, 30, 30),
    bot_bgr: Tuple[int, int, int] = (60, 60, 60),
    vignette_strength: float = 0.50,
) -> None:
    """
    Paints a nice gradient into `img` in-place:
      - vertical top->bottom gradient
      - optional vignette darkening toward edges (subtle)
    """
    h, w = img.shape[:2]

    top = np.array(top_bgr, dtype=np.float32)
    bot = np.array(bot_bgr, dtype=np.float32)

    # Vertical gradient
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]  # (h,1)
    grad = (1.0 - t) * top + t * bot                          # (h,3)
    grad = np.repeat(grad[:, None, :], w, axis=1)             # (h,w,3)

    if vignette_strength > 1e-6:
        # Radial vignette mask (1 in center -> (1-strength) at edges)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
        dx = (xx - cx) / max(1.0, cx)
        dy = (yy - cy) / max(1.0, cy)
        r = np.sqrt(dx * dx + dy * dy)              # ~0..~1.4
        r = np.clip(r / 1.15, 0.0, 1.0)             # normalize-ish
        mask = 1.0 - vignette_strength * (r * r)    # quadratic falloff
        mask = mask[..., None]                      # (h,w,1)
        grad *= mask

    np.clip(grad, 0, 255, out=grad)
    img[:] = grad.astype(np.uint8)


# -------------------------
# MIDImix button note mapping (hardware)
# -------------------------
MIDIMIX_MUTE_NOTES = [1, 4, 7, 10, 13, 16, 19, 22]
MIDIMIX_RECARM_NOTES = [3, 6, 9, 12, 15, 18, 21, 24]
MIDIMIX_BANK_LEFT_NOTE = 25
MIDIMIX_BANK_RIGHT_NOTE = 26
MIDIMIX_SOLO_NOTE = 27

# "SEND ALL" on the real device doesn’t reliably appear as a note in all setups.
# For the *virtual GUI*, we still provide a clickable button. We emit a pseudo-note
# for consistency; if your model ignores it, nothing breaks.
MIDIMIX_SEND_ALL_NOTE = 28


# =========================
# View config (MIDImix window)
# =========================
MM_W, MM_H = 1560, 1020   # taller (was 900)

MM_MARGIN_L = 26
MM_MARGIN_T = 70          # a touch more top breathing room

MM_COL_W = 165
MM_STRIP_H = MM_H - MM_MARGIN_T - 22

MM_KNOB_R = 26

# --- NEW: one knob-row spacing knob ---
MM_KNOB_ROW_GAP = 125     # was ~95 (bigger = more vertical spacing)
MM_KNOB_ROW_YS = [
    MM_MARGIN_T + 90,
    MM_MARGIN_T + 90 + MM_KNOB_ROW_GAP,
    MM_MARGIN_T + 90 + 2 * MM_KNOB_ROW_GAP,
]

# Buttons / fader spacing
MM_BTN_W, MM_BTN_H = 80, 40

MM_GAP_KNOB_TO_MUTE = 50   # more air under lowest knob row
MM_BTN_GAP_Y = 30          # more space between MUTE and REC
MM_GAP_REC_TO_FADER = 50   # more space between REC and fader

MM_BTN_MUTE_Y = int(MM_KNOB_ROW_YS[-1] + MM_KNOB_R + MM_GAP_KNOB_TO_MUTE)
MM_BTN_REC_Y  = int(MM_BTN_MUTE_Y + MM_BTN_H + MM_BTN_GAP_Y)

MM_FADER_TOP_Y = int(MM_BTN_REC_Y + MM_BTN_H + MM_GAP_REC_TO_FADER)
MM_FADER_BOT_Y = int(MM_H - 55)          # a bit more bottom margin

MM_TRACK_W = 12
MM_HANDLE_W, MM_HANDLE_H = 50, 50



MM_FONT = cv2.FONT_HERSHEY_SIMPLEX

# UI colors (BGR)
COL_BG = (25, 25, 25)
COL_PANEL = (22, 22, 22)
COL_BORDER = (65, 65, 65)
COL_TEXT = (235, 235, 235)
COL_TEXT_DIM = (170, 170, 170)
COL_ACCENT = (0, 165, 255)     # orange-ish
COL_HI = (80, 180, 255)        # blue-ish highlight


# =========================
# Helpers
# =========================
def clamp127(v: int) -> int:
    return max(0, min(127, int(v)))


def cc_to_unit(v: int) -> float:
    return clamp127(v) / 127.0


def _text(img, s: str, x: int, y: int, scale=0.55, col=COL_TEXT, thick=1) -> None:
    cv2.putText(img, s, (x, y), MM_FONT, scale, col, thick, cv2.LINE_AA)


# =========================
# Fourier-series / signal visualisation helpers (FS window)
# =========================
FS_W, FS_H = 1100, 1550  # tall: rep stereo + chord stereo + chord mix

COL_LEFT = (0, 255, 255)       # yellow-ish
COL_RIGHT = (255, 255, 0)      # cyan-ish
COL_CHORD_L = (0, 255, 0)      # green
COL_CHORD_R = (0, 0, 255)      # red
COL_CHORD_MIX = (255, 0, 255)  # magenta

WAVE_FIXED_ABS = 1.0  # plot scale is ±1.0

_MM_BG = None
_MM_BUTTON_RECTS = None

def _build_mm_background() -> np.ndarray:
    img = np.zeros((MM_H, MM_W, 3), dtype=np.uint8)
    _apply_gradient_background(img)

    # Static title
    _text(img, "AKAI MIDIMIX", 20, 80, scale=2, col=COL_TEXT, thick=1)

    strip_top = MM_FADER_TOP_Y - 6
    strip_bot = MM_H - 40

    # Static strip panels + headers
    for col in range(9):
        x = _strip_x(col)
        txt = str(col + 1)
        offset = 0
        if col == 8:
            txt = "MASTER"
            offset = -25

        _text(img, txt, x + MM_COL_W // 2 - 6 + offset, strip_top - 13, scale=0.5, col=(255, 255, 255), thick=1)
        cv2.rectangle(img, (x + 6, strip_top), (x + MM_COL_W - 8, strip_bot), (20, 20, 20), 10)
        cv2.rectangle(img, (x + 6, strip_top), (x + MM_COL_W - 8, strip_bot), (30, 30, 30), -1)

    return img



def compute_fs_waveform(
    f0: float,
    A: np.ndarray,
    Phi: np.ndarray,
    ch_gain: float,
    m: float,
    n_samples: int,
    n_periods: float = 2.0
) -> np.ndarray:
    if f0 <= 0 or m <= 0.0 or ch_gain <= 0.0:
        return np.zeros(n_samples, dtype=np.float32)
    T = 1.0 / f0
    t = np.linspace(0.0, n_periods * T, n_samples, endpoint=False).astype(np.float32)
    y = np.zeros_like(t)
    for k in range(1, NUM_HARMONICS + 1):
        ak = float(A[k - 1])
        if ak <= 0.0:
            continue
        phi_k = float(Phi[k - 1])
        y += ak * np.sin(2.0 * math.pi * k * f0 * t + phi_k)
    y *= float(ch_gain)
    y *= float(m)
    return y.astype(np.float32)


def compute_preset_waveform(
    f0: float,
    preset_name: str,
    ch_gain: float,
    m: float,
    n_samples: int,
    n_periods: float = 2.0
) -> np.ndarray:
    if f0 <= 0 or m <= 0.0 or ch_gain <= 0.0:
        return np.zeros(n_samples, dtype=np.float32)

    T = 1.0 / f0
    t = np.linspace(0.0, n_periods * T, n_samples, endpoint=False).astype(np.float32)
    ph = (2.0 * math.pi * f0 * t).astype(np.float32)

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
    return y.astype(np.float32)


def preset_harmonic_profile(preset_name: str, N: int) -> Tuple[np.ndarray, np.ndarray]:
    A = np.zeros(N, dtype=np.float32)
    Phi = np.zeros(N, dtype=np.float32)

    if preset_name == PRESET_SINE:
        A[0] = 1.0

    elif preset_name == PRESET_SQUARE:
        for k in range(1, N + 1):
            if (k % 2) == 1:
                A[k - 1] = 1.0 / float(k)

    elif preset_name == PRESET_TRIANGLE:
        for k in range(1, N + 1):
            if (k % 2) == 1:
                A[k - 1] = 1.0 / float(k * k)
                if (((k - 1) // 2) % 2) == 1:
                    Phi[k - 1] = float(math.pi)

    elif preset_name == PRESET_SAW:
        for k in range(1, N + 1):
            A[k - 1] = 1.0 / float(k)
            if (k % 2) == 0:
                Phi[k - 1] = float(math.pi)

    else:
        A[0] = 1.0

    mx = float(np.max(A)) if A.size else 1.0
    if mx > 1e-9:
        A /= mx

    return A, Phi


def _channel_wave_at_times(
    t: np.ndarray,
    notes: List[int],
    cents: float,
    preset_name: str,
    A: np.ndarray,
    Phi: np.ndarray,
    ch_gain: float,
    m: float
) -> np.ndarray:
    if t.size == 0 or m <= 0.0 or ch_gain <= 0.0 or len(notes) == 0:
        return np.zeros_like(t, dtype=np.float32)

    y = np.zeros_like(t, dtype=np.float32)

    for n in notes:
        f0 = apply_detune(midi_note_to_freq(int(n)), float(cents))
        if f0 <= 0.0:
            continue
        ph = (2.0 * math.pi * float(f0) * t).astype(np.float32)

        if preset_name == PRESET_ARB:
            yn = np.zeros_like(t, dtype=np.float32)
            for k in range(1, NUM_HARMONICS + 1):
                ak = float(A[k - 1])
                if ak <= 0.0:
                    continue
                phi_k = float(Phi[k - 1])
                yn += ak * np.sin(k * ph + phi_k)
        elif preset_name == PRESET_SINE:
            yn = np.sin(ph)
        elif preset_name == PRESET_SQUARE:
            yn = np.sign(np.sin(ph))
        elif preset_name == PRESET_TRIANGLE:
            yn = (2.0 / math.pi) * np.arcsin(np.sin(ph))
        elif preset_name == PRESET_SAW:
            phase_wrapped = ((ph + math.pi) % (2.0 * math.pi)) - math.pi
            yn = phase_wrapped / math.pi
        else:
            yn = np.sin(ph)

        y += yn.astype(np.float32)

    y *= float(ch_gain)
    y *= float(m)
    return y.astype(np.float32)


def _choose_chord_duration_seconds(
    held_notes: List[int],
    note_L: int,
    note_R: int,
    cents_L: float,
    cents_R: float
) -> float:
    if held_notes:
        n_ref = int(min(held_notes))
    else:
        n_ref = int(min(note_L, note_R))

    f_base = midi_note_to_freq(n_ref)
    fL = apply_detune(f_base, cents_L)
    fR = apply_detune(f_base, cents_R)

    f_low = min(f for f in [fL, fR] if f > 0.0)
    dur_base = 2.0 / max(1e-6, f_low)

    beat = abs(fL - fR)
    if beat > 0.15:
        dur_beat = 2.0 / beat
        dur_beat = min(dur_beat, 2.0)
        return max(dur_base, dur_beat)

    return dur_base

def _dashed_hline(img, x1: int, x2: int, y: int, col, dash: int = 14, gap: int = 10, thick: int = 1) -> None:
    x = int(x1)
    x2 = int(x2)
    y = int(y)
    while x < x2:
        xe = min(x + dash, x2)
        cv2.line(img, (x, y), (xe, y), col, thick, cv2.LINE_AA)
        x += dash + gap
        
        
def _draw_wave_panel(
    img: np.ndarray,
    title: str,
    x1: int, y1: int, x2: int, y2: int,
    y: np.ndarray,
    line_col,
    fixed_abs: Optional[float] = None,
    clip_level: Optional[float] = None,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX

    def text(s, x, y, scale=0.55, col=(200, 200, 200), thick=1):
        cv2.putText(img, s, (x, y), font, scale, col, thick, cv2.LINE_AA)

    cv2.rectangle(img, (x1, y1), (x2, y2), (25, 25, 25), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (80, 80, 80), 1)
    text(title, x1 + 10, y1 - 8, 0.55, (200, 200, 200), 1)

    bw = max(10, (x2 - x1 - 20))
    bh = max(10, (y2 - y1 - 20))
    mid_y = y1 + 10 + bh // 2
    cv2.line(img, (x1 + 10, mid_y), (x2 - 10, mid_y), (70, 70, 70), 1, cv2.LINE_AA)

    if y.size == 0:
        return

    if fixed_abs is None:
        maxabs = float(np.max(np.abs(y))) if y.size else 1.0
        if maxabs < 1e-6:
            maxabs = 1.0
    else:
        maxabs = float(max(1e-6, fixed_abs))

    display_scale = 0.90 * (bh / 2) / maxabs
    
    # Clip level lines (only when fixed_abs is used)
    if clip_level is not None and fixed_abs is not None:
        c = float(max(0.0, min(float(clip_level), maxabs)))

        y_clip_pos = int(round(mid_y - c * display_scale))
        y_clip_neg = int(round(mid_y + c * display_scale))

        xL = x1 + 10
        xR = x2 - 10

        # shadow for visibility
        _dashed_hline(img, xL, xR, y_clip_pos, (20, 20, 20), dash=14, gap=10, thick=3)
        _dashed_hline(img, xL, xR, y_clip_neg, (20, 20, 20), dash=14, gap=10, thick=3)

        # colored dashed line
        _dashed_hline(img, xL, xR, y_clip_pos, line_col, dash=14, gap=10, thick=1)
        _dashed_hline(img, xL, xR, y_clip_neg, line_col, dash=14, gap=10, thick=1)

    yy = y[:bw]
    if fixed_abs is not None:
        yy = np.clip(yy, -maxabs, +maxabs)

    ys = (mid_y - yy * display_scale).astype(int)
    xs = np.arange(bw) + (x1 + 10)
    pts = np.stack([xs, ys], axis=1)
    cv2.polylines(img, [pts], False, line_col, 2, cv2.LINE_AA)

    if fixed_abs is not None:
        text(f"scale: ±{maxabs:.2f}", x2 - 140, y1 + 20, 0.45, (170, 170, 170), 1)


def draw_fs_ui(
    *,
    edit_t: int,
    note_L: int, cents_L: float, gain_L: float, A_L: np.ndarray, Phi_L: np.ndarray, presetL: str,
    note_R: int, cents_R: float, gain_R: float, A_R: np.ndarray, Phi_R: np.ndarray, presetR: str,
    master: float,
    held_notes_for_ui: List[int],
    pitch_source: str,
    keystation_present: bool,
    lead_mode: bool,
    lead_note: Optional[int],
    sustain_on_ui: bool,
    glide_tau_s_ui: float,
    glide_cc7_ui: int,
    clip_L: float,
    clip_R: float,
    harm_on_L: Optional[np.ndarray] = None,
    harm_on_R: Optional[np.ndarray] = None,
) -> np.ndarray:
    img = np.zeros((FS_H, FS_W, 3), dtype=np.uint8)
    img[:] = (18, 18, 18)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def text(s, x, y, scale=0.6, col=(230, 230, 230), thick=1):
        cv2.putText(img, s, (x, y), font, scale, col, thick, cv2.LINE_AA)

    def draw_phase_dial(cx: int, cy: int, phi_rad: float, col, r: int = 10):
        cv2.circle(img, (cx, cy), r, (120, 120, 120), 1, cv2.LINE_AA)
        ang = -math.pi / 2.0 + float(phi_rad)
        x2 = int(round(cx + (r - 2) * math.cos(ang)))
        y2 = int(round(cy + (r - 2) * math.sin(ang)))
        cv2.line(img, (cx, cy), (x2, y2), col, 2, cv2.LINE_AA)

    # Header
    text("MIDImix Fourier Series Synth", 20, 42, 1.1, (240, 240, 240), 2)
    text("q/ESC to quit", FS_W - 190, 42, 0.7, (170, 170, 170), 1)

    text(f"Edit target: {target_name(edit_t)}", 20, 78, 0.72, (255, 220, 180), 2)
    text(f"Master (CC{CC_MASTER}): {master:.2f}", 20, 108, 0.72, (220, 200, 255), 2)
    text(
        f"Channel gains: LEFT(CC{CC_CH_GAIN_L})={gain_L:.2f}  |  RIGHT(CC{CC_CH_GAIN_R})={gain_R:.2f}",
        20, 136, 0.55, (200, 220, 200), 1
    )

    if keystation_present:
        lm = "ON" if lead_mode else "OFF"
        sus = "ON" if sustain_on_ui else "OFF"
        text(
            f"Keystation: sustain(CC64)={sus} → lead={lm} | glide(CC7)={glide_cc7_ui:3d} → τ≈{glide_tau_s_ui*1000.0:5.1f} ms",
            20, 160, 0.55, (220, 200, 200), 1
        )

    if held_notes_for_ui:
        names = ", ".join(midi_note_to_name(n) for n in held_notes_for_ui[:12])
        if len(held_notes_for_ui) > 12:
            names += ", …"
        text(f"Pitch source: {pitch_source}  |  Held: {names}", 20, 184, 0.55, (200, 220, 255), 1)
    else:
        text(f"Pitch source: {pitch_source}", 20, 184, 0.55, (200, 220, 255), 1)

    if lead_mode and lead_note is not None:
        text(f"Lead note: {midi_note_to_name(int(lead_note))}", 20, 208, 0.60, (255, 210, 255), 1)

    # Column geometry
    margin = 20
    gap = 24
    col_w = (FS_W - 2 * margin - gap) // 2

    Lx1 = margin
    Lx2 = margin + col_w
    Rx1 = Lx2 + gap
    Rx2 = Rx1 + col_w

    col_top = 250
    harm_top = col_top + 70
    harm_h = 300

    rep_wave_top = harm_top + harm_h + 50
    rep_wave_h = 240
    rep_wave_bot = rep_wave_top + rep_wave_h

    chord_stereo_top = rep_wave_bot + 40
    chord_stereo_h = 220
    chord_stereo_bot = chord_stereo_top + chord_stereo_h

    chord_mix_top = chord_stereo_bot + 30
    chord_mix_h = 220
    chord_mix_bot = chord_mix_top + chord_mix_h

    nameL = midi_note_to_name(note_L)
    f0_base_L = midi_note_to_freq(note_L)
    f0_L = apply_detune(f0_base_L, cents_L)

    nameR = midi_note_to_name(note_R)
    f0_base_R = midi_note_to_freq(note_R)
    f0_R = apply_detune(f0_base_R, cents_R)

    def draw_channel_column(x1: int, x2: int, title: str, col,
                            note_name: str, f0_base: float, cents: float, f0: float,
                            A: np.ndarray, Phi: np.ndarray,
                            preset: str,
                            ch_gain: float,
                            harm_on: Optional[np.ndarray]):

        arb = (preset == PRESET_ARB)

        if arb:
            A_vis = A.copy()
            Phi_vis = Phi.copy()
            harm_label = "Harmonics (ARB): amp + phase"
        else:
            A_vis, Phi_vis = preset_harmonic_profile(preset, NUM_HARMONICS)
            harm_label = f"Harmonics ({preset})"

        A_vis = (A_vis * float(ch_gain)).astype(np.float32)

        text(f"{title} | {preset}", x1, col_top, 0.85, col, 2)
        text(f"Pitch: {note_name}  base={f0_base:7.2f} Hz", x1, col_top + 28, 0.52, (210, 210, 210), 1)
        text(f"Detune: {cents:+.1f}c  →  f0={f0:7.2f} Hz", x1, col_top + 50, 0.52, (210, 210, 210), 1)

        panel_x1, panel_y1 = x1, harm_top
        panel_x2, panel_y2 = x2, harm_top + harm_h
        cv2.rectangle(img, (panel_x1, panel_y1), (panel_x2, panel_y2), (25, 25, 25), -1)
        cv2.rectangle(img, (panel_x1, panel_y1), (panel_x2, panel_y2), (80, 80, 80), 1)
        text(harm_label, panel_x1 + 10, panel_y1 - 8, 0.55, (200, 200, 200), 1)

        inner_pad = 12
        bars_x0 = panel_x1 + inner_pad
        bars_x2 = panel_x2 - inner_pad
        bars_y0 = panel_y1 + 24
        bars_h2 = 160

        usable_w = max(50, bars_x2 - bars_x0)
        bar_gap = 10
        bar_w = max(18, int((usable_w - bar_gap * (NUM_HARMONICS - 1)) / NUM_HARMONICS))

        for i in range(NUM_HARMONICS):
            a = float(A_vis[i])
            h = int(a * bars_h2)

            x = bars_x0 + i * (bar_w + bar_gap)

            # background track
            cv2.rectangle(img, (x, bars_y0), (x + bar_w, bars_y0 + bars_h2), (40, 40, 40), -1)

            # NEW: muted detection (ARB only)
            is_muted = False
            if arb and (harm_on is not None) and i < int(harm_on.size):
                is_muted = float(harm_on[i]) < 0.5

            fill_col = col if not is_muted else (110, 110, 110)   # greyed out

            if h > 0:
                cv2.rectangle(img, (x, bars_y0 + bars_h2 - h), (x + bar_w, bars_y0 + bars_h2), fill_col, -1)

            # border
            cv2.rectangle(img, (x, bars_y0), (x + bar_w, bars_y0 + bars_h2), (110, 110, 110), 1)

            # label (dim if muted)
            idx_col = (220, 220, 220) if not is_muted else (150, 150, 150)
            text(f"{i+1}", x + max(0, bar_w // 2 - 6), bars_y0 + bars_h2 + 20, 0.50, idx_col, 1)

            # phase dial (dim if muted)
            dial_y = bars_y0 + bars_h2 + 60
            cx = x + bar_w // 2
            phi = float(Phi_vis[i])
            dial_col = col if not is_muted else (150, 150, 150)
            draw_phase_dial(cx, dial_y, phi, dial_col, r=10)

    draw_channel_column(Lx1, Lx2, "LEFT",  COL_LEFT,  nameL, f0_base_L, cents_L, f0_L, A_L, Phi_L, presetL, gain_L, harm_on_L)
    draw_channel_column(Rx1, Rx2, "RIGHT", COL_RIGHT, nameR, f0_base_R, cents_R, f0_R, A_R, Phi_R, presetR, gain_R, harm_on_R)

    bwL = max(50, (Lx2 - Lx1 - 20))
    bwR = max(50, (Rx2 - Rx1 - 20))

    if presetL == PRESET_ARB:
        yL = compute_fs_waveform(float(f0_L), A_L, Phi_L, gain_L, master, n_samples=bwL, n_periods=2.0)
        ttlL = "Waveform (LEFT)"
    else:
        yL = compute_preset_waveform(float(f0_L), presetL, gain_L, master, n_samples=bwL, n_periods=2.0)
        ttlL = f"Waveform (LEFT) {presetL}"

    if presetR == PRESET_ARB:
        yR = compute_fs_waveform(float(f0_R), A_R, Phi_R, gain_R, master, n_samples=bwR, n_periods=2.0)
        ttlR = "Waveform (RIGHT)"
    else:
        yR = compute_preset_waveform(float(f0_R), presetR, gain_R, master, n_samples=bwR, n_periods=2.0)
        ttlR = f"Waveform (RIGHT) {presetR}"
        
    yL_vis = yL
    yR_vis = yR
    if float(clip_L) < 0.999:
        yL_vis = np.clip(yL_vis, -float(clip_L), +float(clip_L)).astype(np.float32)
    if float(clip_R) < 0.999:
        yR_vis = np.clip(yR_vis, -float(clip_R), +float(clip_R)).astype(np.float32)

    _draw_wave_panel(img, ttlL, Lx1, rep_wave_top, Lx2, rep_wave_bot, yL_vis,
                    line_col=COL_LEFT, fixed_abs=WAVE_FIXED_ABS, clip_level=float(clip_L))

    _draw_wave_panel(img, ttlR, Rx1, rep_wave_top, Rx2, rep_wave_bot, yR_vis,
                    line_col=COL_RIGHT, fixed_abs=WAVE_FIXED_ABS, clip_level=float(clip_R))

    # Chord stereo + mix
    held = list(held_notes_for_ui)

    if keystation_present and lead_mode:
        if lead_note is not None:
            notes_L = [int(lead_note)]
            notes_R = [int(lead_note)]
            label_notes = f"LEAD: {midi_note_to_name(int(lead_note))}"
        else:
            notes_L = []
            notes_R = []
            label_notes = "LEAD: (none)"
    else:
        if held:
            notes_L = held
            notes_R = held
            label_notes = f"{len(held)} notes"
        else:
            notes_L = [int(note_L)]
            notes_R = [int(note_R)]
            label_notes = "mono fallback"

    chord_bw_L = max(50, (Lx2 - Lx1 - 20))
    chord_bw_R = max(50, (Rx2 - Rx1 - 20))
    chord_bw_mix = max(50, (Rx2 - Lx1 - 20))

    dur = _choose_chord_duration_seconds(held if held else [note_L], note_L, note_R, cents_L, cents_R)
    tL = np.linspace(0.0, dur, chord_bw_L, endpoint=False).astype(np.float32)
    tR = np.linspace(0.0, dur, chord_bw_R, endpoint=False).astype(np.float32)
    tM = np.linspace(0.0, dur, chord_bw_mix, endpoint=False).astype(np.float32)

    y_ch_L = _channel_wave_at_times(tL, notes_L, cents_L, presetL, A_L, Phi_L, gain_L, master)
    y_ch_R = _channel_wave_at_times(tR, notes_R, cents_R, presetR, A_R, Phi_R, gain_R, master)

    y_mix_L = _channel_wave_at_times(tM, notes_L, cents_L, presetL, A_L, Phi_L, gain_L, master)
    y_mix_R = _channel_wave_at_times(tM, notes_R, cents_R, presetR, A_R, Phi_R, gain_R, master)
    y_ch_mix = 0.5 * (y_mix_L + y_mix_R)

    beat_hint = ""
    ref_note = (min(notes_L) if notes_L else min(note_L, note_R))
    f_base = midi_note_to_freq(int(ref_note))
    fL_ref = apply_detune(f_base, cents_L)
    fR_ref = apply_detune(f_base, cents_R)
    beat = abs(fL_ref - fR_ref)
    if beat > 0.15:
        beat_hint = f" | beat≈{beat:.2f}Hz"

    ttlCL = f"Chord SUM (LEFT) — {label_notes} | {dur:.3f}s{beat_hint}"
    ttlCR = f"Chord SUM (RIGHT) — {label_notes} | {dur:.3f}s{beat_hint}"
    ttlCM = f"Chord MIX (L+R)/2 — {label_notes} | {dur:.3f}s{beat_hint}"

    _draw_wave_panel(img, ttlCL, Lx1, chord_stereo_top, Lx2, chord_stereo_bot, y_ch_L, line_col=COL_CHORD_L, fixed_abs=WAVE_FIXED_ABS)
    _draw_wave_panel(img, ttlCR, Rx1, chord_stereo_top, Rx2, chord_stereo_bot, y_ch_R, line_col=COL_CHORD_R, fixed_abs=WAVE_FIXED_ABS)
    _draw_wave_panel(img, ttlCM, Lx1, chord_mix_top, Rx2, chord_mix_bot, y_ch_mix, line_col=COL_CHORD_MIX, fixed_abs=WAVE_FIXED_ABS)

    return img


# =========================
# MIDImix visualiser drawing (clean layout + extra buttons)
# =========================
def _mm_draw_knob(img, cx: int, cy: int, value: int, label: str, highlight: bool = False) -> None:
    ring_col = COL_HI if highlight else (90, 90, 90)
    face_col = (35, 35, 35)

    cv2.circle(img, (cx, cy), MM_KNOB_R + 2, ring_col, 2, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), MM_KNOB_R, face_col, -1, cv2.LINE_AA)

    # Put CC midpoint (64) at the top (12 o'clock), with a 270° sweep around it.
    MID_ANG = -90.0
    SWEEP = 270.0
    START_ANG = MID_ANG - 0.5 * SWEEP   # -225°
    END_ANG   = MID_ANG + 0.5 * SWEEP   #  45°

    # ticks

    for i, a in enumerate(np.linspace(START_ANG, END_ANG, 11)):
        rad = np.deg2rad(a)
        x1 = int(cx + (MM_KNOB_R + 6) * np.cos(rad))
        y1 = int(cy + (MM_KNOB_R + 6) * np.sin(rad))
        x2 = int(cx + (MM_KNOB_R + 8) * np.cos(rad))
        y2 = int(cy + (MM_KNOB_R + 8) * np.sin(rad))
        thickness = 2
        if i == 0 or i == 10:
            thickness = 4
        cv2.line(img, (x1, y1), (x2, y2), (165, 165, 165), thickness, cv2.LINE_AA)

    # pointer
    u = cc_to_unit(value)              # 0..1
    ang = START_ANG + SWEEP * u
    rad = np.deg2rad(ang)
    x = int(cx + (MM_KNOB_R - 6) * np.cos(rad))
    y = int(cy + (MM_KNOB_R - 6) * np.sin(rad))
    cv2.line(img, (cx, cy), (x, y), (240, 240, 240), 5, cv2.LINE_AA)



def _mm_draw_fader(img, cx: int, value: int, label: str, highlight: bool = False) -> None:
    top, bot = MM_FADER_TOP_Y, MM_FADER_BOT_Y
    x1, x2 = cx - MM_TRACK_W // 2, cx + MM_TRACK_W // 2

    track_col = (10, 10, 10)
    border = COL_HI if highlight else (20, 20, 20)

    cv2.rectangle(img, (x1, top), (x2, bot), track_col, -1)
    cv2.rectangle(img, (x1, top), (x2, bot), border, 2)

    norm = cc_to_unit(value)
    y = int(bot - norm * (bot - top))

    hx1, hx2 = cx - MM_HANDLE_W // 2, cx + MM_HANDLE_W // 2
    hy1 = y - MM_HANDLE_H // 2
    hy1 = max(top + 2, min(hy1, bot - MM_HANDLE_H - 2))
    hy2 = hy1 + MM_HANDLE_H

    cv2.rectangle(img, (hx1, hy1), (hx2, hy2), (50, 50, 50), -1)
    cv2.rectangle(img, (hx1, hy1), (hx2, hy2), (55, 55, 55), 2)
    cv2.line(img, (cx - MM_HANDLE_W // 2 + 5 , (hy1 + hy2) // 2), (cx + MM_HANDLE_W // 2 - 5, (hy1 + hy2) // 2), (195, 195, 195), 4)

    _text(img, label, cx - 22, MM_FADER_TOP_Y - 18, scale=0.46, col=COL_TEXT_DIM, thick=1)


def _mm_draw_button(img, rect: Tuple[int, int, int, int], text: str, pressed: bool) -> None:
    x, y, w, h = rect
    bg = (28, 28, 28)
    on = COL_ACCENT
    border = (120, 120, 120)

    cv2.rectangle(img, (x, y), (x + w, y + h), on if pressed else bg, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), border, 1)

    # --- true centering using text pixel metrics ---
    scale = 0.4
    thick = 1

    (tw, th), baseline = cv2.getTextSize(text, MM_FONT, scale, thick)

    # OpenCV draws text at the *baseline* (bottom-left), not top-left.
    tx = x + (w - tw) // 2
    ty = y + (h + th) // 2 + 2  # put baseline so the glyph box is centered
    # optional: compensate baseline a touch
    ty = ty - baseline // 2

    _text(img, text, tx, ty, scale=scale, col=(245, 245, 245), thick=thick)



def _strip_x(ch: int) -> int:
    return MM_MARGIN_L + ch * MM_COL_W


def _strip_inner(cx_strip: int) -> int:
    return cx_strip + MM_COL_W // 2


def _button_rect_centered(cx: int, y: int) -> Tuple[int, int, int, int]:
    x = cx - MM_BTN_W // 2
    return (x, y, MM_BTN_W, MM_BTN_H)


def mm_button_rects() -> Dict[int, Tuple[int, int, int, int]]:
    """
    Returns note -> rect for:
      - per-channel MUTE / REC ARM buttons
      - BANK < / >
      - SOLO
      - SEND ALL
    """
    rects: Dict[int, Tuple[int, int, int, int]] = {}

    # per-channel
    for ch in range(8):
        cx = _strip_inner(_strip_x(ch))
        rects[MIDIMIX_MUTE_NOTES[ch]] = _button_rect_centered(cx, MM_BTN_MUTE_Y)
        rects[MIDIMIX_RECARM_NOTES[ch]] = _button_rect_centered(cx, MM_BTN_REC_Y)
        
    cx = _strip_inner(_strip_x(8))
    rects[MIDIMIX_SOLO_NOTE] = _button_rect_centered(cx, MM_BTN_REC_Y)

    # right panel buttons (aligned with knob rows 2/3, solo above master fader)
    master_strip_x = _strip_x(8)
    cxm = _strip_inner(master_strip_x)

    # SEND ALL near top of right panel
    rects[MIDIMIX_SEND_ALL_NOTE] = _button_rect_centered(cxm, MM_KNOB_ROW_YS[0] - MM_BTN_H // 2)

    # BANK aligned with row2/row3
    rects[MIDIMIX_BANK_LEFT_NOTE] = _button_rect_centered(cxm, MM_KNOB_ROW_YS[1] - MM_BTN_H // 2)
    rects[MIDIMIX_BANK_RIGHT_NOTE] = _button_rect_centered(cxm, MM_KNOB_ROW_YS[2] - MM_BTN_H // 2)


    return rects



def draw_midimix_visualiser(
    *,
    model: Any,
    port_name: str,
    now: float,
    mode_str: str,
    presetL: str,
    presetR: str,
) -> np.ndarray:
    
    #img = np.zeros((MM_H, MM_W, 3), dtype=np.uint8)
    #img[:] = COL_BG
    #_apply_gradient_background(img)

    global _MM_BG, _MM_BUTTON_RECTS
    if _MM_BG is None:
        _MM_BG = _build_mm_background()
    if _MM_BUTTON_RECTS is None:
        _MM_BUTTON_RECTS = mm_button_rects()

    img = _MM_BG.copy()

    cc_state = getattr(model, "cc_state", {})
    note_pressed = getattr(model, "note_pressed", {})
    button_rects = _MM_BUTTON_RECTS
    
    _text(
        img,
        f"AKAI MIDIMIX",
        20, 80, scale=2, col=COL_TEXT, thick=1
    )

    strip_top = MM_FADER_TOP_Y - 6
    strip_bot = MM_H - 40

    for col in range(9):
        x = _strip_x(col)
        txt = str(col + 1)
        offset = 0
        if col == 8:
            txt = "MASTER"
            offset = -25
        _text(img, txt, x + MM_COL_W // 2 - 6 + offset, strip_top - 13, scale=0.5, col=(255, 255, 255), thick=1)
        cv2.rectangle(img, (x + 6, strip_top), (x + MM_COL_W - 8, strip_bot), (20, 20, 20), 10)
        cv2.rectangle(img, (x + 6, strip_top), (x + MM_COL_W - 8, strip_bot), (30, 30, 30), -1)


        label = f"CH {col+1}" if col < 8 else "MASTER"
        #_text(img, label, x + 14, MM_MARGIN_T + 26, scale=0.72, col=COL_TEXT, thick=2)

    # draw per-channel knobs + buttons + faders
    cc_state = getattr(model, "cc_state", {})
    note_pressed = getattr(model, "note_pressed", {})

    button_rects = mm_button_rects()

    for ch in range(8):
        sx = _strip_x(ch)
        cx = _strip_inner(sx)

        # knobs
        for r, row in enumerate(ALL_KNOBS):
            cc = int(row[ch])
            st = cc_state.get(cc)
            value = int(getattr(st, "value", 0))
            last_t = float(getattr(st, "last_change_t", 0.0))
            hi = (now - last_t) < 0.20

            # label: keep it clean
            if r == 0 and cc in (CC_CH_GAIN_L, CC_CH_GAIN_R):
                label = "GAIN"
            elif r == 2:
                label = f"ϕ  CC{cc}"
            else:
                label = f"CC{cc}"
            label = ""

            _mm_draw_knob(img, cx, MM_KNOB_ROW_YS[r], value, label, highlight=hi)

        # MUTE / REC ARM buttons
        mute_note = MIDIMIX_MUTE_NOTES[ch]
        rec_note = MIDIMIX_RECARM_NOTES[ch]

        # Show latched mute state (reflect edit target)
        edit_t = int(getattr(model, "edit_target", 0))
        harmL = getattr(model, "harm_on_L", None)
        harmR = getattr(model, "harm_on_R", None)

        muted = False
        if harmL is not None and harmR is not None:
            if edit_t == 1:      # TARGET_LEFT
                muted = float(harmL[ch]) < 0.5
            elif edit_t == 2:    # TARGET_RIGHT
                muted = float(harmR[ch]) < 0.5
            else:                # TARGET_BOTH
                muted = (float(harmL[ch]) < 0.5) or (float(harmR[ch]) < 0.5)

        _mm_draw_button(img, button_rects[mute_note], "MUTE", muted)
        _mm_draw_button(img, button_rects[rec_note], "REC",  bool(note_pressed.get(rec_note, False)))

        # fader
        fcc = int(CC_FADERS[ch])
        st = cc_state.get(fcc)
        value = int(getattr(st, "value", 0))
        last_t = float(getattr(st, "last_change_t", 0.0))
        hi = (now - last_t) < 0.20
        label = f"CC{fcc}"
        label = ""
        _mm_draw_fader(img, cx, value, label, highlight=hi)

    # master strip
    master_strip_x = _strip_x(8)
    mcx = _strip_inner(master_strip_x)

    # labels for right-side buttons
    #_text(img, "SEND ALL", master_strip_x + 22, MM_KNOB_ROW_YS[0] - 18, scale=0.50, col=COL_TEXT_DIM, thick=1)
    #_text(img, "BANK LEFT",     master_strip_x + 22, MM_KNOB_ROW_YS[1] - 18, scale=0.50, col=COL_TEXT_DIM, thick=1)
    #_text(img, "BANK RIGHT",     master_strip_x + 22, MM_KNOB_ROW_YS[2] - 18, scale=0.50, col=COL_TEXT_DIM, thick=1)

    # buttons on right panel
    _mm_draw_button(img, button_rects[MIDIMIX_SEND_ALL_NOTE], "SEND ALL", bool(note_pressed.get(MIDIMIX_SEND_ALL_NOTE, False)))
    _mm_draw_button(img, button_rects[MIDIMIX_BANK_LEFT_NOTE], "BANK LEFT", bool(note_pressed.get(MIDIMIX_BANK_LEFT_NOTE, False)))
    _mm_draw_button(img, button_rects[MIDIMIX_BANK_RIGHT_NOTE], "BANK RIGHT", bool(note_pressed.get(MIDIMIX_BANK_RIGHT_NOTE, False)))
    _mm_draw_button(img, button_rects[MIDIMIX_SOLO_NOTE], "SOLO", bool(note_pressed.get(MIDIMIX_SOLO_NOTE, False)))

    # master fader
    st = cc_state.get(CC_MASTER)
    value = int(getattr(st, "value", 0))
    last_t = float(getattr(st, "last_change_t", 0.0))
    hi = (now - last_t) < 0.20
    label = f"CC{CC_MASTER}"
    label = ""
    _mm_draw_fader(img, mcx, value, label, highlight=hi)

    # last midi msg (small, bottom-left)
    #last_midi_msg = getattr(model, "last_midi_msg", None)
    #if last_midi_msg is not None:
    #    _text(img, f"Last MIDI: {str(last_midi_msg)}", 14, MM_H - 12, scale=0.45, col=COL_TEXT_DIM, thick=1)

    return img


# =========================
# Hit-testing + mouse interaction
# =========================
def mm_y_to_fader_value(y: int) -> int:
    top, bot = MM_FADER_TOP_Y, MM_FADER_BOT_Y
    y = max(top, min(bot, int(y)))
    norm = (bot - y) / float(bot - top)
    return clamp127(int(round(norm * 127.0)))


def mm_knob_center_for_cc(target_cc: int) -> Optional[Tuple[int, int]]:
    target_cc = int(target_cc)
    for ch in range(8):
        cx = _strip_inner(_strip_x(ch))
        for r, row in enumerate(ALL_KNOBS):
            cc = int(row[ch])
            if cc == target_cc:
                cy = int(MM_KNOB_ROW_YS[r])
                return (int(cx), int(cy))
    return None

def _wrap_deg(a: float) -> float:
    """Wrap degrees to [0, 360)."""
    a = a % 360.0
    if a < 0.0:
        a += 360.0
    return a


def mm_knob_value_from_click(cc: int, x: int, y: int) -> Optional[int]:
    """
    Convert click position to CC value using angle relative to knob center.

    Mapping matches draw (midpoint at top):
        START = -225°, END = +45° (i.e. START + 270°)
        ang = START + SWEEP*u
    """
    ctr = mm_knob_center_for_cc(cc)
    if ctr is None:
        return None

    cx, cy = ctr
    dx = float(x - cx)
    dy = float(y - cy)

    r2 = dx * dx + dy * dy
    min_r = 7.0
    max_r = float(MM_KNOB_R + 14)
    if r2 < (min_r * min_r) or r2 > (max_r * max_r):
        return None

    # Same coordinate convention as drawing: atan2(dy, dx) with +y down is fine as long as draw uses cos/sin.
    ang_raw = math.degrees(math.atan2(dy, dx))  # [-180, 180]

    MID_ANG = -90.0
    SWEEP = 270.0
    START_ANG = MID_ANG - 0.5 * SWEEP   # -225
    END_ANG = MID_ANG + 0.5 * SWEEP     #  +45

    # Move ang_raw into the same 360° "branch" as START_ANG, so the sweep interval is contiguous.
    start_w = _wrap_deg(START_ANG)
    end_w = _wrap_deg(END_ANG)          # for these values this is 45
    a_w = _wrap_deg(ang_raw)

    # Represent angles in [start_w, start_w + 360)
    if a_w < start_w:
        a_w += 360.0
    end_w2 = end_w
    if end_w2 < start_w:
        end_w2 += 360.0

    # Reject clicks outside the active sweep.
    if a_w < start_w or a_w > end_w2:
        return None

    u = (a_w - start_w) / SWEEP  # 0..1
    return clamp127(int(round(u * 127.0)))

def mm_hit_test(x: int, y: int) -> Optional[Tuple[str, int]]:
    """
    Returns:
      ("note", note) or ("knob", cc) or ("fader", cc) or None
    """
    # buttons first
    rects = mm_button_rects()
    for note, (bx, by, bw, bh) in rects.items():
        if bx <= x <= bx + bw and by <= y <= by + bh:
            return ("note", int(note))

    # knobs
    for ch in range(8):
        cx = _strip_inner(_strip_x(ch))
        for r, row in enumerate(ALL_KNOBS):
            cc = int(row[ch])
            cy = int(MM_KNOB_ROW_YS[r])
            dx = x - cx
            dy = y - cy
            if (dx * dx + dy * dy) <= int((MM_KNOB_R + 10) ** 2):
                return ("knob", cc)

    # faders
    def hit_fader_at(cx: int, cc: int) -> Optional[Tuple[str, int]]:
        if abs(x - cx) <= (MM_HANDLE_W // 2 + 10) and MM_FADER_TOP_Y <= y <= MM_FADER_BOT_Y:
            return ("fader", cc)
        return None

    for ch in range(8):
        cx = _strip_inner(_strip_x(ch))
        out = hit_fader_at(cx, int(CC_FADERS[ch]))
        if out is not None:
            return out

    # master
    mcx = _strip_inner(_strip_x(8))
    out = hit_fader_at(mcx, int(CC_MASTER))
    if out is not None:
        return out

    return None


class MIDImixMouse:
    """
    Mouse controller for the MIDImix visualiser:
      - drag faders
      - angle-set knobs (drag supported)
      - click buttons (note on/off)
    """
    def __init__(self, model: Any):
        self.model = model
        self.drag_kind: Optional[str] = None   # "knob" / "fader"
        self.drag_cc: Optional[int] = None
        self.held_note: Optional[int] = None  # note being held from click

    def _set_cc(self, cc: int, value: int, now: float) -> None:
        if hasattr(self.model, "process_midimix_cc"):
            self.model.process_midimix_cc(int(cc), int(value), float(now), source="GUI")

    def _set_note(self, note: int, down: bool, now: float) -> None:
        if hasattr(self.model, "process_midimix_note"):
            self.model.process_midimix_note(int(note), bool(down), float(now), source="GUI")

    def mouse_callback(self, event, x, y, flags, userdata) -> None:
        now = cv2.getTickCount() / cv2.getTickFrequency()

        if event == cv2.EVENT_LBUTTONDOWN:
            hit = mm_hit_test(int(x), int(y))
            if hit is None:
                return

            kind, ident = hit

            if kind == "note":
                self.held_note = int(ident)
                self._set_note(self.held_note, True, now)
                return

            if kind == "fader":
                self.drag_kind = "fader"
                self.drag_cc = int(ident)
                self._set_cc(self.drag_cc, mm_y_to_fader_value(int(y)), now)
                return

            if kind == "knob":
                self.drag_kind = "knob"
                self.drag_cc = int(ident)
                v = mm_knob_value_from_click(self.drag_cc, int(x), int(y))
                if v is not None:
                    self._set_cc(self.drag_cc, v, now)
                return

        if event == cv2.EVENT_MOUSEMOVE:
            if self.drag_kind == "fader" and self.drag_cc is not None and (flags & cv2.EVENT_FLAG_LBUTTON):
                self._set_cc(self.drag_cc, mm_y_to_fader_value(int(y)), now)
                return

            if self.drag_kind == "knob" and self.drag_cc is not None and (flags & cv2.EVENT_FLAG_LBUTTON):
                v = mm_knob_value_from_click(self.drag_cc, int(x), int(y))
                if v is not None:
                    self._set_cc(self.drag_cc, v, now)
                return

        if event == cv2.EVENT_LBUTTONUP:
            # release note if held
            if self.held_note is not None:
                self._set_note(self.held_note, False, now)
                self.held_note = None

            # stop dragging
            self.drag_kind = None
            self.drag_cc = None
