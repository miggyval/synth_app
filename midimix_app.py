#!/usr/bin/env python3
"""
MIDImix + Synth controller/app.

Shows:
  - WIN_MM: MIDImix visualiser (interactive mouse GUI)
  - WIN_FS: Fourier / signal visualisation

Requires:
  - synth_model.py providing SynthModel + constants imported in midimix_view.py
  - midimix_view.py (this file)
"""

import time
from contextlib import ExitStack

import mido
import sounddevice as sd
import cv2
import numpy as np

import argparse

from midimix_model import (
    SynthModel,
    WIN_MM, WIN_FS,
    SAMPLE_RATE, BLOCKSIZE,
    CC_MASTER,
    target_name,
    MIDIMIX_MUTE_NOTES,
    NUM_HARMONICS
)

from midimix_view import (
    MIDImixMouse,
    draw_midimix_visualiser,
    draw_fs_ui,
)

from synth_interpreter import SynthInterpreter
from app_router import AppRouter
from control_bus import ControlBus

def find_midimix_port() -> str | None:
    names = mido.get_input_names()
    for n in names:
        ln = n.lower()
        if "midimix" in ln or "midi mix" in ln or "midi-mix" in ln:
            return n
    return None

def find_midimix_out_port() -> str | None:
    names = mido.get_output_names()
    for n in names:
        ln = n.lower()
        if "midimix" in ln or "midi mix" in ln or "midi-mix" in ln:
            return n
    return None



def find_keystation_port() -> str | None:
    names = mido.get_input_names()
    for n in names:
        ln = n.lower()
        if "keystation" in ln and "mini" in ln and "32" in ln:
            return n
    return None

def midimix_led(outport, note: int, on: bool, channel: int = 0) -> None:
    vel = 127 if on else 0
    outport.send(mido.Message("note_on", channel=channel, note=int(note), velocity=int(vel)))

def sync_mute_leds(outport, model) -> None:
    if outport is None:
        return

    t = int(getattr(model, "edit_target", 0))  # 0 BOTH, 1 LEFT, 2 RIGHT
    harmL = getattr(model, "harm_on_L", None)
    harmR = getattr(model, "harm_on_R", None)
    if harmL is None or harmR is None:
        return

    for i, note in enumerate(MIDIMIX_MUTE_NOTES):
        if t == 1:      # LEFT
            muted = float(harmL[i]) < 0.5
        elif t == 2:    # RIGHT
            muted = float(harmR[i]) < 0.5
        else:           # BOTH (single LED can't show "mixed", so pick OR)
            muted = (float(harmL[i]) < 0.5) or (float(harmR[i]) < 0.5)

        midimix_led(outport, note, muted, channel=0)


def _safe_virtual_defaults(model) -> None:
    """
    If no MIDImix is present, keep the GUI usable and seed state.
    """
    now = time.time()
    if hasattr(model, "process_midimix_cc"):
        model.process_midimix_cc(CC_MASTER, 90, now, source="VIRTUAL")
    else:
        # fallback if you ever call this with something else
        if hasattr(model, "cc_state"):
            st = model.cc_state.get(CC_MASTER)
            if st is None:
                # create minimal stub
                class _S: pass
                st = _S()
                st.value = 0
                st.last_change_t = 0.0
                model.cc_state[CC_MASTER] = st
            st.value = 90
            st.last_change_t = now
            
            
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--no-midimix-gui",
        action="store_true",
        help="Disable the MIDImix GUI window (no WIN_MM, no mouse control).",
    )
    return p.parse_args()



def main() -> None:
    
    args = parse_args()
    show_mm = not args.no_midimix_gui
    
    engine = SynthModel()
    bus = ControlBus()
    interp = SynthInterpreter(num_harmonics=NUM_HARMONICS)
    model = AppRouter(bus, interp, engine)
    midimix_name = find_midimix_port()
    keys_name = find_keystation_port()
    
    midimix_out_name = find_midimix_out_port()
    outport_mix = None

    midimix_present = midimix_name is not None
    keystation_present = keys_name is not None
    
    interp.p.keystation_connected = bool(keystation_present)


    if not midimix_present:
        midimix_name = "(virtual MIDImix)"
        _safe_virtual_defaults(model)

    # Let the model know (if it tracks this)
    if hasattr(model, "keystation_connected"):
        model.keystation_connected = bool(keystation_present)

    print(f"Using MIDImix input: {midimix_name}")
    if keystation_present:
        print(f"Using Keystation input: {keys_name}")
    else:
        print("Keystation not detected at startup.")
    print("Press q/ESC in either window to quit.")

    # Windows
    mouse = None
    if show_mm:
        cv2.namedWindow(WIN_MM, cv2.WINDOW_AUTOSIZE)
        mouse = MIDImixMouse(model)
        cv2.setMouseCallback(WIN_MM, mouse.mouse_callback)
        
    cv2.namedWindow(WIN_FS, cv2.WINDOW_AUTOSIZE)

    # Audio
    stream = sd.OutputStream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCKSIZE,
        channels=2,
        dtype="float32",
        callback=engine.audio_callback,
    )

    inport_mix = None
    inport_keys = None

    try:
        with ExitStack() as stack:
            stack.enter_context(stream)

            if midimix_present:
                inport_mix = stack.enter_context(mido.open_input(midimix_name))

            if keystation_present:
                # avoid double-open if OS exposes same name
                if (not midimix_present) or (keys_name != midimix_name):
                    inport_keys = stack.enter_context(mido.open_input(keys_name))


            if midimix_out_name is not None:
                outport_mix = stack.enter_context(mido.open_output(midimix_out_name))

            while True:
                now = time.time()

                # -----------------
                # MIDI input
                # -----------------
                if inport_mix is not None:
                    for msg in inport_mix.iter_pending():
                        model.last_midi_msg = msg
                        if msg.type == "control_change" and getattr(msg, "channel", 0) == 0:
                            model.process_midimix_cc(int(msg.control), int(msg.value), now, source="MIDI")
                        elif msg.type in ("note_on", "note_off"):
                            note = int(msg.note)
                            vel = int(getattr(msg, "velocity", 0))
                            is_down = (msg.type == "note_on" and vel > 0)
                            if msg.type == "note_off" or (msg.type == "note_on" and vel == 0):
                                is_down = False
                            model.process_midimix_note(note, is_down, now, source="MIDI")
                            
                            if is_down and outport_mix is not None:
                                sync_mute_leds(outport_mix, model)

                if inport_keys is not None:
                    for msg in inport_keys.iter_pending():
                        model.last_midi_msg = msg
                        if hasattr(model, "process_keystation_msg"):
                            model.process_keystation_msg(msg, now)

                # -----------------
                # UI snapshots
                # -----------------
                snap = {}
                if hasattr(model, "snapshot_for_ui"):
                    snap = model.snapshot_for_ui() or {}

                # MIDImix window
                
                edit_t = int(snap.get("edit_target", 0))
                presetL = str(snap.get("presetL", ""))
                presetR = str(snap.get("presetR", ""))
                
                # Fourier/signal window (robust defaults)
                note_L = int(snap.get("note_L", 69))
                note_R = int(snap.get("note_R", 69))
                cents_L = float(snap.get("cents_L", 0.0))
                cents_R = float(snap.get("cents_R", 0.0))
                gain_L = float(snap.get("gain_L", 1.0))
                gain_R = float(snap.get("gain_R", 1.0))
                master = float(snap.get("master", 1.0))
                
                
                A_L = snap.get("A_L", np.zeros(8, dtype=np.float32))
                Phi_L = snap.get("Phi_L", np.zeros(8, dtype=np.float32))
                A_R = snap.get("A_R", np.zeros(8, dtype=np.float32))
                Phi_R = snap.get("Phi_R", np.zeros(8, dtype=np.float32))
                
                harm_on_L = snap.get("harm_on_L", np.ones(8, dtype=np.float32))
                harm_on_R = snap.get("harm_on_R", np.ones(8, dtype=np.float32))


                held = list(snap.get("held_notes_for_ui", snap.get("held_notes", [])) or [])
                pitch_source = str(snap.get("pitch_source", ""))
                ks_present = bool(snap.get("keystation_present", getattr(model, "keystation_connected", False)))
                lead_mode = bool(snap.get("lead_mode", False))
                lead_note = snap.get("lead_note", None)
                sustain_on_ui = bool(snap.get("sustain_on_ui", snap.get("sustain_on", False)))
                glide_tau_s_ui = float(snap.get("glide_tau_s_ui", snap.get("glide_tau_s", 0.0)))
                glide_cc7_ui = int(snap.get("glide_cc7_ui", snap.get("glide_cc7", 0)))
                
                clip_L = float(snap.get("clip_L", 1.0))
                clip_R = float(snap.get("clip_R", 1.0))
                
                if show_mm:
                    img_mm = draw_midimix_visualiser(
                        model=model,
                        port_name=midimix_name,
                        now=now,
                        mode_str=target_name(edit_t),
                        presetL=presetL,
                        presetR=presetR,
                    )
                    cv2.imshow(WIN_MM, img_mm)

                img_fs = draw_fs_ui(
                    edit_t=edit_t,
                    note_L=note_L, cents_L=cents_L, gain_L=gain_L, A_L=A_L, Phi_L=Phi_L, presetL=presetL,
                    note_R=note_R, cents_R=cents_R, gain_R=gain_R, A_R=A_R, Phi_R=Phi_R, presetR=presetR,
                    master=master,
                    held_notes_for_ui=held,
                    pitch_source=pitch_source,
                    keystation_present=ks_present,
                    lead_mode=lead_mode,
                    lead_note=lead_note if (lead_note is None or isinstance(lead_note, int)) else int(lead_note),
                    sustain_on_ui=sustain_on_ui,
                    glide_tau_s_ui=glide_tau_s_ui,
                    glide_cc7_ui=glide_cc7_ui,
                    harm_on_L=harm_on_L,
                    harm_on_R=harm_on_R,
                    clip_L=clip_L,
                    clip_R=clip_R
                )

                cv2.imshow(WIN_FS, img_fs)

                # quit keys
                key = cv2.waitKey(10) & 0xFF
                if key in (27, ord("q")):
                    break

                time.sleep(0.001)

    finally:
        cv2.destroyAllWindows()
        print("Exited cleanly.")


if __name__ == "__main__":
    main()
