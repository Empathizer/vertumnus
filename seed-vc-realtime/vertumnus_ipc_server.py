"""Headless conversion service for RealtimeVCEngine, spoken to over stdin/stdout
by Vertumnus's main backend (backend/seedvc_engine/) instead of owning the
microphone/speakers itself.

Why not just drive start_stream()/stop_stream() like real-time-gui.py does:
that path owns exactly one input and one output device, with no way to also
send a copy to a second "monitor" device -- which is exactly what Vertumnus's
own AudioPipeline already does for RVC/DDSP (virtual mic for the call app +
a separate real headphone/speaker monitor for the user, at the same time).
Rather than reimplement that dual-output logic here, this process is a pure
per-block conversion service: the parent owns every actual audio device and
just pipes raw audio blocks through this one for the model math.

Wire protocol:
  - All logging goes to stderr. stdout carries ONLY the binary protocol below,
    since mixing text and binary on one stream is fragile.
  - On startup, once the engine and buffers are ready, this process writes one
    line to stderr: "HANDSHAKE {json}" with samplerate and block_frame (in
    samples) -- the parent needs block_frame to know the exact chunk size to
    send.
  - Then it loops: read exactly block_frame*4 bytes from stdin (one block of
    little-endian float32 mono PCM), run it through the engine, write back
    exactly block_frame*4 bytes to stdout. EOF on stdin (parent closed the
    pipe) ends the loop and exits cleanly.
"""
import argparse
import json
import struct
import sys
import types

import numpy as np

from realtime_vc_engine import RealtimeVCEngine


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-audio", required=True)
    parser.add_argument("--diffusion-steps", type=int, default=10)
    parser.add_argument("--block-time", type=float, default=0.3)
    parser.add_argument("--crossfade-time", type=float, default=0.05)
    parser.add_argument("--extra-time-ce", type=float, default=2.5)
    parser.add_argument("--extra-time", type=float, default=0.5)
    parser.add_argument("--extra-time-right", type=float, default=0.02)
    parser.add_argument("--inference-cfg-rate", type=float, default=0.7)
    parser.add_argument("--max-prompt-length", type=float, default=3.0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    engine_args = types.SimpleNamespace(checkpoint_path=None, config_path=None, fp16=args.fp16, gpu=args.gpu)

    log("Loading models...")
    engine = RealtimeVCEngine(engine_args)
    log(f"Engine loaded on device: {engine.device}")

    engine.set_config(
        reference_audio_path=args.reference_audio,
        diffusion_steps=args.diffusion_steps,
        sr_type="sr_model",
        block_time=args.block_time,
        crossfade_time=args.crossfade_time,
        extra_time_ce=args.extra_time_ce,
        extra_time=args.extra_time,
        extra_time_right=args.extra_time_right,
        inference_cfg_rate=args.inference_cfg_rate,
        max_prompt_length=args.max_prompt_length,
    )
    # _prepare_buffers() (not start_stream()) -- we never open our own
    # sd.Stream; get_device_channels()/get_device_samplerate() only need
    # sd.default.device to exist, so point it at whatever the system default
    # is purely for buffer sizing.
    import sounddevice as sd
    sd.default.device = (sd.default.device[0], sd.default.device[1])
    engine._prepare_buffers()

    block_frame = engine.block_frame
    samplerate = engine.config.samplerate
    log(f"HANDSHAKE {json.dumps({'samplerate': samplerate, 'block_frame': block_frame})}")

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    block_bytes = block_frame * 4  # float32

    log("Ready, entering block loop.")
    while True:
        raw = stdin.read(block_bytes)
        if len(raw) < block_bytes:
            log(f"Stdin closed or short read ({len(raw)} bytes) -- exiting.")
            break
        chunk = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        try:
            out = engine._process_block(chunk)
        except Exception as e:
            log(f"Inference error, sending silence for this block: {e}")
            out = np.zeros(block_frame, dtype=np.float32)
        if len(out) != block_frame:
            # Defensive: _process_block should always return block_frame
            # samples, but pad/truncate rather than desync the protocol if
            # something upstream ever changes that.
            fixed = np.zeros(block_frame, dtype=np.float32)
            n = min(len(out), block_frame)
            fixed[:n] = out[:n]
            out = fixed
        stdout.write(out.astype("<f4").tobytes())
        stdout.flush()


if __name__ == "__main__":
    main()
