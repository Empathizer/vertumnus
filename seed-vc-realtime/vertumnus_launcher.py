"""Headless launcher for RealtimeVCEngine, driven by CLI args instead of the
bundled PySimpleGUI app -- meant to be spawned as a subprocess by Vertumnus's
main backend (backend/seedvc_engine/) when the user picks "Seed-VC
(zero-shot)" as the voice engine.

Kept in this repo's own venv (separate from backend/venv) since seed-vc's
pinned dependencies (torch==2.4.0, transformers==4.46.3, funasr, modelscope)
would conflict with what backend/venv already has for RVC/DDSP support --
same isolation pattern as rvc_training/ and ddsp_training/, just for an
inference engine instead of a training tool.

Prints "READY" to stdout once streaming has actually started (the parent
process's cue that startup succeeded and it's safe to report "running" to
the user), and shuts down cleanly on SIGTERM/SIGINT.
"""
import argparse
import signal
import sys
import time
import types

import sounddevice as sd

from realtime_vc_engine import RealtimeVCEngine


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-device", required=True, help="Input device name (matched via sounddevice)")
    parser.add_argument("--output-device", required=True, help="Output device name (matched via sounddevice)")
    parser.add_argument("--reference-audio", required=True, help="Path to the target voice's reference clip (1-30s)")
    parser.add_argument("--diffusion-steps", type=int, default=10)
    parser.add_argument("--block-time", type=float, default=1.0)
    parser.add_argument("--crossfade-time", type=float, default=0.05)
    parser.add_argument("--extra-time-ce", type=float, default=2.5)
    parser.add_argument("--extra-time", type=float, default=0.5)
    parser.add_argument("--extra-time-right", type=float, default=0.02)
    parser.add_argument("--inference-cfg-rate", type=float, default=0.7)
    parser.add_argument("--max-prompt-length", type=float, default=3.0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    cli_args = parser.parse_args()

    engine_args = types.SimpleNamespace(checkpoint_path=None, config_path=None, fp16=cli_args.fp16, gpu=cli_args.gpu)

    print("Loading models...", flush=True)
    engine = RealtimeVCEngine(engine_args)
    print(f"Engine loaded on device: {engine.device}", flush=True)

    # Resolve the host API for the input device up front, same as start_stream()
    # would do internally, so config.sg_hostapi matches what the device name
    # actually resolves to instead of being left blank.
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    input_match = next((d for d in devices if d["name"] == cli_args.input_device and d["max_input_channels"] > 0), None)
    if input_match is None:
        print(f"ERROR: input device not found: {cli_args.input_device!r}", flush=True)
        sys.exit(1)
    output_match = next((d for d in devices if d["name"] == cli_args.output_device and d["max_output_channels"] > 0), None)
    if output_match is None:
        print(f"ERROR: output device not found: {cli_args.output_device!r}", flush=True)
        sys.exit(1)
    hostapi_name = hostapis[input_match["hostapi"]]["name"]

    engine.set_config(
        reference_audio_path=cli_args.reference_audio,
        diffusion_steps=cli_args.diffusion_steps,
        sr_type="sr_model",
        block_time=cli_args.block_time,
        crossfade_time=cli_args.crossfade_time,
        extra_time_ce=cli_args.extra_time_ce,
        extra_time=cli_args.extra_time,
        extra_time_right=cli_args.extra_time_right,
        inference_cfg_rate=cli_args.inference_cfg_rate,
        max_prompt_length=cli_args.max_prompt_length,
        sg_hostapi=hostapi_name,
        sg_input_device=cli_args.input_device,
        sg_output_device=cli_args.output_device,
    )

    import threading
    shutting_down = threading.Event()

    def _handle_signal(signum, frame):
        print(f"Received signal {signum}, stopping stream...", flush=True)
        shutting_down.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    engine.start_stream()
    print("READY", flush=True)

    try:
        while not shutting_down.is_set():
            time.sleep(0.2)
    finally:
        engine.stop_stream()
        print("Stopped.", flush=True)


if __name__ == "__main__":
    main()
