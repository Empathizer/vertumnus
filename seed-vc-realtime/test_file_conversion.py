"""One-off script: test RealtimeVCEngine on a file instead of a live device,
to verify basic zero-shot conversion works before building any real
integration. Feeds test_audio/my_voice.wav (source) using a WhatsApp
recording as the zero-shot reference (target) -- no training step at all.
"""
import sys
import types

import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf

from realtime_vc_engine import RealtimeVCEngine

args = types.SimpleNamespace(checkpoint_path=None, config_path=None, fp16=False, gpu=0)

print("Loading engine (will auto-download default model from HuggingFace on first run)...")
engine = RealtimeVCEngine(args)
print("Engine loaded on device:", engine.device)

# get_device_channels()/get_device_samplerate() read sd.default.device -- needs
# a real device pair even though we never actually stream through one here.
devices = sd.query_devices()
in_idx = next(i for i, d in enumerate(devices) if d["max_input_channels"] > 0)
out_idx = next(i for i, d in enumerate(devices) if d["max_output_channels"] > 0)
sd.default.device = (in_idx, out_idx)
print(f"Using device pair for sizing only: in={devices[in_idx]['name']} out={devices[out_idx]['name']}")

engine.set_config(
    reference_audio_path="/Users/ali/Downloads/WhatsApp Audio 2026-09-05 at 9.33.52 AM.mp4",
    diffusion_steps=10,
    sr_type="sr_model",
    block_time=0.3,
    crossfade_time=0.05,
    extra_time_ce=2.5,
    extra_time=0.5,
    extra_time_right=0.02,
    inference_cfg_rate=0.7,
    max_prompt_length=3.0,
)
engine._prepare_buffers()
print("Buffers prepared. samplerate:", engine.config.samplerate, "block_frame:", engine.block_frame)

audio, _ = librosa.load(
    "/Users/ali/Desktop/Vertumnus/backend/test_audio/my_voice.wav",
    sr=engine.config.samplerate, mono=True, duration=15,
)
audio = audio.astype(np.float32)

out_chunks = []
bf = engine.block_frame
for i in range(0, len(audio) - bf, bf):
    chunk = audio[i : i + bf]
    out = engine._process_block(chunk)
    out_chunks.append(out)
    print(f"chunk {i // bf}: in_rms={np.sqrt(np.mean(chunk**2)):.4f} out_rms={np.sqrt(np.mean(out**2)):.4f}", flush=True)

out_audio = np.concatenate(out_chunks)
sf.write("/tmp/seedvc_converted_test.wav", out_audio, engine.config.samplerate)
sf.write("/tmp/seedvc_original_test.wav", audio[: len(out_audio)], engine.config.samplerate)
print("DONE - saved /tmp/seedvc_converted_test.wav and /tmp/seedvc_original_test.wav")
