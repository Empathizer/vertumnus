"""One-off test: drive vertumnus_ipc_server.py as a subprocess over its
stdin/stdout protocol, same way backend/seedvc_engine/ will, to verify the
wire protocol works before wiring it into the real app.
"""
import json
import os
import re
import subprocess
import sys

import librosa
import numpy as np
import soundfile as sf

env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1"}
proc = subprocess.Popen(
    [
        "venv/bin/python", "vertumnus_ipc_server.py",
        "--reference-audio", "/Users/ali/Downloads/WhatsApp Audio 2026-09-05 at 9.33.52 AM.mp4",
    ],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    env=env,
)

samplerate = None
block_frame = None
while True:
    line = proc.stderr.readline().decode(errors="replace")
    if not line:
        print("Process died before handshake. stderr ended.")
        sys.exit(1)
    print("[server]", line.rstrip())
    m = re.search(r"HANDSHAKE (\{.*\})", line)
    if m:
        handshake = json.loads(m.group(1))
        samplerate = handshake["samplerate"]
        block_frame = handshake["block_frame"]
        break

print(f"Handshake OK: samplerate={samplerate} block_frame={block_frame}")

audio, _ = librosa.load(
    "/Users/ali/Desktop/Vertumnus/backend/test_audio/my_voice.wav",
    sr=samplerate, mono=True, duration=15,
)
audio = audio.astype(np.float32)

import threading

def drain_stderr():
    for line in proc.stderr:
        print("[server]", line.decode(errors="replace").rstrip())

threading.Thread(target=drain_stderr, daemon=True).start()

out_chunks = []
bf = block_frame
for i in range(0, len(audio) - bf, bf):
    chunk = audio[i : i + bf]
    proc.stdin.write(chunk.astype("<f4").tobytes())
    proc.stdin.flush()
    raw = proc.stdout.read(bf * 4)
    if len(raw) < bf * 4:
        print(f"Short read at chunk {i // bf}, got {len(raw)} bytes")
        break
    out = np.frombuffer(raw, dtype="<f4")
    out_chunks.append(out)
    print(f"chunk {i // bf}: in_rms={np.sqrt(np.mean(chunk**2)):.4f} out_rms={np.sqrt(np.mean(out**2)):.4f}", flush=True)

proc.stdin.close()
proc.wait(timeout=10)

out_audio = np.concatenate(out_chunks)
sf.write("/tmp/seedvc_ipc_converted.wav", out_audio, samplerate)
print("DONE - saved /tmp/seedvc_ipc_converted.wav")
