"""Captures a copy of whatever far-end/call audio is actually being played
to the user, for use as the AEC reference signal (see aec.py) -- the signal
the adaptive filter needs in order to know what leaked copy of it to
subtract from the mic.

Two different mechanisms depending on platform, both exposed through this
one function so the rest of the pipeline doesn't need to care which:

- Windows: WASAPI loopback (sounddevice's WasapiSettings(loopback=True), a
  real capability of the WASAPI host API that PortAudio itself exposes, not
  a Vertumnus-specific trick) opens a REAL output device -- e.g. the user's
  actual headphones -- as an input stream that receives a copy of whatever
  is being rendered to it, with no extra setup needed. `device` here is
  that real output device's index.
- macOS/Linux (no WASAPI equivalent via CoreAudio/ALSA in PortAudio):
  requires the user to route the call app's OWN output through a
  loopback-capable virtual device (e.g. BlackHole on macOS) instead of
  directly to their real speakers -- typically via a Multi-Output Device in
  Audio MIDI Setup so they still actually hear it too. Since that virtual
  device already has real input channels (unlike a genuine hardware output
  endpoint), this just opens it as an ordinary input stream -- no loopback
  flag needed or available. `device` here is that virtual device's index
  (the same index whether picked from an input or output device list, since
  devices like BlackHole expose both roles on one PortAudio device entry).
"""
import platform

import sounddevice as sd

_IS_WINDOWS = platform.system() == "Windows"


def open_loopback_stream(device: int, callback) -> tuple[sd.InputStream, int, int]:
    """Opens `device` as a reference-capture INPUT stream (mechanism depends
    on platform -- see module docstring). Returns (stream, samplerate,
    channels); the stream is constructed but not yet .start()ed, matching
    AudioPipeline's other _open_* helpers."""
    device_info = sd.query_devices(device)
    if _IS_WINDOWS:
        # Loopback captures the device's own render format -- unlike the mic
        # path (which always opens channels=1), this can't ask for mono; the
        # WASAPI loopback endpoint only exists at whatever channel count the
        # device actually renders (almost always 2). Caller downmixes.
        channels = max(1, device_info["max_output_channels"])
        extra_settings = sd.WasapiSettings(loopback=True)
    else:
        channels = max(1, device_info["max_input_channels"])
        extra_settings = None
    samplerate = int(round(device_info["default_samplerate"]))
    stream = sd.InputStream(
        device=device, channels=channels, samplerate=samplerate,
        dtype="float32", callback=callback, extra_settings=extra_settings,
    )
    return stream, samplerate, channels
