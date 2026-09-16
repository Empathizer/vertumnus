"""Captures a copy of whatever far-end/call audio is actually being played
to the user, for use as the AEC reference signal (see aec.py) -- the signal
the adaptive filter needs in order to know what leaked copy of it to
subtract from the mic.

Two different mechanisms depending on platform, both exposed through this
one function so the rest of the pipeline doesn't need to care which:

- Windows: WASAPI loopback via PyAudioWPatch (a maintained PyAudio fork
  built specifically for this -- plain sounddevice/PortAudio has NO WASAPI
  loopback support at all: `sd.WasapiSettings` only ever accepted
  exclusive/auto_convert/explicit_sample_format, confirmed against the
  actual installed sounddevice==0.5.6, the latest release on PyPI, and
  against its full source with no "loopback" anywhere. An earlier version
  of this module assumed `WasapiSettings(loopback=True)` was real; it
  isn't, and would have raised `TypeError` on the very first real Windows
  run.  PyAudioWPatch instead enumerates a separate virtual "[Loopback]"
  input device for every real WASAPI render endpoint, under its own
  independent device indexing -- unrelated to PortAudio/sounddevice's
  indices, so `device` here (a sounddevice output-device index, same as
  everywhere else in this codebase) has to be resolved to the matching
  PyAudioWPatch loopback device BY NAME, not by index. `_PyAudioLoopbackStream`
  below adapts PyAudioWPatch's stream (start_stream/stop_stream/close, raw
  bytes in its callback) to the same .start()/.stop()/.close() +
  callback(indata, frames, time_info, status)-with-a-float32-ndarray
  interface a plain sounddevice Stream exposes, so the rest of
  AudioPipeline (_start_stream_with_retry, disable_aec()) doesn't need to
  know which platform mechanism is actually underneath.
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

from audio import devices as devices_module

_IS_WINDOWS = platform.system() == "Windows"

if _IS_WINDOWS:
    import numpy as np
    import pyaudiowpatch as pyaudio


def _find_loopback_info(pa: "pyaudio.PyAudio", target_name: str) -> dict:
    """Matches a sounddevice output-device name to PyAudioWPatch's own
    independently-indexed loopback device list. Exact "<name> [Loopback]"
    first (the normal case), then substring, then shared distinctive
    tokens (same fallback devices.py's find_alternate_input_devices uses
    for cross-host-API name drift) -- in case PyAudioWPatch's underlying
    PyAudio device enumeration ever names something slightly differently
    than sounddevice's PortAudio build does for the same physical device.

    The token fallback picks the candidate with the MOST overlapping
    tokens, not just the first with any overlap at all -- confirmed as a
    real bug in the field: "Headphones (Realtek HD Audio 2nd output)"
    (WDM-KS's name for a device) shares its "realtek" token with EVERY
    other Realtek output on the machine, and picking the first such match
    resolved to the wrong physical device ("Realtek Digital Output",
    completely unrelated hardware) purely because it happened to enumerate
    earlier -- silently capturing loopback from a device playing nothing.
    Scoring by overlap count picks "Realtek HD Audio 2nd output" correctly
    since it additionally shares "2nd" with the target."""
    candidates = list(pa.get_loopback_device_info_generator())
    exact = f"{target_name} [Loopback]"
    for d in candidates:
        if d["name"] == exact:
            return d
    for d in candidates:
        if target_name in d["name"]:
            return d
    target_tokens = devices_module._significant_tokens(target_name)
    if target_tokens:
        best, best_overlap = None, 0
        for d in candidates:
            overlap = len(target_tokens & devices_module._significant_tokens(d["name"]))
            if overlap > best_overlap:
                best, best_overlap = d, overlap
        if best is not None:
            return best
    raise RuntimeError(
        f"No WASAPI loopback device found matching output device {target_name!r}. "
        f"Available loopback devices: {[d['name'] for d in candidates]}"
    )


class _PyAudioLoopbackStream:
    """Adapts a PyAudioWPatch loopback stream to the same .start()/.stop()/
    .close() + sounddevice-style callback(indata, frames, time_info, status)
    interface AudioPipeline already calls on a real sounddevice Stream --
    see this module's docstring for why the two libraries can't just be
    used interchangeably here."""

    def __init__(self, device_name: str, callback):
        self._pa = pyaudio.PyAudio()
        try:
            info = _find_loopback_info(self._pa, device_name)
        except Exception:
            self._pa.terminate()
            raise
        self.samplerate = int(round(info["defaultSampleRate"]))
        self.channels = max(1, int(info["maxInputChannels"]))
        self._callback = callback
        try:
            self._stream = self._pa.open(
                format=pyaudio.paFloat32,
                channels=self.channels,
                rate=self.samplerate,
                input=True,
                input_device_index=info["index"],
                start=False,
                stream_callback=self._on_data,
            )
        except Exception:
            self._pa.terminate()
            raise

    def _on_data(self, in_data, frame_count, time_info, status):
        indata = np.frombuffer(in_data, dtype=np.float32).reshape(-1, self.channels)
        self._callback(indata, frame_count, time_info, status)
        return (None, pyaudio.paContinue)

    def start(self) -> None:
        # AudioPipeline._start_stream_with_retry retries specifically on
        # sd.PortAudioError -- translate PyAudio's own exception so that
        # retry-with-backoff logic works the same regardless of which
        # platform mechanism is actually underneath.
        try:
            self._stream.start_stream()
        except Exception as e:
            raise sd.PortAudioError(str(e)) from e

    def stop(self) -> None:
        if self._stream.is_active():
            self._stream.stop_stream()

    def close(self) -> None:
        self._stream.close()
        self._pa.terminate()


def open_loopback_stream(device: int, callback) -> tuple[object, int, int]:
    """Opens `device` (a sounddevice/PortAudio output-device index, same as
    everywhere else in this codebase -- e.g. what the frontend's device
    dropdown sends) as a reference-capture INPUT stream (mechanism depends
    on platform -- see module docstring). Returns (stream, samplerate,
    channels); the stream is constructed but not yet .start()ed, matching
    AudioPipeline's other _open_* helpers."""
    device_info = sd.query_devices(device)
    if _IS_WINDOWS:
        stream = _PyAudioLoopbackStream(device_info["name"], callback)
        return stream, stream.samplerate, stream.channels
    channels = max(1, device_info["max_input_channels"])
    samplerate = int(round(device_info["default_samplerate"]))
    stream = sd.InputStream(
        device=device, channels=channels, samplerate=samplerate,
        dtype="float32", callback=callback,
    )
    return stream, samplerate, channels
