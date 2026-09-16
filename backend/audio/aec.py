"""Acoustic echo cancellation: removes leaked far-end (call) audio from the
near-end mic signal before it reaches the noise gate/voice converter.

Why this exists at all: Vertumnus sits in the mic path and adds real
processing delay before any call app (WhatsApp, Zoom, Discord, ...) ever
sees the converted audio. That delay is large enough to push any acoustic
leak of the call's own remote-party audio (bleeding back into the mic from
speakers/headphones, however faint) outside the call app's own echo
canceller's adaptive window -- so a leak WhatsApp would normally cancel
silently on its own instead reaches the remote party as an audible echo of
their own voice (confirmed in the field: happens even with earbuds, which
would otherwise make an acoustic leak implausible enough to explain the
whole effect by itself). This does that cancellation ourselves, upstream of
conversion, given a reference signal of whatever's actually being played to
the user (see reference_capture.py for how that's captured).

Engine: SpeexDSP's echo canceller (MDF -- Multi-Delay Filter), via the
`speexdsp` Python package (a SWIG wrapper around libspeexdsp; the actual C
library must be present separately -- see backend's setup notes for how it
was built on Windows via vcpkg, since neither is on PyPI as a
prebuilt-everything wheel). This replaces an earlier hand-rolled frequency-
domain block-NLMS implementation, which had two problems serious enough to
warrant swapping the whole algorithm rather than continuing to patch it:

1. That design tied "how much echo-path delay/reverb it can model" directly
   to "how large a chunk must be captured before ANY output can leave" (a
   single analysis block IS both the filter length and the buffering unit).
   Real-time echo cancellation needs to add ~40ms or less to stay
   imperceptible; that design's window was already reduced once to 0.15s
   just to fix a live echo complaint, and still added 3-4x the acceptable
   latency, confirmed reported as noticeably-worse call delay in the field.
2. It produced a real, confirmed-live overshoot bug (12x amplification
   on far-end signal onset after a quiet stretch, from a leaky power
   estimate still being stale/small right when a burst starts) -- a classic
   naive-NLMS failure mode. MDF's whole design point is decoupling frame
   size (kept small, e.g. 10-20ms, for latency) from filter_length (the
   actual echo-tail reach, e.g. a few hundred ms) -- exactly the two
   things the old design conflated -- and it's a mature, widely-deployed
   algorithm (used in real VoIP/embedded products), not something
   hand-rolled and self-verified against one machine's live testing.
"""
import numpy as np

try:
    # speexdsp is a SWIG wrapper around libspeexdsp -- the C library itself
    # isn't a pip-installable wheel and has to be built/present separately
    # (see backend's setup notes for how this was done on Windows via
    # vcpkg). Deferred/optional so importing this module -- and therefore
    # pipeline.py, and therefore the whole backend -- doesn't hard-fail on
    # a machine that hasn't done that native build (e.g. this project's
    # macOS dev machine): AEC just isn't available there until it is,
    # rather than nothing in the app working at all.
    import speexdsp
except ImportError:
    speexdsp = None


class AECNotAvailableError(Exception):
    pass


class SpeexMDFAEC:
    """Wraps one speexdsp.EchoCanceller instance. `frame_size` samples in,
    `frame_size` samples out, per call to process() -- unlike the old
    block-NLMS design, frame_size here is deliberately small (an
    imperceptible-latency processing unit); `filter_length` is the
    separate knob for how much echo-path memory (delay + reverb tail) the
    filter can model, independent of frame_size. Reference and near-end
    frames must already be the same length (== frame_size) and
    time-aligned (same sample rate, no relative offset beyond what the
    adaptive filter itself can absorb)."""

    # Confirmed empirically (ground-truth synthetic test + real device
    # capture): raw speex_echo_cancellation() output alone comes out at a
    # consistent ~1/3 the level of the near-end input, REGARDLESS of
    # far-end level (even with far ~silent, i.e. nothing to cancel) --
    # confirmed to be a plain gain artifact, not a content/correlation
    # problem (speech correlation with the clean original stayed high,
    # 0.89, at this same reduced level). The library's own paired fix for
    # this (speex_preprocess_run() for residual-echo suppression) was
    # tried and made things categorically worse -- it destroyed near-end
    # speech content entirely (correlation ~0) even with denoise/AGC/VAD/
    # dereverb all explicitly disabled, in this library version/build (see
    # echo_canceller.cpp's history). A simple smoothed makeup gain,
    # applied here instead, fixes the actual observed problem (level)
    # without touching the part that was already working well (content).
    _GAIN_SMOOTHING = 0.05  # EMA weight per call; low-pass over ~20 frames
    _MAX_MAKEUP_GAIN = 5.0  # cap so near-silence (tiny denominator) can't runaway-amplify

    def __init__(self, frame_size: int, filter_length: int, sample_rate: int):
        if speexdsp is None:
            raise AECNotAvailableError(
                "Echo cancellation needs the speexdsp package, which needs libspeexdsp "
                "(a native C library, not a pip-installable wheel) built and present on "
                "this machine -- see backend's setup notes for how this was done on Windows."
            )
        self.frame_size = frame_size
        self.filter_length = filter_length
        self.sample_rate = sample_rate
        self._ec = speexdsp.EchoCanceller.create(
            frame_size=frame_size, filter_length=filter_length, sample_rate=sample_rate
        )
        self._near_rms_avg = 0.0
        self._out_rms_avg = 0.0

    def process(self, near: np.ndarray, far: np.ndarray) -> np.ndarray:
        # speexdsp's C API speaks 16-bit PCM bytes, not float32 -- scale
        # into int16 range and clip (audio here should already be within
        # [-1, 1], but a converter/effects-chain bug upstream producing a
        # brief out-of-range sample must not become an int16 wraparound,
        # which would sound far worse than clipping).
        near_i16 = np.clip(near * 32767.0, -32768, 32767).astype(np.int16)
        far_i16 = np.clip(far * 32767.0, -32768, 32767).astype(np.int16)
        out_bytes = self._ec.process(near_i16.tobytes(), far_i16.tobytes())
        out = np.frombuffer(out_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        near_rms = float(np.sqrt(np.mean(near.astype(np.float64) ** 2)))
        out_rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))

        # Makeup gain: smoothed so it tracks the underlying attenuation
        # characteristic rather than chasing per-frame noise, then clamped
        # so it can't blow up during near-silence stretches where both
        # rms's are tiny and their ratio is meaningless.
        a = self._GAIN_SMOOTHING
        self._near_rms_avg = (1 - a) * self._near_rms_avg + a * near_rms
        self._out_rms_avg = (1 - a) * self._out_rms_avg + a * out_rms
        if self._out_rms_avg > 1e-6:
            makeup_gain = min(self._MAX_MAKEUP_GAIN, max(1.0, self._near_rms_avg / self._out_rms_avg))
        else:
            makeup_gain = 1.0
        out = np.clip(out * makeup_gain, -1.0, 1.0).astype(np.float32)
        out_rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))

        # Output sanity check: cheap insurance carried over from the old
        # implementation's hard-won lesson (a confirmed-live 12x
        # amplification overshoot) -- MDF is far more mature/stable than
        # that hand-rolled filter, but a cancellation stage's one hard
        # requirement is still to never make the call WORSE than not
        # running at all. If a block's output is clearly louder than the
        # input itself, that's the filter fighting the signal, not
        # cancelling it; fall back to the uncancelled input rather than
        # emit it.
        if out_rms > 2.5 * near_rms + 1e-3:
            self.reset()
            return near.astype(np.float32)

        return out

    def reset(self) -> None:
        # No explicit reset in speexdsp's exposed API -- a fresh instance
        # is the documented-equivalent way to discard adapted filter state.
        self._ec = speexdsp.EchoCanceller.create(
            frame_size=self.frame_size, filter_length=self.filter_length, sample_rate=self.sample_rate
        )
        self._near_rms_avg = 0.0
        self._out_rms_avg = 0.0


# Deliberately small and decoupled from filter_length (see module
# docstring) -- this is the actual per-call processing unit, and directly
# bounds how much latency AEC adds. 20ms is a standard frame size for
# speex-family processors (small enough to stay well under the ~40ms
# imperceptible-latency budget even after buffering overhead, large enough
# to be a sane FFT/filter unit).
_FRAME_SECONDS = 0.02

# How much echo-path memory (leak delay + room/device reverb tail) the
# filter can model -- unlike the old design, this does NOT add latency by
# itself; it only costs more CPU per frame. 300ms comfortably covers a
# direct acoustic leak plus a reasonable amount of reverb, well above what
# a normal room/earbuds/speaker leak path actually needs.
_FILTER_SECONDS = 0.3


class EchoCanceller:
    """Wraps SpeexMDFAEC with its own internal buffering so callers can push
    near-end/far-end audio in whatever chunk sizes they already have
    (matching AudioPipeline's existing push-now/pop-when-ready patterns --
    see OutputResampleBuffer) instead of needing to pre-align both streams
    into the AEC's own fixed frame size themselves.

    process() always returns exactly len(near) samples immediately -- this
    sits in AudioPipeline's real-time worker loop, which cannot block or
    skip a cycle waiting for a future frame to fill. For roughly the first
    frame_seconds of audio (before the very first AEC frame has been
    processed), it passes near-end audio through UNCHANGED rather than
    stalling -- a one-time startup ramp-up of ~20ms, not a per-call
    stutter; every call after that returns genuinely echo-cancelled audio.
    """

    def __init__(self, sample_rate: int, frame_seconds: float = _FRAME_SECONDS,
                 filter_seconds: float = _FILTER_SECONDS):
        self.block_size = max(1, round(sample_rate * frame_seconds))
        filter_length = max(self.block_size, round(sample_rate * filter_seconds))
        self._aec = SpeexMDFAEC(self.block_size, filter_length, sample_rate)
        self._near_buf = np.zeros(0, dtype=np.float32)
        self._far_buf = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        # Mirrors near-end audio until the first AEC frame resolves, purely
        # as a same-length startup passthrough -- capped at 2 frames since
        # it's never needed again once _out_buf production catches up.
        self._raw_fallback_buf = np.zeros(0, dtype=np.float32)

    def process(self, near: np.ndarray, far: np.ndarray) -> tuple[np.ndarray, bool]:
        """far should be however much reference audio arrived over the same
        wall-clock span as `near` -- exact per-call length need not match
        near's, only the running rate over time (both buffered
        independently, consumed together in lockstep block_size chunks).
        Returns (audio, is_cancelled) -- is_cancelled is False only during
        the brief startup ramp-up described in the class docstring."""
        near = near.astype(np.float32)
        self._near_buf = np.concatenate([self._near_buf, near])
        self._far_buf = np.concatenate([self._far_buf, far.astype(np.float32)])
        self._raw_fallback_buf = np.concatenate([self._raw_fallback_buf, near])
        cap = self.block_size * 2
        if len(self._raw_fallback_buf) > cap:
            self._raw_fallback_buf = self._raw_fallback_buf[-cap:]

        n = self.block_size
        while len(self._near_buf) >= n and len(self._far_buf) >= n:
            near_block = self._near_buf[:n]
            far_block = self._far_buf[:n]
            self._near_buf = self._near_buf[n:]
            self._far_buf = self._far_buf[n:]
            cleaned = self._aec.process(near_block, far_block)
            self._out_buf = np.concatenate([self._out_buf, cleaned])

        want = len(near)
        if len(self._out_buf) >= want:
            out = self._out_buf[:want]
            self._out_buf = self._out_buf[want:]
            if len(self._raw_fallback_buf) >= want:
                self._raw_fallback_buf = self._raw_fallback_buf[want:]
            return out, True
        if len(self._raw_fallback_buf) >= want:
            out = self._raw_fallback_buf[:want]
            self._raw_fallback_buf = self._raw_fallback_buf[want:]
            return out, False
        return near, False

    def reset(self) -> None:
        self._aec.reset()
        self._near_buf = np.zeros(0, dtype=np.float32)
        self._far_buf = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._raw_fallback_buf = np.zeros(0, dtype=np.float32)
