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

Algorithm: overlap-save, gradient-constrained block NLMS in the frequency
domain (a.k.a. FDAF/FLMS) -- the standard efficient way to run an adaptive
filter long enough to cover a realistic leak-path delay plus room/device
reverberation tail (can be hundreds of ms, i.e. thousands of taps at audio
sample rates) in real time; a naive per-sample time-domain LMS loop over
that many taps could not keep up in Python. One call to process() handles
exactly one block; the adaptive filter's length equals the block size, so
whatever block size the caller chooses IS the maximum leak-path delay this
can model -- see EchoCanceller below for why callers should NOT just reuse
whatever block size their voice-conversion engine happens to use.
"""
import numpy as np


class FrequencyDomainAEC:
    """Single-partition overlap-save block NLMS. `block_size` samples in,
    `block_size` samples out, per call to process(); reference and near-end
    blocks must already be the same length and time-aligned (same sample
    rate, no relative offset beyond what the adaptive filter itself can
    absorb)."""

    # Empirically verified via synthetic-echo testing (see aec_selftest.py):
    # step=0.5 (a seemingly reasonable NLMS value) reliably diverges here --
    # traced to the power estimate starting at zero and taking ~50 blocks to
    # "warm up" through the leaky average below, so the earliest updates
    # divide by a badly underestimated power and overshoot massively before
    # the average catches up. step=0.1 stayed stable and converged well
    # below the raw echo floor across every tested step (0.5/0.2/0.05/0.01).
    def __init__(self, block_size: int, step: float = 0.1, reg: float = 1e-6, leak: float = 0.98,
                 weight_decay: float = 0.9999, max_weight_norm: float = 1e6):
        self.n = block_size
        self.step = step
        self.reg = reg
        self.leak = leak
        self.weight_decay = weight_decay
        self.max_weight_norm = max_weight_norm
        self._w_freq = np.zeros(block_size + 1, dtype=np.complex128)
        self._far_prev = np.zeros(block_size, dtype=np.float64)
        self._power = np.zeros(block_size + 1, dtype=np.float64)
        self._power_initialized = False

    def process(self, near: np.ndarray, far: np.ndarray) -> np.ndarray:
        n = self.n
        far_hist = np.concatenate([self._far_prev, far.astype(np.float64)])
        self._far_prev = far.astype(np.float64)

        X = np.fft.rfft(far_hist, 2 * n)
        y_hat = np.fft.irfft(X * self._w_freq, 2 * n)[n:]
        e = near.astype(np.float64) - y_hat

        # Gradient-constrained NLMS update (Haykin-style block-frequency-
        # domain LMS): padding the error with N leading zeros before its FFT,
        # and zeroing the back half of the resulting time-domain gradient
        # before converting it back, keeps the update mathematically
        # equivalent to a proper N-tap linear (not circular) convolution
        # filter -- skipping this constraint is a common AEC bug that lets
        # the filter chase circular-convolution wraparound artifacts instead
        # of the actual echo path.
        e_padded = np.concatenate([np.zeros(n), e])
        E = np.fft.rfft(e_padded, 2 * n)
        power = np.abs(X) ** 2
        if not self._power_initialized:
            # Seed with the first block's actual power instead of leaking up
            # from zero -- see the step/divergence note above.
            self._power = power.copy()
            self._power_initialized = True
        else:
            self._power = self.leak * self._power + (1 - self.leak) * power
        grad_freq = np.conj(X) * E / (self._power + self.reg)
        grad_time = np.fft.irfft(grad_freq, 2 * n)
        grad_time[n:] = 0.0
        grad_freq_constrained = np.fft.rfft(grad_time, 2 * n)
        # weight_decay: a small leak on the filter itself (standard "leaky
        # NLMS" practice) so any transient overshoot decays back down
        # instead of accumulating indefinitely under real, non-stationary
        # audio (silence, clipping, near-zero-variance stretches) that a
        # clean synthetic test signal doesn't exercise.
        self._w_freq = self.weight_decay * self._w_freq + self.step * grad_freq_constrained

        # Divergence safety net: a live audio path can't just emit whatever
        # a runaway filter produces indefinitely -- if it ever blows up
        # anyway (e.g. a genuinely pathological reference signal), reset to
        # a known-good silent filter and let it re-adapt from scratch rather
        # than feeding growing garbage into the call.
        w_norm = np.linalg.norm(self._w_freq)
        if not np.isfinite(w_norm) or w_norm > self.max_weight_norm:
            self.reset()
            return near.astype(np.float32)

        return e.astype(np.float32)

    def reset(self) -> None:
        self._w_freq[:] = 0.0
        self._far_prev[:] = 0.0
        self._power[:] = 0.0
        self._power_initialized = False


# Vertumnus's own engines pick their processing block size for conversion-
# quality/throughput reasons (RVC: ~0.25s: Seed-VC: 0.15-1.5s depending on
# hardware) -- none of that has anything to do with how long a leak path's
# delay + reverb tail actually is, and reusing whatever block size happens
# to be active would make the AEC's reach change engine-to-engine for no
# acoustic reason. Runs its own fixed-length analysis window instead,
# buffering whatever chunk sizes the caller happens to push.
_AEC_WINDOW_SECONDS = 0.35


class EchoCanceller:
    """Wraps FrequencyDomainAEC with its own internal buffering so callers
    can push near-end/far-end audio in whatever chunk sizes they already
    have (matching AudioPipeline's existing push-now/pop-when-ready patterns
    -- see OutputResampleBuffer) instead of needing to pre-align both
    streams into the AEC's own fixed analysis window themselves.

    process() always returns exactly len(near) samples immediately -- this
    sits in AudioPipeline's real-time worker loop, which cannot block or
    skip a cycle waiting for a future analysis window to fill. For roughly
    the first `window_seconds` of audio (before the very first AEC block has
    been processed), it passes near-end audio through UNCHANGED rather than
    stalling -- a one-time startup ramp-up with no cancellation yet, not a
    per-call stutter; every call after that returns genuinely echo-cancelled
    audio.
    """

    def __init__(self, sample_rate: int, window_seconds: float = _AEC_WINDOW_SECONDS, **aec_kwargs):
        self.block_size = max(1, round(sample_rate * window_seconds))
        self._aec = FrequencyDomainAEC(self.block_size, **aec_kwargs)
        self._near_buf = np.zeros(0, dtype=np.float32)
        self._far_buf = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        # Mirrors near-end audio until the first AEC block resolves, purely
        # as a same-length startup passthrough -- capped at 2 windows since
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
