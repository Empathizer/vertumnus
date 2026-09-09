"""
Stage 2: live-adjustable pedalboard effects chain.

Plugin instances are built once and mutated in place when sliders change
(instead of rebuilding the Pedalboard every chunk).

pedalboard's own streaming mode (reset=False) turned out not to work at all
for PitchShift at real-time chunk sizes — confirmed empirically it stayed
completely silent across a full second of continuous input. Each chunk is
instead processed independently with reset=True, given real preceding
audio as look-back context (instead of a cold start), and the boundary
between consecutive chunks' output is smoothed with a short raised-cosine
crossfade — the same overlap-add principle used for RVC's SOLA streaming
in rvc/streaming.py. This costs one crossfade-length of extra output
latency (~10ms by default) but removes the audible click/glitch that a
hard cut between independently-processed chunks otherwise produces.

Note on "Timbre": true formant shifting needs LPC/PSOLA resynthesis, which
is out of scope for a pedalboard filter chain. This is a simple spectral
tilt (a peak filter around the vocal formant region) — a lightweight
tone-shaping control, not real formant resynthesis. Once Stage 3's RVC
model is active, actual timbre change comes from the voice model itself.
"""
import threading
from dataclasses import dataclass

import numpy as np
import pedalboard


@dataclass
class EffectParams:
    pitch_semitones: float = 0.0       # -12..+12
    timbre_db: float = 0.0             # -24..+24, resonant peak (q=3) around 2.5kHz
    softness_hz: float = 20000.0       # cascaded lowpass cutoff (24dB/oct); lower = softer/darker
    sharpness_db: float = 0.0          # -24..+24, high-Q high-shelf, dull <-> sizzly
    volume_db: float = 0.0             # -24..+24
    mix: float = 1.0                   # 0 = fully dry, 1 = fully wet


class MicNoiseGate:
    """Decides how much to attenuate background noise, based on the raw mic
    signal — but does NOT gate what feeds the RVC model's context window.

    Earlier version applied the gate directly to the audio fed into RVC
    conversion. That broke voice quality: RVC's real-time converter needs a
    continuous rolling context window to track pitch/voice characteristics
    smoothly, and zeroing the signal during every natural pause between
    words resets that context — so each word right after a pause started
    "cold" again, and only the tail of a longer continuous utterance (after
    the window re-filled with real audio) sounded right. Confirmed
    empirically: "first words garbled/quiet, last word in correct tune."

    Fix: compute the gate's gain envelope from the raw input (via
    compute_gain), but apply it only to the *final* output (post-conversion,
    post-effects) — see AudioPipeline._worker_loop. RVC always sees
    continuous, ungated audio; background noise still gets suppressed in
    what actually reaches the speaker/virtual mic.

    Custom implementation instead of pedalboard.NoiseGate: confirmed
    empirically that pedalboard's gate has no hysteresis or hold time, so
    background noise hovering anywhere near the threshold makes it flicker
    open/closed dozens of times a second — average energy barely drops, and
    each flicker is an audible click, which sounds like a buzz/rattle
    during "silence" rather than actual quiet. This gate uses a HIGHER
    threshold to open than to close (hysteresis, so borderline noise can't
    make it flicker) plus a minimum hold time after the signal drops before
    it's allowed to close at all, then ramps gain smoothly (no per-sample
    discontinuity) rather than switching instantly.
    """

    def __init__(
        self,
        sample_rate: int,
        threshold_db: float = -40.0,
        hysteresis_db: float = 6.0,
        hold_ms: float = 150.0,
        attack_ms: float = 12.0,
        release_ms: float = 200.0,
    ):
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self.threshold_db = threshold_db
        self._hysteresis_db = hysteresis_db
        self._hold_samples = int(sample_rate * hold_ms / 1000)
        self._attack_ms = attack_ms
        self._release_ms = release_ms

        self._gain = 0.0          # current smoothed gain, 0..1
        self._is_open = False
        self._silence_samples = 0  # consecutive samples spent below the close threshold

    def set_threshold(self, threshold_db: float) -> None:
        with self._lock:
            self.threshold_db = threshold_db

    def compute_gain(self, audio: np.ndarray) -> np.ndarray:
        """Returns a per-sample gain ramp (length == len(audio)) based on
        this chunk's input level. Does not touch the audio itself — apply
        the returned ramp to whatever signal you actually want gated
        (typically the final output, not RVC's input — see class docstring)."""
        n = len(audio)
        with self._lock:
            open_db = self.threshold_db
            close_db = self.threshold_db - self._hysteresis_db

            rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)) + 1e-12)
            level_db = 20.0 * np.log10(rms)

            if level_db > open_db:
                self._is_open = True
                self._silence_samples = 0
            elif level_db < close_db:
                self._silence_samples += n
                if self._silence_samples >= self._hold_samples:
                    self._is_open = False
            # else: in the hysteresis dead-band — hold current open/close state

            target_gain = 1.0 if self._is_open else 0.0
            ramp_ms = self._attack_ms if target_gain > self._gain else self._release_ms
            max_delta = n / (self.sample_rate * ramp_ms / 1000) if ramp_ms > 0 else 1.0

            start_gain = self._gain
            end_gain = start_gain + np.clip(target_gain - start_gain, -max_delta, max_delta)
            gain_ramp = np.linspace(start_gain, end_gain, n, dtype=np.float32)
            self._gain = float(end_gain)

        return gain_ramp

    def process(self, audio: np.ndarray) -> np.ndarray:
        """Convenience: computes and applies the gain in one step. Only use
        this where gating the input itself is actually fine (e.g. DSP-only
        passthrough with no RVC model loaded) — NOT ahead of RVC conversion."""
        return audio * self.compute_gain(audio)


class EffectChain:
    # pedalboard's PitchShift (Rubber Band under the hood) is run with
    # reset=True on every chunk (see process() below — its own reset=False
    # streaming mode produced total silence at real-time chunk sizes,
    # confirmed empirically), so every single call starts the algorithm from
    # a cold state. The `history` lookback given before the "real" audio in
    # each call is Rubber Band's only chance to get past its own onset
    # transient before we start trusting its output — 10ms was nowhere near
    # enough for that to settle, which is a real, audible source of the
    # buzzy/warbly "robotic" texture on top of the pitch-shift-without-
    # formant-correction issue (see CHARACTER_PRESETS-equivalent comment in
    # App.tsx: that part has no DSP fix, only training a real voice model
    # does). Raised well above the old value, but still kept safely under
    # the smallest realistic call size (DEFAULT_BLOCKSIZE=2048 samples is
    # ~43ms at 48kHz) so the crossfade path in process() doesn't degrade to
    # its unfiltered single-shot fallback on every call.
    def __init__(self, sample_rate: int, crossfade_seconds: float = 0.03):
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self.params = EffectParams()

        # Q/gain-range tuned to be clearly audible without tipping into the
        # metallic/resonant character a very high Q peak or shelf produces
        # (a narrower filter concentrates energy unnaturally and reads as
        # synthetic) — moderate Q keeps Timbre/Sharpness sounding like real
        # tone-shaping rather than a ringing effect. Two cascaded
        # LowpassFilters for Softness (LowpassFilter itself has no Q/
        # steepness knob — pedalboard only exposes cutoff — so a single one
        # rolls off too gently to sound like real "muffling"; cascading two
        # doubles the rolloff to 24dB/oct, closer to how a hand-over-the-mic
        # actually sounds).
        self._pitch = pedalboard.PitchShift(semitones=0.0)
        self._timbre = pedalboard.PeakFilter(cutoff_frequency_hz=2500.0, gain_db=0.0, q=1.8)
        self._softness_a = pedalboard.LowpassFilter(cutoff_frequency_hz=self._safe_cutoff(20000.0))
        self._softness_b = pedalboard.LowpassFilter(cutoff_frequency_hz=self._safe_cutoff(20000.0))
        self._sharpness = pedalboard.HighShelfFilter(cutoff_frequency_hz=3500.0, gain_db=0.0, q=1.0)
        self._volume = pedalboard.Gain(gain_db=0.0)
        # Output Volume goes up to +24dB (16x amplitude) and nothing upstream
        # of it (Timbre/Sharpness boosts included) is level-limited, so
        # nothing was stopping the signal from massively exceeding [-1, 1]
        # before reaching the output device — confirmed as the actual cause
        # of harsh crackling/"robotic" noise reported at high Volume/Timbre
        # settings, on top of (not instead of) the inherent pitch-shift
        # artifact. A limiter (not a hard np.clip — that would add its own
        # harsh odd-harmonic distortion) catches this regardless of what the
        # user dials in upstream, ceiling just under full scale so normal
        # playback is untouched.
        self._limiter = pedalboard.Limiter(threshold_db=-1.0, release_ms=80.0)

        self._board = pedalboard.Pedalboard(
            [self._pitch, self._timbre, self._softness_a, self._softness_b, self._sharpness,
             self._volume, self._limiter]
        )

        self._overlap = max(32, int(sample_rate * crossfade_seconds))
        fade_in = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, self._overlap, dtype=np.float32)) ** 2
        self._fade_in = fade_in.astype(np.float32)
        self._fade_out = 1.0 - self._fade_in

        self._history = np.zeros(self._overlap, dtype=np.float32)
        self._pending_tail: np.ndarray | None = None

    def _safe_cutoff(self, hz: float) -> float:
        """Clamps a filter cutoff to safely below this chain's Nyquist
        frequency (sample_rate / 2). A cutoff at or above Nyquist is
        mathematically invalid for a digital filter's coefficient
        calculation -- confirmed empirically as the actual cause of
        Seed-VC's silent-looking output (it's not silence, it's NaN,
        caught by the nan_to_num safety net in AudioPipeline._worker_loop
        and pipeline.py's process_block wrapper): the default Softness
        cutoff (20000Hz) exceeds Nyquist at Seed-VC's 22050Hz sample rate
        (11025Hz), which RVC (40000Hz) and DDSP (44100Hz) never hit since
        their Nyquist is comfortably above 20000Hz. 0.49 leaves a safety
        margin rather than clamping to exactly 0.5x, which can still be
        numerically unstable for some filter implementations.
        """
        return min(hz, self.sample_rate * 0.49)

    def update(self, **kwargs) -> None:
        with self._lock:
            for key, value in kwargs.items():
                if not hasattr(self.params, key):
                    raise ValueError(f"Unknown effect parameter: {key}")
                setattr(self.params, key, value)

            self._pitch.semitones = self.params.pitch_semitones
            self._timbre.gain_db = self.params.timbre_db
            self._softness_a.cutoff_frequency_hz = self._safe_cutoff(self.params.softness_hz)
            self._softness_b.cutoff_frequency_hz = self._safe_cutoff(self.params.softness_hz)
            self._sharpness.gain_db = self.params.sharpness_db
            self._volume.gain_db = self.params.volume_db

    # Confirmed empirically: pedalboard's Pedalboard.__call__ (Rubber Band's
    # PitchShift underneath) silently returns all-zero output when fed a
    # single very large call -- fine at RVC/DDSP's ~0.25-0.5s block sizes,
    # but Seed-VC's real-time-throughput-driven 1.5s blocks (see
    # seedvc_engine's load_voice() comment) hit this every time. Splitting
    # into safe-sized pieces and reusing the crossfade-continuity mechanism
    # below (already designed to stitch separate calls together) fixes this
    # for any block size without changing behavior for normal-sized calls
    # (single iteration, unchanged).
    _MAX_BOARD_CHUNK_SECONDS = 0.5

    def process(self, audio: np.ndarray) -> np.ndarray:
        max_chunk = max(self._overlap + 1, int(self.sample_rate * self._MAX_BOARD_CHUNK_SECONDS))
        if len(audio) <= max_chunk:
            return self._process_chunk(audio)
        return np.concatenate([
            self._process_chunk(audio[i : i + max_chunk]) for i in range(0, len(audio), max_chunk)
        ])

    def _process_chunk(self, audio: np.ndarray) -> np.ndarray:
        n = len(audio)
        overlap = self._overlap
        with self._lock:
            mix = self.params.mix
            if mix <= 0.0:
                return audio

            if n <= overlap:
                # Chunk too short for the crossfade scheme; fall back to a
                # plain reset=True call (may click, but won't crash).
                wet = self._board(audio, self.sample_rate)
                return wet if mix >= 1.0 else audio * (1.0 - mix) + wet * mix

            window = np.concatenate([self._history, audio])
            out = self._board(window, self.sample_rate)  # reset=True (default)
            head = out[:overlap]
            new_part = out[overlap:]

            if self._pending_tail is None:
                wet = np.concatenate([np.zeros(overlap, dtype=np.float32), new_part[: n - overlap]])
            else:
                crossfaded = self._pending_tail * self._fade_out + head * self._fade_in
                wet = np.concatenate([crossfaded, new_part[: n - overlap]])

            self._pending_tail = new_part[-overlap:]
            self._history = audio[-overlap:]

        if mix >= 1.0:
            return wet
        return audio * (1.0 - mix) + wet * mix
