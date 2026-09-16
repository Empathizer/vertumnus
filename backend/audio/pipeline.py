"""
Stage 3: the real audio engine used by the app.

Architecture (per the hard constraint that the audio callback must never
block on ML inference):

  mic --[InputStream callback: just copies into a queue]--> in_queue
                                                                 |
                                                    worker thread (this file)
                                                    RVC conversion (if a voice
                                                    is loaded) -> DSP chain
                                                                 |
                                                              out_queue(s)
                                                                 |
  virtual mic <--[OutputStream callback: just pops the queue]--+--> monitor
"""
import logging
import queue
import threading
import time
from dataclasses import dataclass

import librosa
import numpy as np
import sounddevice as sd
import torch

from audio import devices as devices_module
from audio.aec import AECNotAvailableError, EchoCanceller
from audio.dsp_chain import EffectChain, MicNoiseGate
from audio import reference_capture
from audio import system_default_mic
from rvc.engine import HubertNotFoundError, RVCVoice
from rvc.loader import ModelLoadError
from rvc.streaming import RealtimeConverter
from seedvc_engine.engine import (
    SeedVCEngineError,
    SeedVCNotFoundError,
    SeedVCRealtimeConverter,
    build_combined_reference,
)

logger = logging.getLogger(__name__)

QUEUE_MAXSIZE = 16
DEFAULT_SAMPLE_RATE = 48000
# Used only when no voice model is loaded yet (RVC's own block_time governs
# block size once a voice is active). 480 (10ms) is too tight a deadline for
# Python-level per-chunk processing under normal OS scheduling and caused
# real underruns; 2048 (~43ms) is still low-latency but far more robust.
DEFAULT_BLOCKSIZE = 2048

VIRTUAL_MIC_NAME_HINTS = ("CABLE Input", "VB-Audio", "BlackHole")


class OutputResampleBuffer:
    """Feeds a fixed-blocksize OutputStream callback from audio produced at a
    different sample rate than the device actually runs at.

    Some virtual devices (BlackHole in particular) don't do real-time sample
    rate conversion like real hardware does — they run at one fixed nominal
    rate (set via Audio MIDI Setup), and playing audio generated at a
    different rate through them plays back at the wrong speed/pitch
    (confirmed empirically: a 40kHz-generated stream through BlackHole
    pinned to 44100Hz played back audibly faster). Resampling explicitly to
    the device's actual rate here fixes that regardless of what nominal
    rate the device happens to be configured for.

    Pushed chunks (variable length after resampling) accumulate in a FIFO
    buffer; the output callback pops exactly the fixed frame count it needs
    per call, since PortAudio callbacks require a constant blocksize.
    """

    def __init__(self, in_sr: int, out_sr: int, max_buffer_seconds: float = 1.0):
        self.in_sr = in_sr
        self.out_sr = out_sr
        self._needs_resample = in_sr != out_sr
        self._max_buffer_samples = int(out_sr * max_buffer_seconds)
        self._buffer = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()

    def push(self, chunk: np.ndarray) -> None:
        if self._needs_resample:
            chunk = librosa.resample(chunk, orig_sr=self.in_sr, target_sr=self.out_sr).astype(np.float32)
        with self._lock:
            self._buffer = np.concatenate([self._buffer, chunk])
            if len(self._buffer) > self._max_buffer_samples:
                # Device consuming slower than we're producing — drop the
                # oldest excess rather than let latency grow unbounded.
                self._buffer = self._buffer[-self._max_buffer_samples :]

    def pop(self, n: int) -> tuple[np.ndarray, bool]:
        """Returns (chunk_of_length_n, had_enough_data)."""
        with self._lock:
            if len(self._buffer) >= n:
                out = self._buffer[:n]
                self._buffer = self._buffer[n:]
                return out, True
            out = np.zeros(n, dtype=np.float32)
            out[: len(self._buffer)] = self._buffer
            self._buffer = np.zeros(0, dtype=np.float32)
            return out, False


class PipelineError(Exception):
    """kind is one of: model_not_found, device_not_found, cuda_unavailable,
    cuda_kernel_mismatch, virtual_mic_not_installed, unknown."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


def check_cuda_device(device: torch.device) -> None:
    if device.type != "cuda":
        return
    if not torch.cuda.is_available():
        raise PipelineError(
            "cuda_unavailable",
            "CUDA is not available to PyTorch. Confirm you installed the cu128 "
            "wheel (never plain 'pip install torch') and that your NVIDIA driver "
            "is current (580.82+). See check_gpu.py.",
        )
    try:
        a = torch.randn(256, 256, device=device)
        b = torch.randn(256, 256, device=device)
        (a @ b).sum().item()
    except RuntimeError as e:
        raise PipelineError(
            "cuda_kernel_mismatch",
            f"CUDA matmul failed on {device}: {e}\n"
            "This is the sm_120 kernel mismatch (RTX 5060 Ti/Blackwell). Switch to "
            "the nightly cu128 torch line — see setup.bat.",
        ) from e


def find_virtual_mic_device() -> int | None:
    for idx, d in enumerate(sd.query_devices()):
        if d["max_output_channels"] <= 0:
            continue
        if any(hint.lower() in d["name"].lower() for hint in VIRTUAL_MIC_NAME_HINTS):
            return idx
    return None


@dataclass
class LatencyStats:
    model_ms: float = 0.0
    total_ms: float = 0.0


class AudioPipeline:
    def __init__(self, torch_device: torch.device):
        self.torch_device = torch_device
        self.effect_chain: EffectChain | None = None
        self.mic_gate: MicNoiseGate | None = None
        self.voice: RVCVoice | None = None
        self.converter: RealtimeConverter | SeedVCRealtimeConverter | None = None
        self.latency = LatencyStats()
        self.underrun_count = 0
        self.muted = False

        self._in_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=QUEUE_MAXSIZE)
        self._out_resampler: OutputResampleBuffer | None = None
        self._monitor_resampler: OutputResampleBuffer | None = None

        self._input_stream: sd.InputStream | None = None
        self._output_stream: sd.OutputStream | None = None
        self._monitor_stream: sd.OutputStream | None = None
        self._worker_thread: threading.Thread | None = None
        self._running = threading.Event()

        self._file_feeder_thread: threading.Thread | None = None
        self.on_file_finished = None  # optional callback, set by the server layer
        self.on_converter_error = None  # optional callback, set by the server layer
        self.using_file_input = False

        # Echo cancellation (see audio/aec.py + audio/reference_capture.py):
        # removes leaked far-end (call) audio from the mic before it reaches
        # the noise gate/converter -- Vertumnus's own added conversion delay
        # is enough to break a call app's built-in echo canceller, so a leak
        # small enough that the call app would normally cancel silently on
        # its own instead reaches the remote party audibly. Off by default;
        # requires a Windows WASAPI loopback-capable reference device.
        self.aec_enabled = False
        self.aec_reference_device: int | None = None
        self._aec: EchoCanceller | None = None
        self._reference_stream: sd.InputStream | None = None
        self._reference_resampler: OutputResampleBuffer | None = None
        # Raw (native-samplerate, not-yet-resampled) reference audio queued
        # by the audio callback -- mirrors _in_queue/_input_callback's own
        # split exactly, and for the same reason: OutputResampleBuffer.push()
        # calls librosa.resample(), which crashes (confirmed: SIGBUS) when
        # called from inside a real-time CoreAudio callback thread -- it must
        # only ever run on the worker thread, same as the mic path already
        # does. The callback itself must stay allocation/computation-light.
        self._reference_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=QUEUE_MAXSIZE)

    @property
    def is_running(self) -> bool:
        """Public accessor for the server layer -- e.g. to gate whether a
        PortAudio device rescan is safe to do right now (see
        devices.rescan) without reaching into the private _running Event
        directly."""
        return self._running.is_set()

    def _resolve_device_index(self, device: int, expected_name: str | None, want_input: bool) -> int:
        """PortAudio device indices have been observed to shift between when
        the frontend fetched its device list and when Start is actually
        clicked — confirmed on a machine where Bluetooth/virtual-audio
        devices cycling caused the whole enumeration to renumber, so an
        index that was correct moments earlier pointed at a totally
        different (or nonexistent) device by the time it was used, failing
        with a bare "Invalid device" error that gave no hint why. If the
        device currently at `device` doesn't have the name the frontend
        last saw there, re-resolve to whichever device CURRENTLY has that
        exact name instead of blindly trusting the stale index. A no-op
        (returns `device` unchanged) when expected_name isn't provided, or
        already matches, or no current device has that name."""
        if expected_name is None:
            return device
        try:
            current_name = sd.query_devices(device)["name"]
        except Exception:
            current_name = None
        if current_name == expected_name:
            return device
        candidates = (
            devices_module.list_input_devices() if want_input else devices_module.list_output_devices()
        )
        match = next((d for d in candidates if d.name == expected_name), None)
        if match is not None:
            logger.warning(
                "Device index %d no longer matches expected name %r (now %r) — re-resolved to index %d",
                device, expected_name, current_name, match.index,
            )
            return match.index
        return device

    def _try_open_input(
        self, device: int, processing_samplerate: int, processing_blocksize: int
    ) -> tuple[sd.InputStream, int]:
        """Single-attempt version of _open_resampled_input: opens one
        specific device index at ITS OWN native sample rate (queried live,
        not assumed) instead of forcing processing_samplerate on it — some
        devices flatly refuse anything else (confirmed empirically:
        Bluetooth Hands-Free Profile mics only support their own low native
        rate, never this app's 48kHz processing rate). Raises sd.PortAudioError
        on failure (caller decides whether to retry with a different device or
        give up); returns the opened stream alongside the device's actual
        rate so the caller can resample captured audio up to
        processing_samplerate later (done on the worker thread in
        _worker_loop, not here in the callback — the real-time audio
        callback must stay allocation/computation-light, same reasoning as
        OutputResampleBuffer resampling on push() rather than in its own
        callback's pop())."""
        device_info = sd.query_devices(device)
        device_samplerate = int(round(device_info["default_samplerate"]))
        device_blocksize = max(
            1, round(processing_blocksize * device_samplerate / processing_samplerate)
        )
        stream = sd.InputStream(
            device=device, channels=1, samplerate=device_samplerate,
            blocksize=device_blocksize, dtype="float32", callback=self._input_callback,
        )
        return stream, device_samplerate

    def _open_resampled_input(
        self, device: int, processing_samplerate: int, processing_blocksize: int,
        expected_name: str | None = None,
    ) -> tuple[sd.InputStream, int]:
        """Tries to open `device`, and if that specific device index fails,
        automatically retries with other input devices that look like the
        same physical microphone under a different Windows audio API (see
        devices.find_alternate_input_devices) before giving up. Confirmed
        necessary in practice: Windows sometimes exposes one physical mic
        exclusively via a WDM-KS entry that PortAudio's blocking/callback
        streaming mode can never open ("Blocking API not supported yet"),
        alongside a working DirectSound/WASAPI/MME entry under a genuinely
        different display name for the SAME hardware — a user picking the
        broken one from the dropdown shouldn't have to know that or hunt for
        the working name themselves. `expected_name`, if given, first
        re-resolves a possibly-stale index (see _resolve_device_index)."""
        device = self._resolve_device_index(device, expected_name, want_input=True)
        try:
            device_info = sd.query_devices(device)
        except Exception as e:
            raise PipelineError("device_not_found", f"Failed to query audio device: {e}") from e

        try:
            return self._try_open_input(device, processing_samplerate, processing_blocksize)
        except sd.PortAudioError as first_error:
            reference = devices_module.DeviceInfo(
                index=device,
                name=device_info["name"],
                max_input_channels=device_info["max_input_channels"],
                max_output_channels=device_info["max_output_channels"],
                default_samplerate=device_info["default_samplerate"],
                host_api=sd.query_hostapis(device_info["hostapi"])["name"],
            )
            alternates = devices_module.find_alternate_input_devices(reference, exclude_index=device)
            logger.warning(
                "Failed to open input device %r (%s) — trying %d alternate(s) that look like "
                "the same microphone under a different Windows audio API",
                reference.name, first_error, len(alternates),
            )
            for alt in alternates:
                try:
                    stream, alt_samplerate = self._try_open_input(
                        alt.index, processing_samplerate, processing_blocksize
                    )
                    logger.info(
                        "Recovered: opened %r (%s) instead of the originally selected %r (%s)",
                        alt.name, alt.host_api, reference.name, reference.host_api,
                    )
                    return stream, alt_samplerate
                except sd.PortAudioError as alt_error:
                    logger.warning("Alternate %r (%s) also failed: %s", alt.name, alt.host_api, alt_error)
                    continue
            raise PipelineError(
                "device_not_found", f"Failed to open audio device: {first_error}"
            ) from first_error

    def _open_resampled_output(
        self, device: int, processing_samplerate: int, processing_blocksize: int,
        expected_name: str | None = None,
    ) -> tuple[sd.OutputStream, OutputResampleBuffer]:
        """Opens an OutputStream at the device's own actual sample rate
        (queried live, not assumed) and returns it paired with a resample
        buffer that converts from our internal processing rate to whatever
        that turns out to be — see OutputResampleBuffer for why this can't
        just be "open at the processing rate and trust the OS to convert."
        `expected_name`, if given, first re-resolves a possibly-stale index
        (see _resolve_device_index)."""
        device = self._resolve_device_index(device, expected_name, want_input=False)
        try:
            device_info = sd.query_devices(device)
        except Exception as e:
            raise PipelineError("device_not_found", f"Failed to query audio device: {e}") from e
        device_samplerate = int(round(device_info["default_samplerate"]))
        device_blocksize = max(
            1, round(processing_blocksize * device_samplerate / processing_samplerate)
        )
        resampler = OutputResampleBuffer(in_sr=processing_samplerate, out_sr=device_samplerate)
        try:
            stream = sd.OutputStream(
                device=device, channels=1, samplerate=device_samplerate,
                blocksize=device_blocksize, dtype="float32",
                callback=self._make_output_callback(resampler),
            )
        except sd.PortAudioError as e:
            raise PipelineError("device_not_found", f"Failed to open audio device: {e}") from e
        return stream, resampler

    # A device just released by a previous stream's close() isn't always
    # immediately reusable -- confirmed empirically on Windows/DirectSound:
    # a Stop immediately followed by Start on the same CABLE device can hit
    # "Unanticipated host error [PaErrorCode -9999]: 'DirectSound error'"
    # even though the device is genuinely free a couple hundred ms later.
    # Short retry-with-backoff absorbs that race instead of surfacing it as
    # a hard failure on every quick Stop -> Start.
    _STREAM_START_RETRY_DELAYS_S = (0.0, 0.15, 0.3, 0.6)

    def _start_stream_with_retry(self, stream: sd.Stream, label: str) -> None:
        last_error: sd.PortAudioError | None = None
        for attempt, delay in enumerate(self._STREAM_START_RETRY_DELAYS_S):
            if delay:
                time.sleep(delay)
            try:
                stream.start()
                return
            except sd.PortAudioError as e:
                last_error = e
                logger.warning("Starting %s stream failed (attempt %d/%d): %s",
                                label, attempt + 1, len(self._STREAM_START_RETRY_DELAYS_S), e)
        raise PipelineError(
            "device_not_found",
            f"Failed to start {label} audio stream after retries: {last_error}. "
            f"Another application may have exclusive control of this device -- close "
            f"other apps using it, or in Windows Sound settings > this device's "
            f"Properties > Advanced tab, uncheck 'Allow applications to take "
            f"exclusive control of this device'.",
        ) from last_error

    # -- model lifecycle ----------------------------------------------------

    def load_voice(
        self,
        pth_path: str | list[str],
        engine: str = "rvc",
        index_path: str | None = None,
        index_rate: float = 0.75,
        f0_up_key: int = 0,
        f0_method: str = "harvest",
        block_time: float | None = None,
        crossfade_time: float | None = None,
        extra_time: float | None = None,
        infer_step: int | None = None,
        inference_cfg_rate: float | None = None,
    ) -> None:
        # seedvc's subprocess manages its own device internally (see
        # seedvc_engine/engine.py) -- this backend process's torch_device is
        # irrelevant to it, so skip the check that exists for RVC running
        # in-process on self.torch_device.
        if engine != "seedvc":
            check_cuda_device(self.torch_device)
        try:
            if engine == "seedvc":
                # pth_path is repurposed as the zero-shot reference audio clip
                # here -- there's no separate "voice model" object to load
                # first the way RVC has; the converter IS the loaded model,
                # constructed directly below.
                voice = None
            else:
                voice = RVCVoice(
                    pth_path=pth_path,
                    device=self.torch_device,
                    index_path=index_path,
                    index_rate=index_rate,
                )
        except (ModelLoadError, HubertNotFoundError) as e:
            raise PipelineError("model_not_found", str(e)) from e
        except RuntimeError as e:
            if "CUDA" in str(e) or "no kernel image" in str(e):
                raise PipelineError(
                    "cuda_kernel_mismatch",
                    f"Loading the model crashed with a CUDA error: {e}\n"
                    "Switch to the nightly cu128 torch line — see setup.bat.",
                ) from e
            raise PipelineError("unknown", str(e)) from e

        was_running = self._running.is_set()
        if was_running:
            self.stop()

        # A stale seed-vc-realtime subprocess would otherwise leak every time
        # the user switches voices/engines -- the RVC converter owns no
        # external process, so this is a no-op for it.
        if hasattr(self.converter, "close"):
            self.converter.close()

        self.voice = voice
        if engine == "seedvc":
            try:
                reference_audio_path = build_combined_reference(
                    pth_path if isinstance(pth_path, list) else [pth_path]
                )
                # Confirmed on this Mac (MPS): inference alone takes ~800ms+ per
                # block, well over seed-vc-realtime's own 0.3s default -- by the
                # time a synchronous process_block() IPC call returns, the input
                # queue (worker_loop's non-blocking drop-oldest push) has already
                # been overwritten several times over, so only tiny fragments of
                # what was actually said ever reach the converter ("a little
                # beep" instead of full speech). A much larger block captures a
                # real, complete chunk of speech even though it takes longer to
                # come back. This is a slow-hardware workaround, not a universal
                # improvement -- a real CUDA GPU (e.g. the target RTX 5060 Ti)
                # should run inference fast enough to not need it, so only apply
                # it when this process isn't actually running on CUDA. Checked
                # against self.torch_device (this process's own detected device)
                # rather than hardcoding by OS, since that's what actually
                # determines seed-vc-realtime's own inference speed -- it
                # auto-selects cuda > mps > cpu the same way on every platform.
                # Lower block_time (down to 0.15s) was tried as a way to
                # shrink Vertumnus's own conversion delay -- motivated by a
                # real live finding that WhatsApp Web's own WebRTC echo
                # canceller seemed to recover when that delay dropped low
                # enough (see audio/aec.py's module docstring for the
                # mechanism). But every value below the upstream 0.3s
                # default that was tried also made real-conversation audio
                # noticeably worse in ways later live testing kept
                # surfacing (VAD-gate cutouts at 0.15s, plus continued
                # reports of messy/cut-off audio even after that was
                # addressed) -- reverted to the plain upstream default,
                # which many hours of earlier testing this session never
                # produced these complaints on. If WhatsApp Web's own echo
                # cancellation needs revisiting, that should go through
                # AudioPipeline's own enable_aec()/disable_aec(), not
                # through destabilizing this engine's own tuning.
                default_block_time = 0.3 if self.torch_device.type == "cuda" else 1.5
                self.converter = SeedVCRealtimeConverter(
                    reference_audio_path=reference_audio_path,
                    diffusion_steps=infer_step if infer_step is not None else 10,
                    block_time=block_time if block_time is not None else default_block_time,
                    crossfade_time=crossfade_time if crossfade_time is not None else 0.05,
                    extra_time=extra_time if extra_time is not None else 0.5,
                    inference_cfg_rate=inference_cfg_rate if inference_cfg_rate is not None else 0.7,
                )
            except (SeedVCNotFoundError, SeedVCEngineError) as e:
                raise PipelineError("model_not_found", str(e)) from e
            sample_rate = self.converter.target_sample_rate
        else:
            self.converter = RealtimeConverter(
                voice,
                self.torch_device,
                block_time=block_time if block_time is not None else 0.25,
                crossfade_time=crossfade_time if crossfade_time is not None else 0.05,
                extra_time=extra_time if extra_time is not None else 2.5,
                f0_up_key=f0_up_key,
                f0_method=f0_method,
            )
            sample_rate = voice.target_sample_rate
        self.effect_chain = EffectChain(sample_rate=sample_rate)

        if was_running:
            self.start(
                self._last_input_device, self._last_output_device, self._last_monitor_device,
                aec_reference_device=self._last_aec_reference_device,
            )

    def unload_voice(self) -> None:
        was_running = self._running.is_set()
        if was_running:
            self.stop()
        if hasattr(self.converter, "close"):
            self.converter.close()
        self.voice = None
        self.converter = None
        if was_running:
            self.effect_chain = EffectChain(sample_rate=DEFAULT_SAMPLE_RATE)
            self.start(
                self._last_input_device, self._last_output_device, self._last_monitor_device,
                aec_reference_device=self._last_aec_reference_device,
            )

    def set_voice_pitch(self, f0_up_key: int) -> None:
        if self.converter is not None:
            self.converter.f0_up_key = f0_up_key

    # -- effect control -------------------------------------------------

    def update_effects(self, **kwargs) -> None:
        if "noise_gate_db" in kwargs:
            kwargs = dict(kwargs)
            threshold = kwargs.pop("noise_gate_db")
            if self.mic_gate is None:
                self.mic_gate = MicNoiseGate(sample_rate=DEFAULT_SAMPLE_RATE, threshold_db=threshold)
            else:
                self.mic_gate.set_threshold(threshold)
        if kwargs:
            if self.effect_chain is None:
                self.effect_chain = EffectChain(sample_rate=DEFAULT_SAMPLE_RATE)
            self.effect_chain.update(**kwargs)

    # -- device / stream lifecycle ---------------------------------------

    def start(
        self, input_device: int, output_device: int, monitor_device: int | None = None,
        input_device_name: str | None = None, output_device_name: str | None = None,
        aec_reference_device: int | None = None,
    ) -> None:
        if self._running.is_set():
            # Never open a second set of streams on top of a running one —
            # overlapping PortAudio/CoreAudio streams on the same device can
            # hard-crash the process (not a catchable Python exception).
            self.stop()

        self._last_input_device = input_device
        self._last_output_device = output_device
        self._last_monitor_device = monitor_device
        self._last_aec_reference_device = aec_reference_device

        # See SeedVCRealtimeConverter.restart()'s docstring: the underlying
        # engine's voice-activity gate is stateful across however many
        # Start/Stop cycles happen without a fresh Load, and a Stop -> Start
        # gap can leave it never re-detecting speech again -- confirmed in
        # the field as "same mic setup, Start looks running, but the
        # converted voice never reaches the other person" on a second Start.
        # A fresh subprocess on every explicit Start guarantees this can't
        # carry over, at the cost of a few seconds' reload latency per Start.
        if isinstance(self.converter, SeedVCRealtimeConverter):
            try:
                self.converter.begin_session()
            except SeedVCEngineError as e:
                raise PipelineError("model_not_found", str(e)) from e

        samplerate = self.converter.target_sample_rate if self.converter else DEFAULT_SAMPLE_RATE
        blocksize = self.converter.block_frame if self.converter else DEFAULT_BLOCKSIZE

        if self.effect_chain is None or self.effect_chain.sample_rate != samplerate:
            self.effect_chain = EffectChain(sample_rate=samplerate)
        if self.mic_gate is None:
            self.mic_gate = MicNoiseGate(sample_rate=samplerate)
        elif self.mic_gate.sample_rate != samplerate:
            self.mic_gate = MicNoiseGate(sample_rate=samplerate, threshold_db=self.mic_gate.threshold_db)

        self._input_stream, input_device_samplerate = self._open_resampled_input(
            input_device, samplerate, blocksize, expected_name=input_device_name
        )

        self._output_stream, self._out_resampler = self._open_resampled_output(
            output_device, samplerate, blocksize, expected_name=output_device_name
        )

        if monitor_device is not None:
            self.enable_monitor(monitor_device, samplerate, blocksize)

        if aec_reference_device is not None:
            self.enable_aec(aec_reference_device, samplerate)
        else:
            self.disable_aec()

        # A fresh Event per session, captured by the worker thread as an
        # argument (not read dynamically via self._running) — see
        # OutputResampleBuffer/stop() docs: if start() is called again
        # quickly, the OLD thread must keep observing ITS OWN stop signal
        # even after self._running gets reassigned to a new session's
        # Event, otherwise two worker threads can end up running
        # concurrently, both pulling from the input queue and pushing
        # audio — confirmed empirically as the cause of layered/repeating
        # garbled output.
        running_event = threading.Event()
        running_event.set()
        self._running = running_event

        self._worker_thread = threading.Thread(
            target=self._worker_loop, args=(running_event, samplerate, input_device_samplerate), daemon=True
        )
        self._worker_thread.start()
        try:
            self._start_stream_with_retry(self._input_stream, "input")
            self._start_stream_with_retry(self._output_stream, "output")
        except PipelineError:
            # Don't leave a half-started session (worker thread + one open
            # stream) running in the background on a failed Start -- clean
            # up fully so the next Start attempt isn't fighting our own
            # leftover state on top of whatever blocked this one.
            self.stop()
            raise

        # Best-effort: only meaningful for live mic capture (not
        # start_from_file, which never touches a real microphone), and never
        # allowed to fail this method — see system_default_mic's docstring
        # for why apps like WhatsApp's voice-message recorder need this on
        # top of picking CABLE Output explicitly as their call mic.
        system_default_mic.switch_to("CABLE Output")

    def start_from_file(
        self, file_path: str, output_device: int, monitor_device: int | None = None
    ) -> None:
        """Streams a WAV file through the exact same conversion pipeline as
        live mic input, instead of capturing from a real microphone. Useful
        for controlled, repeatable testing without background noise or mic
        inconsistency in the way."""
        if self._running.is_set():
            self.stop()

        self.using_file_input = True
        self._last_output_device = output_device
        self._last_monitor_device = monitor_device

        # See start()'s matching comment / SeedVCRealtimeConverter.restart()'s
        # docstring.
        if isinstance(self.converter, SeedVCRealtimeConverter):
            try:
                self.converter.begin_session()
            except SeedVCEngineError as e:
                raise PipelineError("model_not_found", str(e)) from e

        samplerate = self.converter.target_sample_rate if self.converter else DEFAULT_SAMPLE_RATE
        blocksize = self.converter.block_frame if self.converter else DEFAULT_BLOCKSIZE

        if self.effect_chain is None or self.effect_chain.sample_rate != samplerate:
            self.effect_chain = EffectChain(sample_rate=samplerate)
        if self.mic_gate is None:
            self.mic_gate = MicNoiseGate(sample_rate=samplerate)
        elif self.mic_gate.sample_rate != samplerate:
            self.mic_gate = MicNoiseGate(sample_rate=samplerate, threshold_db=self.mic_gate.threshold_db)

        try:
            # librosa.load (not raw soundfile) so compressed formats picked
            # via the native file dialog (mp3/m4a/ogg) decode too, not just
            # WAV/FLAC/AIFF — it falls back to ffmpeg/audioread for those.
            audio, _ = librosa.load(file_path, sr=samplerate, mono=True)
        except Exception as e:
            raise PipelineError(
                "model_not_found",
                f"Failed to read audio file '{file_path}': {e}. If this is an "
                f"mp3/m4a/ogg file, confirm ffmpeg is installed (brew install ffmpeg).",
            ) from e
        audio = audio.astype(np.float32)

        self._output_stream, self._out_resampler = self._open_resampled_output(
            output_device, samplerate, blocksize
        )

        if monitor_device is not None:
            self.enable_monitor(monitor_device, samplerate, blocksize)

        running_event = threading.Event()
        running_event.set()
        self._running = running_event

        # File-fed audio is already decoded at `samplerate` (see librosa.load
        # above) -- pass it as both the "processing" and "device" rate so
        # _worker_loop's resample step is a no-op here.
        self._worker_thread = threading.Thread(
            target=self._worker_loop, args=(running_event, samplerate, samplerate), daemon=True
        )
        self._worker_thread.start()
        try:
            self._start_stream_with_retry(self._output_stream, "output")
        except PipelineError:
            self.stop()
            raise

        self._file_feeder_thread = threading.Thread(
            target=self._file_feeder_loop, args=(audio, blocksize, samplerate, running_event), daemon=True
        )
        self._file_feeder_thread.start()

    def _file_feeder_loop(
        self, audio: np.ndarray, blocksize: int, samplerate: int, running_event: threading.Event
    ) -> None:
        # The worker thread's output push is non-blocking drop-oldest (by
        # design, for live mic input where hardware naturally paces the
        # input side). A file has no such natural pacing, so without this
        # the worker races through the entire file as fast as the CPU
        # allows and the output queue backpressure alone does NOT slow the
        # feeder down (confirmed empirically — a 90s file finished feeding
        # in ~4s). Pace explicitly against wall-clock time instead.
        pos = 0
        n = len(audio)
        start_time = time.perf_counter()
        while running_event.is_set() and pos < n:
            chunk = audio[pos : pos + blocksize]
            if len(chunk) < blocksize:
                chunk = np.pad(chunk, (0, blocksize - len(chunk)))

            target_elapsed = (pos + blocksize) / samplerate
            actual_elapsed = time.perf_counter() - start_time
            if target_elapsed > actual_elapsed:
                time.sleep(target_elapsed - actual_elapsed)

            while running_event.is_set():
                try:
                    self._in_queue.put(chunk, timeout=0.5)
                    break
                except queue.Full:
                    continue
            pos += blocksize

        if running_event.is_set() and self.on_file_finished is not None:
            self.on_file_finished()

    def enable_monitor(self, monitor_device: int, samplerate: int | None = None, blocksize: int | None = None) -> None:
        samplerate = samplerate or (self.converter.target_sample_rate if self.converter else DEFAULT_SAMPLE_RATE)
        blocksize = blocksize or (self.converter.block_frame if self.converter else DEFAULT_BLOCKSIZE)
        self.disable_monitor()
        self._monitor_stream, self._monitor_resampler = self._open_resampled_output(
            monitor_device, samplerate, blocksize
        )
        try:
            self._start_stream_with_retry(self._monitor_stream, "monitor")
        except PipelineError:
            self.disable_monitor()
            raise

    def disable_monitor(self) -> None:
        if self._monitor_stream is not None:
            self._monitor_stream.stop()
            self._monitor_stream.close()
            self._monitor_stream = None
            self._monitor_resampler = None

    def _reference_callback(self, indata, frames, time_info, status):
        mono = indata.mean(axis=1) if indata.shape[1] > 1 else indata[:, 0]
        self._push_nonblocking(self._reference_queue, mono.copy())

    def enable_aec(self, reference_device: int, samplerate: int | None = None) -> None:
        """reference_device is, on Windows, the real output device the user
        actually listens to the call through (their real headphones/
        speakers, i.e. the same device they'd pick for Monitor); on macOS/
        Linux, a loopback-capable virtual device (e.g. BlackHole) that the
        call app's own output has been routed through instead -- see
        audio/reference_capture.py's module docstring for the platform
        difference, and audio/aec.py's for why this exists at all."""
        samplerate = samplerate or (self.converter.target_sample_rate if self.converter else DEFAULT_SAMPLE_RATE)
        self.disable_aec()
        try:
            stream, ref_samplerate, _channels = reference_capture.open_loopback_stream(
                reference_device, callback=self._reference_callback
            )
        except Exception as e:
            raise PipelineError("device_not_found", f"Failed to open AEC reference device: {e}") from e
        self._reference_stream = stream
        self._reference_resampler = OutputResampleBuffer(in_sr=ref_samplerate, out_sr=samplerate)
        try:
            self._aec = EchoCanceller(sample_rate=samplerate)
        except AECNotAvailableError as e:
            self.disable_aec()
            raise PipelineError("model_not_found", str(e)) from e
        try:
            self._start_stream_with_retry(self._reference_stream, "AEC reference")
        except PipelineError:
            self.disable_aec()
            raise
        self.aec_enabled = True
        self.aec_reference_device = reference_device

    def disable_aec(self) -> None:
        if self._reference_stream is not None:
            self._reference_stream.stop()
            self._reference_stream.close()
            self._reference_stream = None
        self._reference_resampler = None
        self._aec = None
        self.aec_enabled = False
        while True:
            try:
                self._reference_queue.get_nowait()
            except queue.Empty:
                break

    def stop(self) -> None:
        # Only live mic sessions (start(), which opens _input_stream) switch
        # the system default recording device in the first place —
        # start_from_file() never touches a real mic, so nothing to restore
        # there. Captured before the loop below clears _input_stream.
        was_live_mic = self._input_stream is not None

        self._running.clear()
        if self._file_feeder_thread is not None:
            self._file_feeder_thread.join(timeout=2.0)
            self._file_feeder_thread = None
        if self._worker_thread is not None:
            # A single in-flight process_block() call can legitimately take
            # several seconds with the Seed-VC engine's larger block sizes
            # (see load_voice()'s seedvc branch) -- the worker can't notice
            # the stop signal until that call returns, so 2s wasn't enough:
            # join() would time out and this method would proceed to close
            # the streams while the old thread was still alive in the
            # background (orphaned, not actually stopped), which is what
            # made Stop look broken/unresponsive.
            self._worker_thread.join(timeout=15.0)
            self._worker_thread = None
        for stream in (self._input_stream, self._output_stream):
            if stream is not None:
                stream.stop()
                stream.close()
        self._input_stream = None
        self._output_stream = None
        self._out_resampler = None
        self.using_file_input = False
        self.disable_monitor()
        self.disable_aec()

        if was_live_mic:
            system_default_mic.restore()

    # -- callbacks / worker ------------------------------------------------

    def _input_callback(self, indata, frames, time_info, status):
        self._push_nonblocking(self._in_queue, indata[:, 0].copy())

    def _make_output_callback(self, resampler: OutputResampleBuffer):
        def callback(outdata, frames, time_info, status):
            chunk, had_enough = resampler.pop(frames)
            if not had_enough:
                self.underrun_count += 1
            outdata[:, 0] = chunk
        return callback

    def _push_nonblocking(self, q: "queue.Queue[np.ndarray]", chunk: np.ndarray) -> None:
        try:
            q.put_nowait(chunk)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(chunk)
            except queue.Full:
                pass

    def _worker_loop(
        self, running_event: threading.Event, processing_samplerate: int, device_samplerate: int
    ) -> None:
        needs_resample = device_samplerate != processing_samplerate
        consecutive_converter_failures = 0
        error_reported = False
        while running_event.is_set():
            try:
                mono = self._in_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if needs_resample:
                # Input arrived at the mic's native rate (see
                # _open_resampled_input) -- bring it up to the processing
                # rate everything downstream (gate/converter/effects)
                # expects. librosa.resample can be off by a sample or two
                # from a chunk's "ideal" length due to rounding, and
                # RVC's converter expects a consistent block length, so
                # pad/trim to the exact size instead of letting it drift.
                target_len = round(len(mono) * processing_samplerate / device_samplerate)
                mono = librosa.resample(mono, orig_sr=device_samplerate, target_sr=processing_samplerate).astype(np.float32)
                if len(mono) < target_len:
                    mono = np.pad(mono, (0, target_len - len(mono)))
                else:
                    mono = mono[:target_len]

            if self._aec is not None and self._reference_resampler is not None:
                # See audio/aec.py's module docstring for why this exists.
                # Resampling (inside push()) happens here, on this regular
                # worker thread -- never inside _reference_callback itself,
                # which must stay real-time-safe (see _reference_queue's
                # docstring in __init__ for why that split is required).
                while True:
                    try:
                        self._reference_resampler.push(self._reference_queue.get_nowait())
                    except queue.Empty:
                        break
                far_chunk, _had_enough = self._reference_resampler.pop(len(mono))
                mono, _is_cancelled = self._aec.process(mono, far_chunk)

            t0 = time.perf_counter()
            try:
                # Compute the gate's gain from the raw input level, but do
                # NOT apply it to what feeds RVC — the model needs
                # continuous, ungated context across pauses (see
                # MicNoiseGate's docstring for why gating its input broke
                # conversion quality). Apply the gain to the final output
                # instead, further down.
                gate_gain = self.mic_gate.compute_gain(mono) if self.mic_gate is not None else None

                if self.converter is not None:
                    converted = self.converter.process_block(mono)
                    self.latency.model_ms = self.converter.last_infer_ms
                else:
                    converted = mono
                    self.latency.model_ms = 0.0

                if self.effect_chain is not None:
                    converted = self.effect_chain.process(converted)

                if gate_gain is not None:
                    converted = converted * gate_gain
                consecutive_converter_failures = 0
                error_reported = False
            except Exception as e:
                import traceback
                traceback.print_exc()
                converted = np.zeros_like(mono)
                consecutive_converter_failures += 1
                # A single bad block (e.g. a rare NaN edge case elsewhere in
                # this try) is fine to just drop -- but repeated failures
                # mean the converter itself has died (confirmed in the
                # field: seed-vc-realtime's subprocess crashing left this
                # loop silently emitting zeros forever, with Start still
                # showing as running and no indication anything was wrong).
                # Surface it once so the user sees a real error instead of
                # indefinite dead air.
                if consecutive_converter_failures >= 3 and not error_reported and self.on_converter_error is not None:
                    error_reported = True
                    self.on_converter_error(str(e))

            if not np.isfinite(converted).all():
                # A NaN/Inf slipping through here (confirmed happening live
                # with the Seed-VC engine on certain blocks -- not caught
                # above since numpy/torch produce NaN silently rather than
                # raising) would otherwise crash librosa.resample() below
                # ("Audio buffer is not finite everywhere") and kill this
                # entire worker thread outright, going permanently silent
                # instead of just glitching one block.
                converted = np.nan_to_num(converted, nan=0.0, posinf=0.0, neginf=0.0)

            self.latency.total_ms = (time.perf_counter() - t0) * 1000

            out_chunk = np.zeros_like(converted) if self.muted else converted
            if self._out_resampler is not None:
                self._out_resampler.push(out_chunk)
            if self._monitor_resampler is not None:
                self._monitor_resampler.push(out_chunk)
