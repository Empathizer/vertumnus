"""Audio device enumeration helpers, built on sounddevice/PortAudio."""
import logging
from dataclasses import dataclass

import sounddevice as sd

logger = logging.getLogger(__name__)


@dataclass
class DeviceInfo:
    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    host_api: str


def rescan() -> None:
    """PortAudio enumerates devices ONCE, when it first initializes (at
    `import sounddevice`, or lazily on first use) -- it does NOT notice a
    device connected/paired AFTER that, confirmed in the field: a Bluetooth
    headset paired after the backend was already running never appeared in
    the device list no matter how many times "Refresh devices" re-queried
    it, since that just re-reads the same stale cached table. The
    documented way to force a fresh scan is tearing down and
    reinitializing PortAudio itself (Pa_Terminate + Pa_Initialize).

    Callers MUST NOT call this while any stream is open -- terminating
    PortAudio out from under a live sd.InputStream/OutputStream corrupts
    or crashes it. See AudioPipeline.is_running; the server layer gates
    this call on that before ever reaching here.
    """
    try:
        sd._terminate()
        sd._initialize()
    except Exception as e:
        # Best-effort: worst case the device list is stale for this one
        # request (the pre-existing behavior), not worth failing the
        # whole "list devices" request over.
        logger.warning("PortAudio rescan failed, falling back to cached device list: %s", e)


def list_devices() -> list[DeviceInfo]:
    hostapis = sd.query_hostapis()
    devices = []
    for idx, d in enumerate(sd.query_devices()):
        devices.append(
            DeviceInfo(
                index=idx,
                name=d["name"],
                max_input_channels=d["max_input_channels"],
                max_output_channels=d["max_output_channels"],
                default_samplerate=d["default_samplerate"],
                host_api=hostapis[d["hostapi"]]["name"],
            )
        )
    return devices


# Windows exposes the same physical device multiple times, once per host API,
# under the IDENTICAL display name -- e.g. a laptop's combined mic array shows
# up three times as "Varios micrófonos (...)": once via MME, once via
# DirectSound, once via WASAPI. MME frequently opens fine as mono but returns
# pure silence for these combined-array virtual endpoints (a known Windows/
# Intel-Smart-Sound-Technology quirk, confirmed empirically), and WASAPI often
# refuses anything but the device's full native channel count (we don't
# downmix). DirectSound reliably captures real mono audio for these devices,
# so prefer it; MME ranks last since it's the one most often silently broken
# here. Only affects devices with a duplicate name -- devices with a unique
# name are unaffected.
_HOST_API_PRIORITY = ["Windows DirectSound", "Windows WASAPI", "MME", "Windows WDM-KS"]


def _host_api_rank(host_api: str) -> int:
    try:
        return _HOST_API_PRIORITY.index(host_api)
    except ValueError:
        return len(_HOST_API_PRIORITY)


def _dedup_by_name(devices: list[DeviceInfo]) -> list[DeviceInfo]:
    best: dict[str, DeviceInfo] = {}
    order: list[str] = []
    for d in devices:
        if d.name not in best:
            best[d.name] = d
            order.append(d.name)
        elif _host_api_rank(d.host_api) < _host_api_rank(best[d.name].host_api):
            best[d.name] = d
    return [best[name] for name in order]


def list_input_devices() -> list[DeviceInfo]:
    return _dedup_by_name([d for d in list_devices() if d.max_input_channels > 0])


def list_output_devices() -> list[DeviceInfo]:
    return _dedup_by_name([d for d in list_devices() if d.max_output_channels > 0])


def print_devices() -> None:
    print("\n=== Input devices ===")
    for d in list_input_devices():
        print(f"  [{d.index}] {d.name}  (in={d.max_input_channels}, "
              f"sr={d.default_samplerate:.0f}, api={d.host_api})")

    print("\n=== Output devices ===")
    for d in list_output_devices():
        print(f"  [{d.index}] {d.name}  (out={d.max_output_channels}, "
              f"sr={d.default_samplerate:.0f}, api={d.host_api})")
    print()


def find_device_by_name(fragment: str, want_input: bool) -> DeviceInfo | None:
    fragment_lower = fragment.lower()
    candidates = list_input_devices() if want_input else list_output_devices()
    for d in candidates:
        if fragment_lower in d.name.lower():
            return d
    return None


# Generic words that appear in almost every device name and carry no
# identifying signal on their own -- excluded so token-overlap matching
# below keys on the vendor/model-specific parts of a name instead.
_GENERIC_NAME_TOKENS = {
    "microphone", "mic", "audio", "input", "output", "device", "stream",
    "capture", "wave", "hd", "the", "in", "of", "and", "chat",
}


def _significant_tokens(name: str) -> set[str]:
    import re
    words = re.findall(r"[a-z0-9]+", name.lower())
    return {w for w in words if w not in _GENERIC_NAME_TOKENS and len(w) >= 3}


def find_alternate_input_devices(reference: DeviceInfo, exclude_index: int) -> list[DeviceInfo]:
    """Other input devices likely referring to the SAME physical microphone as
    `reference`, ranked by how likely they are to actually open successfully
    (see _HOST_API_PRIORITY) -- used as an automatic fallback when opening
    `reference` itself fails (see pipeline.py's _open_resampled_input).

    Windows sometimes exposes one physical device under genuinely different
    display-name strings per host API -- confirmed empirically:
    "Microphone (Realtek(R) Audio)" (works fine via DirectSound/MME/WASAPI)
    and "Microphone (Realtek HD Audio Mic input)" (the SAME hardware, but via
    WDM-KS, which PortAudio's blocking/callback streaming mode flatly can't
    open at all: "Blocking API not supported yet"). The plain exact-name
    dedup in list_input_devices() can't catch that pairing since the names
    genuinely differ -- this instead matches on shared distinctive
    vendor/model tokens (here: "realtek") regardless of exact name."""
    ref_tokens = _significant_tokens(reference.name)
    if not ref_tokens:
        return []
    candidates = [
        d for d in list_devices()
        if d.index != exclude_index and d.max_input_channels > 0
        and ref_tokens & _significant_tokens(d.name)
    ]
    candidates.sort(key=lambda d: _host_api_rank(d.host_api))
    return candidates
