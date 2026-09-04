"""Temporarily switches the Windows *system default* recording device to
the virtual-cable's "Output" side while Vertumnus is running live (mic
mode), then restores whatever was default before, when stopped.

Why this exists: some apps (confirmed empirically with WhatsApp Desktop's
voice-message recorder) don't offer their own microphone picker for every
feature -- calls let you choose a mic in-app, but voice-message recording
just grabs the OS default input. Without this, Vertumnus's converted voice
only reaches apps/features that let you explicitly select "CABLE Output" as
their input; anything using the bare system default still hears the raw
mic. This makes "the system default mic" track Vertumnus's running state
instead, without the user having to flip it back and forth by hand.

Windows-only, and only relevant for Windows: Vertumnus's virtual-mic
routing (VB-Cable) is Windows-specific to begin with (see audio/pipeline.py
VIRTUAL_MIC_NAME_HINTS). No supported way to change the default audio
endpoint exists via Python/PortAudio, so this shells out to the
AudioDeviceCmdlets PowerShell module (a thin wrapper around the same
undocumented IPolicyConfig COM interface every other device-switcher tool
uses) -- install once with:
    Install-Module AudioDeviceCmdlets -Scope CurrentUser
Failure to switch (module not installed, no matching device, etc.) is
always non-fatal and logged, never raised -- this is a convenience layered
on top of the core audio pipeline, not a dependency of it.
"""
import json
import logging
import subprocess
import threading

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_saved_default_index: int | None = None


def _run_ps(script: str) -> str:
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        timeout=15,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "PowerShell command failed")
    return result.stdout


def switch_to(name_substring: str) -> bool:
    """Saves the current default recording device (Console + Communications
    roles, which AudioDeviceCmdlets' Set-AudioDevice always moves together),
    then switches both to the first recording device whose name contains
    name_substring. Returns True on success; False (never raises) if
    AudioDeviceCmdlets isn't installed, no matching device exists, or
    anything else goes wrong -- the live mic/output streams this sits
    alongside don't depend on this succeeding."""
    global _saved_default_index
    with _lock:
        try:
            devices = json.loads(_run_ps(
                "Import-Module AudioDeviceCmdlets -ErrorAction Stop; "
                "Get-AudioDevice -List | Where-Object {$_.Type -eq 'Recording'} "
                "| Select-Object Index,Name,Default | ConvertTo-Json -Compress"
            ))
            if isinstance(devices, dict):
                devices = [devices]

            current_default = next((d for d in devices if d["Default"]), None)
            target = next(
                (d for d in devices if name_substring.lower() in d["Name"].lower()), None
            )
            if target is None:
                logger.warning(
                    "system_default_mic: no recording device matching %r found", name_substring
                )
                return False

            if current_default is not None and current_default["Index"] != target["Index"]:
                _saved_default_index = current_default["Index"]
            elif current_default is None:
                _saved_default_index = None

            _run_ps(f"Import-Module AudioDeviceCmdlets; Set-AudioDevice -Index {target['Index']}")
            logger.info("system_default_mic: switched default recording device to %r", target["Name"])
            return True
        except Exception as e:
            logger.warning(
                "system_default_mic: could not switch default recording device (%s) -- "
                "continuing without it (install with: "
                "Install-Module AudioDeviceCmdlets -Scope CurrentUser)", e
            )
            return False


def restore() -> None:
    """Restores whatever was the default recording device before the last
    successful switch_to() call. No-op if switch_to() was never called, or
    already restored, or switch_to() never actually changed anything (the
    matched device already was the default)."""
    global _saved_default_index
    with _lock:
        if _saved_default_index is None:
            return
        saved_index = _saved_default_index
        _saved_default_index = None
    try:
        _run_ps(f"Import-Module AudioDeviceCmdlets; Set-AudioDevice -Index {saved_index}")
        logger.info("system_default_mic: restored previous default recording device")
    except Exception as e:
        logger.warning("system_default_mic: could not restore previous default recording device (%s)", e)
