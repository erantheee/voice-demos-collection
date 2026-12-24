from __future__ import annotations
from abc import ABC, abstractmethod


class AudioIOAdapter(ABC):
    """Hardware-agnostic audio I/O abstraction.
    - PC Software Demo uses BrowserWebAdapter (Web Audio / MediaRecorder).
    - Future Khadas board swaps in KhadasALSAAdapter (ALSA + USB Audio Gadget + GPIO).
    """

    @abstractmethod
    def mode_name(self) -> str:
        ...


class BrowserWebAdapter(AudioIOAdapter):
    def mode_name(self) -> str:
        return "pc_web_browser"


class KhadasALSAAdapter(AudioIOAdapter):
    """Placeholder for Khadas embedded migration (ALSA capture + USB Gadget mic out + GPIO buttons)."""

    def mode_name(self) -> str:
        return "khadas_alsa_usb_gadget"
