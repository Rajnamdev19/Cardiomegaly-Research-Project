"""Shared host and accelerator metadata collection."""

from __future__ import annotations

import ctypes
import os
import platform
from typing import Any, Protocol, cast

import torch


class _Kernel32(Protocol):
    def GlobalMemoryStatusEx(self, status: object, /) -> int: ...


class _WindowsDLL(Protocol):
    kernel32: _Kernel32


def collect_hardware_metadata(
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Return hardware facts and explicit nulls for unavailable measurements."""
    selected_device = torch.device(device)
    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA metadata requested but CUDA is unavailable")
    devices = []
    if torch.cuda.is_available():
        devices = [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "total_memory_bytes": int(
                    torch.cuda.get_device_properties(index).total_memory
                ),
            }
            for index in range(torch.cuda.device_count())
        ]
    selected_gpu = None
    if devices:
        selected_index = (
            torch.cuda.current_device()
            if selected_device.type == "cuda" and selected_device.index is None
            else selected_device.index
        )
        selected_gpu = (
            devices[selected_index]
            if selected_device.type == "cuda" and selected_index is not None
            else devices[0]
        )
    cpu_model = (
        platform.processor().strip()
        or os.environ.get("PROCESSOR_IDENTIFIER", "").strip()
    )
    return {
        "cpu_model": cpu_model or None,
        "cpu_thread_count": torch.get_num_threads(),
        "logical_cpu_count": os.cpu_count(),
        "ram_total_bytes": _ram_total_bytes(),
        "gpu_model": None if selected_gpu is None else selected_gpu["name"],
        "gpu_memory_bytes": (
            None if selected_gpu is None else selected_gpu["total_memory_bytes"]
        ),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cuda_devices": [item["name"] for item in devices],
        "cuda_device_memory_bytes": [item["total_memory_bytes"] for item in devices],
        "device_used": str(selected_device),
    }


def _ram_total_bytes() -> int | None:
    if os.name == "nt":

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        windows_dll = cast(_WindowsDLL, windll)
        if windows_dll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.total_physical)
        return None
    if hasattr(os, "sysconf"):
        page_size = os.sysconf("SC_PAGE_SIZE")
        page_count = os.sysconf("SC_PHYS_PAGES")
        if isinstance(page_size, int) and isinstance(page_count, int):
            return page_size * page_count
    return None
