"""Read-only, privacy-conscious system diagnostics using the standard library."""
from __future__ import annotations

import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any


class SystemInfoService:
    COMPONENT_ID = "tools.system_info"

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)

    @staticmethod
    def _memory_bytes() -> dict[str, int | None]:
        if os.name == "nt":
            try:
                import ctypes

                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                status = MEMORYSTATUSEX()
                status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                    return {
                        "total": int(status.ullTotalPhys),
                        "available": int(status.ullAvailPhys),
                    }
            except (AttributeError, OSError, TypeError):
                pass
        if hasattr(os, "sysconf"):
            try:
                page_size = int(os.sysconf("SC_PAGE_SIZE"))
                total_pages = int(os.sysconf("SC_PHYS_PAGES"))
                available_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
                return {
                    "total": page_size * total_pages,
                    "available": page_size * available_pages,
                }
            except (OSError, ValueError, TypeError):
                pass
        return {"total": None, "available": None}

    def snapshot(self) -> dict[str, Any]:
        disk: dict[str, dict[str, int] | None] = {}
        try:
            usage = shutil.disk_usage(self.data_dir)
            disk["data_volume"] = {
                "total": int(usage.total),
                "used": int(usage.used),
                "free": int(usage.free),
            }
        except OSError:
            disk["data_volume"] = None
        return {
            "os": {
                "system": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
            },
            "python": sys.version.split()[0],
            "cpu_logical_count": os.cpu_count(),
            "memory_bytes": self._memory_bytes(),
            "disks": disk,
            "privacy": {
                "hostname_included": False,
                "username_included": False,
                "environment_variables_included": False,
                "network_addresses_included": False,
                "process_list_included": False,
            },
        }
