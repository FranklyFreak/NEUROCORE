"""Read-only local wall-clock capability."""
from __future__ import annotations

from datetime import datetime


class SystemTimeService:
    COMPONENT_ID = "tools.system_time"

    @staticmethod
    def snapshot() -> dict[str, str]:
        now = datetime.now().astimezone()
        return {
            "local_time": now.isoformat(timespec="seconds"),
            "formatted": now.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "timezone": str(now.tzinfo),
        }
