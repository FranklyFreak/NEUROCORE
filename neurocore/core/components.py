"""Registry of actual runtime components and their declared dependencies."""
from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock
from typing import Iterable


@dataclass(frozen=True, slots=True)
class ComponentDescriptor:
    component_id: str
    name: str
    area: str
    component_type: str
    description: str
    dependencies: tuple[str, ...] = field(default_factory=tuple)
    status: str = "active"


class ComponentRegistry:
    def __init__(self) -> None:
        self._components: dict[str, ComponentDescriptor] = {}
        self._lock = RLock()

    def register(self, descriptor: ComponentDescriptor) -> None:
        with self._lock:
            if descriptor.component_id in self._components:
                raise ValueError(f"Component already registered: {descriptor.component_id}")
            self._components[descriptor.component_id] = descriptor

    def get(self, component_id: str) -> ComponentDescriptor:
        with self._lock:
            return self._components[component_id]

    def all(self) -> tuple[ComponentDescriptor, ...]:
        with self._lock:
            return tuple(self._components.values())

    def areas(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted({item.area for item in self._components.values()}))

    def validate_dependencies(self) -> None:
        with self._lock:
            known = set(self._components)
            missing = {
                (item.component_id, dependency)
                for item in self._components.values()
                for dependency in item.dependencies
                if dependency not in known
            }
        if missing:
            details = ", ".join(f"{source} -> {target}" for source, target in sorted(missing))
            raise ValueError(f"Unregistered component dependencies: {details}")
