"""Project-scoped file sandbox for Chronicle.

This is an application-level capability boundary, not an OS security boundary.
All paths are relative to one fixed project sandbox. Reparse points/symlinks
are rejected at each path component; arbitrary command execution is not exposed.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import stat as stat_module
import threading
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any


class FileSandboxError(RuntimeError):
    """Raised when a sandbox operation is invalid or outside its scope."""


class FileSandboxService:
    COMPONENT_ID = "tools.file_sandbox"
    MAX_FILE_BYTES = 16 * 1024 * 1024
    MAX_LIST_ITEMS = 500
    COPY_CHUNK_BYTES = 1024 * 1024

    def __init__(self, root: Path, *, audit_path: Path | None = None) -> None:
        self._root = Path(root).expanduser().resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        if not self._root.is_dir():
            raise FileSandboxError("Sandbox root must be a directory")
        self._audit_path = Path(audit_path).expanduser().resolve() if audit_path else None
        self._lock = threading.RLock()
        self._stop = threading.Event()

    @property
    def root(self) -> Path:
        return self._root

    def request_stop(self) -> None:
        self._stop.set()

    def _begin(self) -> None:
        self._stop.clear()

    def _check_stop(self) -> None:
        if self._stop.is_set():
            raise FileSandboxError("File operation stopped by user")

    def _audit(self, action: str, path: str, status: str, details: dict[str, Any] | None = None) -> None:
        if self._audit_path is None:
            return
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "component": self.COMPONENT_ID,
            "action": action,
            "path": path[:1024],
            "status": status,
            "details": details or {},
        }
        try:
            self._audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, self._audit_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
        except OSError as exc:
            raise FileSandboxError(f"Could not write sandbox audit record: {exc}") from exc

    @staticmethod
    def _is_reparse_point(path: Path) -> bool:
        try:
            info = path.lstat()
        except FileNotFoundError:
            return False
        if stat_module.S_ISLNK(info.st_mode):
            return True
        attributes = getattr(info, "st_file_attributes", 0)
        reparse_flag = getattr(stat_module, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        return bool(attributes & reparse_flag)

    def _resolve(self, relative_path: str, *, allow_root: bool = False, must_exist: bool = False) -> Path:
        if not isinstance(relative_path, str):
            raise FileSandboxError("Path must be a relative string")
        raw = relative_path.strip()
        if not raw:
            if allow_root:
                return self._root
            raise FileSandboxError("A relative sandbox path is required")
        if "\x00" in raw or PureWindowsPath(raw).is_absolute() or PureWindowsPath(raw).drive:
            raise FileSandboxError("Absolute, drive-qualified and UNC paths are forbidden")
        normalized = raw.replace("\\", "/")
        parts = normalized.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise FileSandboxError("Empty, dot and parent-traversal path segments are forbidden")
        candidate = self._root.joinpath(*parts)
        current = self._root
        for part in parts:
            current = current / part
            if self._is_reparse_point(current):
                raise FileSandboxError("Symbolic links and filesystem reparse points are not accessible")
        try:
            resolved = candidate.resolve(strict=must_exist)
            resolved.relative_to(self._root)
        except (OSError, ValueError) as exc:
            raise FileSandboxError("Path escapes the project sandbox or cannot be resolved") from exc
        if resolved == self._root and not allow_root:
            raise FileSandboxError("The sandbox root itself is not a file target")
        if must_exist and not resolved.exists():
            raise FileSandboxError("Sandbox path does not exist")
        return resolved

    @staticmethod
    def _relative(path: Path, root: Path) -> str:
        return path.relative_to(root).as_posix() if path != root else "."

    def _ensure_safe_tree(self, path: Path) -> None:
        self._check_stop()
        if self._is_reparse_point(path):
            raise FileSandboxError("Symbolic links and filesystem reparse points are forbidden")
        if path.is_dir():
            for current, dirs, files in os.walk(path, followlinks=False):
                self._check_stop()
                base = Path(current)
                for name in dirs + files:
                    child = base / name
                    if self._is_reparse_point(child):
                        raise FileSandboxError("Operation refused: tree contains a filesystem reparse point")

    def list_entries(self, relative_dir: str = "", *, limit: int = 100, recursive: bool = False) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= self.MAX_LIST_ITEMS:
            raise FileSandboxError(f"limit must be between 1 and {self.MAX_LIST_ITEMS}")
        if not isinstance(recursive, bool):
            raise FileSandboxError("recursive must be boolean")
        self._begin()
        directory = self._resolve(relative_dir, allow_root=True, must_exist=True)
        if not directory.is_dir():
            raise FileSandboxError("Target is not a directory")
        result: list[dict[str, Any]] = []
        if recursive:
            iterator = os.walk(directory, followlinks=False)
        else:
            iterator = ((str(directory), [], [p.name for p in directory.iterdir()]),)
        for current, dirs, files in iterator:
            self._check_stop()
            base = Path(current)
            for name in sorted(dirs + files):
                child = base / name
                if self._is_reparse_point(child):
                    continue
                try:
                    resolved = child.resolve(strict=True)
                    resolved.relative_to(self._root)
                    info = resolved.stat()
                except (OSError, ValueError):
                    continue
                result.append({
                    "path": self._relative(resolved, self._root),
                    "kind": "directory" if stat_module.S_ISDIR(info.st_mode) else "file",
                    "size_bytes": int(info.st_size) if stat_module.S_ISREG(info.st_mode) else None,
                    "modified_at": int(info.st_mtime),
                })
                if len(result) >= limit:
                    self._audit("list", relative_dir or ".", "success", {"items": len(result), "recursive": recursive})
                    return result
        self._audit("list", relative_dir or ".", "success", {"items": len(result), "recursive": recursive})
        return result

    def stat(self, relative_path: str) -> dict[str, Any]:
        self._begin()
        path = self._resolve(relative_path, must_exist=True)
        self._ensure_safe_tree(path)
        info = path.stat()
        result = {
            "path": self._relative(path, self._root),
            "kind": "directory" if path.is_dir() else "file",
            "size_bytes": int(info.st_size),
            "modified_at": int(info.st_mtime),
            "is_file": path.is_file(),
            "is_directory": path.is_dir(),
        }
        self._audit("stat", relative_path, "success", {"kind": result["kind"], "size_bytes": result["size_bytes"]})
        return result

    def read(self, relative_path: str) -> dict[str, Any]:
        self._begin()
        path = self._resolve(relative_path, must_exist=True)
        self._ensure_safe_tree(path)
        if not path.is_file():
            raise FileSandboxError("Read target must be a regular file")
        size = path.stat().st_size
        if size > self.MAX_FILE_BYTES:
            raise FileSandboxError(f"File exceeds the {self.MAX_FILE_BYTES}-byte read limit")
        self._check_stop()
        data = path.read_bytes()
        result = {
            "path": self._relative(path, self._root),
            "size_bytes": len(data),
            "encoding": "base64",
            "content_base64": base64.b64encode(data).decode("ascii"),
        }
        self._audit("read", relative_path, "success", {"size_bytes": len(data)})
        return result

    def write(self, relative_path: str, content_base64: str, *, overwrite: bool = False) -> dict[str, Any]:
        self._begin()
        path = self._resolve(relative_path)
        if not isinstance(content_base64, str) or len(content_base64) > ((self.MAX_FILE_BYTES + 2) // 3) * 4 + 8:
            raise FileSandboxError("Base64 content is invalid or exceeds the file size limit")
        if not isinstance(overwrite, bool):
            raise FileSandboxError("overwrite must be boolean")
        try:
            data = base64.b64decode(content_base64, validate=True)
        except (ValueError, base64.binascii.Error) as exc:
            raise FileSandboxError("File content must be valid base64") from exc
        if len(data) > self.MAX_FILE_BYTES:
            raise FileSandboxError("File exceeds the configured write limit")
        if path.exists() and not overwrite:
            raise FileSandboxError("Target exists; explicit overwrite is required")
        path.parent.mkdir(parents=True, exist_ok=True)
        path = self._resolve(relative_path)
        if path.exists() and not overwrite:
            raise FileSandboxError("Target exists; explicit overwrite is required")
        temporary = path.with_name(path.name + ".neurocore-tmp")
        try:
            with temporary.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            self._check_stop()
            os.replace(temporary, path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        self._audit("write", relative_path, "success", {"size_bytes": len(data), "overwritten": overwrite})
        return {"path": self._relative(path, self._root), "size_bytes": len(data), "overwritten": overwrite}

    def mkdir(self, relative_path: str, *, parents: bool = False) -> dict[str, Any]:
        self._begin()
        path = self._resolve(relative_path)
        path.mkdir(parents=parents, exist_ok=False)
        self._resolve(relative_path, must_exist=True)
        self._audit("mkdir", relative_path, "success")
        return {"path": self._relative(path, self._root), "created": True}

    def delete(self, relative_path: str, *, recursive: bool = False) -> dict[str, Any]:
        self._begin()
        path = self._resolve(relative_path, must_exist=True)
        self._ensure_safe_tree(path)
        if path.is_dir():
            if any(path.iterdir()) and not recursive:
                raise FileSandboxError("Directory is not empty; recursive=true is required")
            if recursive:
                shutil.rmtree(path)
            else:
                path.rmdir()
        else:
            path.unlink()
        self._audit("delete", relative_path, "success", {"recursive": recursive})
        return {"path": relative_path, "deleted": True}

    def copy(self, source: str, destination: str, *, overwrite: bool = False) -> dict[str, Any]:
        self._begin()
        src = self._resolve(source, must_exist=True)
        dst = self._resolve(destination)
        self._ensure_safe_tree(src)
        if dst.exists() and not overwrite:
            raise FileSandboxError("Destination exists; explicit overwrite is required")
        if dst.exists():
            self.delete(destination, recursive=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        self._check_stop()
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=False)
        else:
            shutil.copy2(src, dst)
        self._resolve(destination, must_exist=True)
        self._audit("copy", source, "success", {"destination": destination})
        return {"source": source, "destination": destination, "copied": True}

    def move(self, source: str, destination: str, *, overwrite: bool = False) -> dict[str, Any]:
        self._begin()
        src = self._resolve(source, must_exist=True)
        dst = self._resolve(destination)
        self._ensure_safe_tree(src)
        if dst.exists() and not overwrite:
            raise FileSandboxError("Destination exists; explicit overwrite is required")
        if dst.exists():
            self.delete(destination, recursive=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        self._check_stop()
        shutil.move(str(src), str(dst))
        self._resolve(destination, must_exist=True)
        self._audit("move", source, "success", {"destination": destination})
        return {"source": source, "destination": destination, "moved": True}

    def rename(self, relative_path: str, new_name: str, *, overwrite: bool = False) -> dict[str, Any]:
        if not isinstance(new_name, str) or not new_name.strip() or new_name in {".", ".."} or any(ch in new_name for ch in ("/", "\\", "\x00")):
            raise FileSandboxError("new_name must be one safe path segment")
        source = self._resolve(relative_path, must_exist=True)
        destination = source.with_name(new_name)
        relative_destination = self._relative(destination, self._root)
        result = self.move(relative_path, relative_destination, overwrite=overwrite)
        self._audit("rename", relative_path, "success", {"new_path": relative_destination})
        return result
