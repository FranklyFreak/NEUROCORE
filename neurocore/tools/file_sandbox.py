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
from functools import wraps
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any


class FileSandboxError(RuntimeError):
    """Raised when a sandbox operation is invalid or outside its scope."""


def _audit_failures(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:
            path = str(args[0]) if args else "."
            try:
                self._audit(method.__name__, path, "failed", {
                    "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                })
            except Exception:
                pass
            raise
    return wrapped


class FileSandboxService:
    COMPONENT_ID = "tools.file_sandbox"
    MAX_FILE_BYTES = 16 * 1024 * 1024
    MAX_READ_CHUNK_BYTES = 2400
    MAX_LIST_ITEMS = 500
    COPY_CHUNK_BYTES = 1024 * 1024

    def __init__(self, root: Path, *, audit_path: Path | None = None) -> None:
        requested_root = Path(root).expanduser().absolute()
        if self._is_reparse_point(requested_root):
            raise FileSandboxError("Sandbox root cannot be a symbolic link or filesystem reparse point")
        self._root = requested_root.resolve()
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

    def reset_stop(self) -> None:
        """Clear a previous stop only when a new user-initiated operation begins."""
        self._stop.clear()

    def _begin(self) -> None:
        self._check_stop()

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
        for part in parts:
            folded = part.casefold()
            if (
                ":" in part or any(char in part for char in '<>"|?*')
                or any(ord(char) < 32 for char in part)
                or part.endswith((" ", "."))
                or folded.split(".")[0] in {"con", "prn", "aux", "nul"}
                or any(folded.split(".")[0] == f"{prefix}{number}" for prefix in ("com", "lpt") for number in range(1, 10))
            ):
                raise FileSandboxError("Path contains a Windows-reserved or unsafe filename segment")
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
                    self._check_stop()
                    child = base / name
                    if self._is_reparse_point(child):
                        raise FileSandboxError("Operation refused: tree contains a filesystem reparse point")

    @_audit_failures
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
            dirs[:] = [name for name in dirs if not self._is_reparse_point(base / name)]
            for name in sorted(dirs + files):
                self._check_stop()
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

    @_audit_failures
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

    @_audit_failures
    def read(
        self, relative_path: str, *, offset_bytes: int = 0,
        length_bytes: int = MAX_READ_CHUNK_BYTES,
    ) -> dict[str, Any]:
        self._begin()
        path = self._resolve(relative_path, must_exist=True)
        if not path.is_file():
            raise FileSandboxError("Read target must be a regular file")
        if isinstance(offset_bytes, bool) or not isinstance(offset_bytes, int) or offset_bytes < 0:
            raise FileSandboxError("offset_bytes must be a non-negative integer")
        if (
            isinstance(length_bytes, bool) or not isinstance(length_bytes, int)
            or not 1 <= length_bytes <= self.MAX_READ_CHUNK_BYTES
        ):
            raise FileSandboxError(f"length_bytes must be between 1 and {self.MAX_READ_CHUNK_BYTES}")
        size = path.stat().st_size
        if offset_bytes > size:
            raise FileSandboxError("offset_bytes is beyond the end of the file")
        self._check_stop()
        with path.open("rb") as stream:
            stream.seek(offset_bytes)
            data = stream.read(length_bytes)
        next_offset = offset_bytes + len(data)
        result = {
            "path": self._relative(path, self._root),
            "size_bytes": size,
            "offset_bytes": offset_bytes,
        }
        try:
            decoded = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            if (
                exc.reason == "unexpected end of data"
                and exc.end == len(data)
                and offset_bytes + len(data) < size
            ):
                # Keep an incomplete UTF-8 code point for the next chunk.
                decoded = data[:exc.start].decode("utf-8")
                next_offset = offset_bytes + exc.start
                result["encoding"] = "utf-8"
                result["content_text"] = decoded
                result["is_binary"] = False
            else:
                result.update({
                    "encoding": "base64",
                    "content_base64": base64.b64encode(data).decode("ascii"),
                    "is_binary": True,
                })
        else:
            result.update({
                "encoding": "utf-8",
                "content_text": decoded,
                "is_binary": False,
            })
        result.update({
            "next_offset_bytes": next_offset,
            "eof": next_offset >= size,
            "truncated": next_offset < size,
        })
        self._audit(
            "read", relative_path, "success",
            {"offset_bytes": offset_bytes, "bytes_read": len(data), "next_offset_bytes": next_offset, "is_binary": result["is_binary"]},
        )
        return result

    @_audit_failures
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

    @_audit_failures
    def write_text(self, relative_path: str, content: str, *, overwrite: bool = False) -> dict[str, Any]:
        if not isinstance(content, str):
            raise FileSandboxError("Text content must be a string")
        encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
        return self.write(relative_path, encoded, overwrite=overwrite)

    @_audit_failures
    def mkdir(self, relative_path: str, *, parents: bool = False) -> dict[str, Any]:
        self._begin()
        path = self._resolve(relative_path)
        path.mkdir(parents=parents, exist_ok=False)
        self._resolve(relative_path, must_exist=True)
        self._audit("mkdir", relative_path, "success")
        return {"path": self._relative(path, self._root), "created": True}

    def _copy_entry(self, source: Path, destination: Path) -> None:
        self._check_stop()
        if self._is_reparse_point(source):
            raise FileSandboxError("Copy refused: source contains a filesystem reparse point")
        if source.is_dir():
            destination.mkdir()
            for child in source.iterdir():
                self._copy_entry(child, destination / child.name)
            shutil.copystat(source, destination, follow_symlinks=False)
            return
        with source.open("rb") as src, destination.open("xb") as dst:
            while True:
                self._check_stop()
                chunk = src.read(self.COPY_CHUNK_BYTES)
                if not chunk:
                    break
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        shutil.copystat(source, destination, follow_symlinks=False)

    def _delete_entry(self, path: Path) -> None:
        self._check_stop()
        if self._is_reparse_point(path):
            raise FileSandboxError("Delete refused: filesystem reparse points are forbidden")
        if path.is_dir():
            for child in path.iterdir():
                self._delete_entry(child)
            path.rmdir()
        else:
            path.unlink()

    @_audit_failures
    def delete(self, relative_path: str, *, recursive: bool = False) -> dict[str, Any]:
        self._begin()
        path = self._resolve(relative_path, must_exist=True)
        self._ensure_safe_tree(path)
        if path.is_dir():
            if any(path.iterdir()) and not recursive:
                raise FileSandboxError("Directory is not empty; recursive=true is required")
            if recursive:
                self._delete_entry(path)
            else:
                path.rmdir()
        else:
            path.unlink()
        self._audit("delete", relative_path, "success", {"recursive": recursive})
        return {"path": relative_path, "deleted": True}

    def _remove_staged(self, path: Path) -> None:
        if not path.exists():
            return
        if path.is_dir() and not self._is_reparse_point(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)

    def _reserve_backup_name(self, destination: Path) -> Path:
        backup = destination.with_name(destination.name + ".neurocore-backup")
        if backup.exists():
            raise FileSandboxError("A previous operation left a backup path; reconcile it before continuing")
        return backup

    @_audit_failures
    def copy(self, source: str, destination: str, *, overwrite: bool = False) -> dict[str, Any]:
        self._begin()
        src = self._resolve(source, must_exist=True)
        dst = self._resolve(destination)
        self._ensure_safe_tree(src)
        if src == dst or (src.is_dir() and dst.is_relative_to(src)):
            raise FileSandboxError("Source and destination must be distinct; destination cannot be inside source")
        if dst.exists() and not overwrite:
            raise FileSandboxError("Destination exists; explicit overwrite is required")
        if dst.exists():
            self._ensure_safe_tree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        staged = dst.with_name(dst.name + ".neurocore-copytmp")
        if staged.exists():
            raise FileSandboxError("A previous copy staging path exists; reconcile it before continuing")
        backup = None
        try:
            self._copy_entry(src, staged)
            self._check_stop()
            if dst.exists():
                backup = self._reserve_backup_name(dst)
                os.replace(dst, backup)
            try:
                os.replace(staged, dst)
            except Exception:
                if backup is not None and backup.exists() and not dst.exists():
                    os.replace(backup, dst)
                    backup = None
                raise
            if backup is not None:
                self._remove_staged(backup)
            self._resolve(destination, must_exist=True)
        except Exception:
            self._remove_staged(staged)
            raise
        self._audit("copy", source, "success", {"destination": destination, "overwritten": backup is not None})
        return {"source": source, "destination": destination, "copied": True}

    @_audit_failures
    def move(self, source: str, destination: str, *, overwrite: bool = False) -> dict[str, Any]:
        self._begin()
        src = self._resolve(source, must_exist=True)
        dst = self._resolve(destination)
        self._ensure_safe_tree(src)
        if src == dst or (src.is_dir() and dst.is_relative_to(src)):
            raise FileSandboxError("Source and destination must be distinct; destination cannot be inside source")
        if dst.exists() and not overwrite:
            raise FileSandboxError("Destination exists; explicit overwrite is required")
        if dst.exists():
            self._ensure_safe_tree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        backup = None
        if dst.exists():
            backup = self._reserve_backup_name(dst)
            os.replace(dst, backup)
        try:
            self._check_stop()
            os.replace(src, dst)
        except Exception:
            if backup is not None and backup.exists() and not dst.exists():
                os.replace(backup, dst)
            raise
        if backup is not None:
            self._remove_staged(backup)
        self._resolve(destination, must_exist=True)
        self._audit("move", source, "success", {"destination": destination, "overwritten": backup is not None})
        return {"source": source, "destination": destination, "moved": True}

    @_audit_failures
    def rename(self, relative_path: str, new_name: str, *, overwrite: bool = False) -> dict[str, Any]:
        if not isinstance(new_name, str) or not new_name.strip() or new_name in {".", ".."} or any(ch in new_name for ch in ("/", "\\", "\x00")):
            raise FileSandboxError("new_name must be one safe path segment")
        source = self._resolve(relative_path, must_exist=True)
        destination = source.with_name(new_name)
        relative_destination = self._relative(destination, self._root)
        result = self.move(relative_path, relative_destination, overwrite=overwrite)
        self._audit("rename", relative_path, "success", {"new_path": relative_destination})
        return result
