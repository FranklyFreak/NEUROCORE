"""Scoped text workspace. No shell, eval, subprocess, or code execution is exposed."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


class WorkspaceError(RuntimeError):
    """Raised when a workspace operation violates its scope or limits."""


class WorkspaceService:
    COMPONENT_ID = "tools.workspace"
    MAX_TEXT_BYTES = 1_000_000
    MAX_LIST_ITEMS = 500
    ALLOWED_SUFFIXES = frozenset({
        ".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml",
        ".ini", ".cfg", ".csv", ".html", ".css", ".js", ".ts",
        ".xml", ".sql", ".rst",
    })
    BLOCKED_NAMES = frozenset({
        ".env", ".env.local", ".env.production", "credentials.json",
        "secrets.json", "id_rsa", "id_ed25519",
    })
    BLOCKED_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx", ".crt"})
    EXCLUDED_DIRS = frozenset({
        ".git", ".venv", "venv", "node_modules", "__pycache__",
        "dist", "build", "target", ".cache",
    })

    def __init__(self, root: Path, *, config_path: Path | None = None) -> None:
        self._default_root = Path(root).expanduser().resolve()
        self._config_path = Path(config_path).expanduser().resolve() if config_path else None
        self._root = self._load_root()
        self._root.mkdir(parents=True, exist_ok=True)

    def _load_root(self) -> Path:
        if self._config_path is None or not self._config_path.is_file():
            return self._default_root
        try:
            configured = self._config_path.read_text(encoding="utf-8").strip()
            candidate = Path(configured).expanduser().resolve()
            if candidate.is_dir() and candidate != Path(candidate.anchor):
                return candidate
        except (OSError, UnicodeError, ValueError):
            pass
        return self._default_root

    @property
    def root(self) -> Path:
        return self._root

    def configure_root(self, root: Path) -> Path:
        candidate = Path(root).expanduser().resolve()
        if not candidate.exists() or not candidate.is_dir():
            raise WorkspaceError("Selected workspace root must be an existing directory")
        if candidate == Path(candidate.anchor):
            raise WorkspaceError("A filesystem root cannot be used as the workspace")
        if self._config_path is not None:
            self._config_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._config_path.with_name(self._config_path.name + ".tmp")
            try:
                temporary.write_text(str(candidate) + "\\n", encoding="utf-8")
                os.replace(temporary, self._config_path)
            except OSError as exc:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
                raise WorkspaceError(f"Could not persist workspace root: {exc}") from exc
        self._root = candidate
        return self._root

    def _resolve(self, relative_path: str, *, allow_root: bool = False) -> Path:
        if not isinstance(relative_path, str) or not relative_path.strip():
            if allow_root:
                return self._root
            raise WorkspaceError("A relative workspace path is required")
        candidate = Path(relative_path)
        if candidate.is_absolute() or any(part in {"..", ""} for part in candidate.parts):
            raise WorkspaceError("Absolute paths and parent traversal are not allowed")
        resolved = (self._root / candidate).resolve()
        try:
            resolved.relative_to(self._root)
        except ValueError as exc:
            raise WorkspaceError("Path escapes the configured workspace") from exc
        if resolved == self._root and not allow_root:
            raise WorkspaceError("A file path inside the workspace is required")
        return resolved

    @classmethod
    def _validate_text_file(cls, path: Path) -> None:
        name = path.name.casefold()
        if name in cls.BLOCKED_NAMES or name.startswith(".env"):
            raise WorkspaceError("Sensitive configuration files are not accessible")
        if path.suffix.casefold() in cls.BLOCKED_SUFFIXES:
            raise WorkspaceError("Key and certificate files are not accessible")
        if path.suffix.casefold() not in cls.ALLOWED_SUFFIXES:
            raise WorkspaceError("File extension is not in the text workspace allowlist")

    def list_files(self, relative_dir: str = "", *, limit: int = 100) -> list[dict[str, Any]]:
        if not isinstance(limit, int) or not 1 <= limit <= self.MAX_LIST_ITEMS:
            raise ValueError(f"limit must be between 1 and {self.MAX_LIST_ITEMS}")
        directory = self._resolve(relative_dir, allow_root=True)
        if not directory.is_dir():
            raise WorkspaceError("Workspace directory does not exist")
        result: list[dict[str, Any]] = []
        for current_dir, dirnames, filenames in os.walk(directory, followlinks=False):
            base = Path(current_dir)
            dirnames[:] = [
                name for name in dirnames
                if not name.startswith(".")
                and name.casefold() not in self.EXCLUDED_DIRS
                and not (base / name).is_symlink()
            ]
            for name in sorted(filenames):
                if len(result) >= limit:
                    return result
                path = base / name
                if path.is_symlink() or name.startswith("."):
                    continue
                try:
                    self._validate_text_file(path)
                    resolved = path.resolve()
                    resolved.relative_to(self._root)
                    stat = resolved.stat()
                except (WorkspaceError, OSError, ValueError):
                    continue
                result.append({
                    "path": resolved.relative_to(self._root).as_posix(),
                    "size_bytes": int(stat.st_size),
                    "modified_at": int(stat.st_mtime),
                })
        return sorted(result, key=lambda item: item["path"])

    def read_text(self, relative_path: str) -> str:
        path = self._resolve(relative_path)
        self._validate_text_file(path)
        if path.is_symlink() or not path.is_file():
            raise WorkspaceError("Workspace file does not exist or is not a regular file")
        size = path.stat().st_size
        if size > self.MAX_TEXT_BYTES:
            raise WorkspaceError("File exceeds the configured read limit")
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise WorkspaceError(f"Could not read UTF-8 text file: {exc}") from exc

    def write_text(self, relative_path: str, content: str, *, overwrite: bool = False) -> dict[str, Any]:
        path = self._resolve(relative_path)
        self._validate_text_file(path)
        if not isinstance(content, str):
            raise WorkspaceError("File content must be text")
        try:
            encoded = content.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise WorkspaceError("File content contains invalid Unicode") from exc
        if len(encoded) > self.MAX_TEXT_BYTES:
            raise WorkspaceError("File exceeds the configured write limit")
        if path.exists() and not overwrite:
            raise WorkspaceError("File already exists; explicit overwrite is required")
        if path.is_symlink():
            raise WorkspaceError("Writing through symbolic links is not allowed")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Re-resolve after parent creation to guard against path changes.
        path = self._resolve(relative_path)
        if path.exists() and not overwrite:
            raise WorkspaceError("File already exists; explicit overwrite is required")
        temporary = path.with_name(path.name + ".tmp")
        try:
            temporary.write_bytes(encoded)
            os.replace(temporary, path)
        except OSError as exc:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise WorkspaceError(f"Could not write workspace file: {exc}") from exc
        return {
            "path": path.relative_to(self._root).as_posix(),
            "size_bytes": len(encoded),
            "overwritten": bool(overwrite),
        }
