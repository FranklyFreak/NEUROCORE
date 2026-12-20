"""Verified ZIP backups for explicitly registered project directories."""
from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


class ProjectBackupError(RuntimeError):
    """Raised when a project backup cannot be created or verified safely."""


class ProjectBackupService:
    COMPONENT_ID = "tools.project_backup"
    MAX_FILES = 5000
    MAX_FILE_BYTES = 50 * 1024 * 1024
    MAX_TOTAL_BYTES = 500 * 1024 * 1024
    EXCLUDED_DIRS = frozenset({
        ".git", ".venv", "venv", "node_modules", "__pycache__",
        ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache",
        "dist", "build", "target",
    })
    BLOCKED_NAMES = frozenset({
        ".env", ".env.local", ".env.production", "credentials.json",
        "secrets.json", "id_rsa", "id_ed25519", "neurocore_backup_manifest.json",
    })
    BLOCKED_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx", ".crt"})

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.config_path = self.data_dir / "registered_projects.json"
        self.backup_dir = self.data_dir / "backups"
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        self._projects = self._load_projects()

    def _load_projects(self) -> dict[str, Path]:
        if not self.config_path.is_file():
            return {}
        try:
            payload = json.loads(self.config_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return {}
            projects: dict[str, Path] = {}
            for name, value in payload.items():
                if not self._valid_name(name) or not isinstance(value, str):
                    continue
                root = Path(value).expanduser().resolve()
                if (
                    root.is_dir()
                    and root != Path(root.anchor)
                    and root != self.data_dir
                    and not self._is_relative_to(root, self.backup_dir)
                ):
                    projects[name] = root
            return projects
        except (OSError, UnicodeError, json.JSONDecodeError):
            return {}

    @staticmethod
    def _valid_name(name: str) -> bool:
        return isinstance(name, str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name))

    def _persist(self) -> None:
        payload = {name: str(root) for name, root in sorted(self._projects.items())}
        temporary = self.config_path.with_name(self.config_path.name + ".tmp")
        try:
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, self.config_path)
        except OSError as exc:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise ProjectBackupError(f"Could not persist project registry: {exc}") from exc

    def register_project(self, name: str, root: Path, *, replace: bool = False) -> dict[str, str]:
        if not self._valid_name(name):
            raise ProjectBackupError("Project name must use 1..64 safe ASCII letters, digits, dot, dash or underscore")
        resolved = Path(root).expanduser().resolve()
        if not resolved.is_dir():
            raise ProjectBackupError("Registered project root must be an existing directory")
        if resolved == Path(resolved.anchor):
            raise ProjectBackupError("A filesystem root cannot be registered as a project")
        if resolved == self.data_dir or self._is_relative_to(resolved, self.backup_dir):
            raise ProjectBackupError("The NEUROCORE data or backup directory cannot be registered as a project")
        if name in self._projects and not replace:
            raise ProjectBackupError("Project name already exists; explicit replacement is required")
        self._projects[name] = resolved
        self._persist()
        return {"name": name, "root": str(resolved)}

    def list_projects(self) -> list[dict[str, str]]:
        return [
            {"name": name, "root": str(root)}
            for name, root in sorted(self._projects.items())
        ]

    @classmethod
    def _blocked_file(cls, path: Path) -> bool:
        name = path.name.casefold()
        return (
            name in cls.BLOCKED_NAMES
            or name.startswith(".env")
            or path.suffix.casefold() in cls.BLOCKED_SUFFIXES
        )

    @staticmethod
    def _is_relative_to(path: Path, parent: Path) -> bool:
        try:
            path.relative_to(parent)
            return True
        except ValueError:
            return False

    def _collect_files(self, root: Path) -> list[Path]:
        files: list[Path] = []
        data_dir_inside_project = self._is_relative_to(self.data_dir, root)
        for current_dir, dirnames, filenames in os.walk(root, followlinks=False):
            base = Path(current_dir)
            dirnames[:] = [
                name for name in dirnames
                if name.casefold() not in self.EXCLUDED_DIRS
                and not (base / name).is_symlink()
                and not (
                    data_dir_inside_project
                    and self._is_relative_to((base / name).resolve(), self.data_dir)
                )
            ]
            for name in sorted(filenames):
                path = base / name
                if path.is_symlink() or self._blocked_file(path):
                    continue
                try:
                    resolved = path.resolve()
                    resolved.relative_to(root)
                    if data_dir_inside_project and self._is_relative_to(resolved, self.data_dir):
                        continue
                    if resolved.is_file():
                        files.append(resolved)
                except (OSError, ValueError):
                    continue
                if len(files) > self.MAX_FILES:
                    raise ProjectBackupError("Project contains more files than the backup limit")
        return sorted(files, key=lambda item: item.relative_to(root).as_posix())

    def backup_project(self, name: str) -> dict[str, Any]:
        root = self._projects.get(name)
        if root is None or root.is_symlink() or not root.is_dir():
            raise ProjectBackupError("Project is not registered or its directory is unavailable")
        if root.resolve() != root:
            raise ProjectBackupError("Registered project root changed through a symbolic link")
        files = self._collect_files(root)
        entries: list[dict[str, Any]] = []
        skipped_files: list[dict[str, str]] = []
        total_size = 0
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_name = f"{name}-{stamp}-{uuid4().hex[:8]}.zip"
        final_path = self.backup_dir / backup_name
        temporary_path = self.backup_dir / (backup_name + ".tmp")

        try:
            with zipfile.ZipFile(
                temporary_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6,
            ) as archive:
                for path in files:
                    size = path.stat().st_size
                    if size > self.MAX_FILE_BYTES:
                        skipped_files.append({
                            "path": path.relative_to(root).as_posix(),
                            "reason": "file_exceeds_per_file_limit",
                        })
                        continue
                    total_size += size
                    if total_size > self.MAX_TOTAL_BYTES:
                        raise ProjectBackupError("Project exceeds the total backup size limit")
                    digest = hashlib.sha256()
                    with path.open("rb") as source:
                        while chunk := source.read(1024 * 1024):
                            digest.update(chunk)
                    relative = path.relative_to(root).as_posix()
                    archive.write(path, arcname=f"{name}/{relative}")
                    entries.append({
                        "path": relative,
                        "size_bytes": size,
                        "sha256": digest.hexdigest(),
                    })
                manifest = {
                    "format": "neurocore-project-backup-v1",
                    "project": name,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "file_count": len(entries),
                    "total_size_bytes": total_size,
                    "files": entries,
                    "skipped_files": skipped_files,
                }
                archive.writestr(
                    f"{name}/NEUROCORE_BACKUP_MANIFEST.json",
                    json.dumps(manifest, ensure_ascii=False, indent=2),
                )
            verification = self._verify_archive(temporary_path)
            if verification["status"] != "verified":
                raise ProjectBackupError(verification.get("reason", "Backup verification failed"))
            os.replace(temporary_path, final_path)
        except Exception as exc:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
            if isinstance(exc, ProjectBackupError):
                raise
            raise ProjectBackupError(f"Project backup failed: {type(exc).__name__}: {exc}") from exc

        return {
            "project": name,
            "backup_name": backup_name,
            "backup_path": str(final_path),
            "file_count": len(entries),
            "total_size_bytes": total_size,
            "skipped_files": skipped_files,
            "sha256": self._sha256_file(final_path),
            "verification": "verified",
        }

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()

    def _verify_archive(self, path: Path) -> dict[str, Any]:
        try:
            if path.stat().st_size > self.MAX_TOTAL_BYTES:
                return {"status": "failed", "reason": "Compressed backup exceeds the size limit"}
            with zipfile.ZipFile(path, "r") as archive:
                infos = archive.infolist()
                if len(infos) > self.MAX_FILES + 1:
                    return {"status": "failed", "reason": "Backup contains too many ZIP members"}
                members = [info.filename for info in infos]
                if len(members) != len(set(members)):
                    return {"status": "failed", "reason": "Backup contains duplicate ZIP members"}
                manifests = [
                    name for name in members
                    if name.endswith("/NEUROCORE_BACKUP_MANIFEST.json")
                ]
                if len(manifests) != 1 or len(Path(manifests[0]).parts) != 2:
                    return {"status": "failed", "reason": "Backup manifest is missing or ambiguous"}
                manifest_info = archive.getinfo(manifests[0])
                if manifest_info.file_size > 1_000_000:
                    return {"status": "failed", "reason": "Backup manifest exceeds the size limit"}
                declared_total = sum(info.file_size for info in infos)
                if declared_total > self.MAX_TOTAL_BYTES + 1_000_000:
                    return {"status": "failed", "reason": "Backup expands beyond the size limit"}
                if any(
                    info.file_size > self.MAX_FILE_BYTES
                    for info in infos if info.filename != manifests[0]
                ):
                    return {"status": "failed", "reason": "Backup contains an oversized file"}
                bad_member = archive.testzip()
                if bad_member:
                    return {"status": "failed", "reason": f"Corrupt ZIP member: {bad_member}"}
                manifest = json.loads(archive.read(manifests[0]).decode("utf-8"))
                if not isinstance(manifest, dict):
                    return {"status": "failed", "reason": "Backup manifest must be a JSON object"}
                if (
                    manifest.get("format") != "neurocore-project-backup-v1"
                    or not self._valid_name(manifest.get("project"))
                    or manifests[0] != f"{manifest.get('project')}/NEUROCORE_BACKUP_MANIFEST.json"
                ):
                    return {"status": "failed", "reason": "Unsupported backup manifest"}
                entries = manifest.get("files", [])
                if (
                    not isinstance(entries, list)
                    or len(entries) > self.MAX_FILES
                    or any(not isinstance(entry, dict) for entry in entries)
                    or not isinstance(manifest.get("file_count"), int)
                    or isinstance(manifest.get("file_count"), bool)
                    or manifest.get("file_count") != len(entries)
                ):
                    return {"status": "failed", "reason": "Backup manifest has an invalid file list"}
                verified_size = 0
                seen_paths: set[str] = set()
                expected_members = {manifests[0]}
                for entry in entries:
                    if not {"path", "size_bytes", "sha256"}.issubset(entry):
                        return {"status": "failed", "reason": "Backup manifest entry is incomplete"}
                    declared_size = entry.get("size_bytes")
                    declared_hash = entry.get("sha256")
                    if (
                        not isinstance(declared_size, int) or isinstance(declared_size, bool)
                        or not 0 <= declared_size <= self.MAX_FILE_BYTES
                        or not isinstance(declared_hash, str)
                        or not re.fullmatch(r"[0-9a-f]{64}", declared_hash)
                    ):
                        return {"status": "failed", "reason": "Invalid size or SHA-256 in backup manifest"}
                    relative = entry.get("path")
                    if not isinstance(relative, str):
                        return {"status": "failed", "reason": "Invalid path in backup manifest"}
                    relative_path = Path(relative)
                    if (
                        relative_path.is_absolute()
                        or ".." in relative_path.parts
                        or not relative
                        or "\\" in relative
                    ):
                        return {"status": "failed", "reason": "Unsafe path in backup manifest"}
                    normalized_relative = relative_path.as_posix()
                    if normalized_relative in seen_paths or normalized_relative == "NEUROCORE_BACKUP_MANIFEST.json":
                        return {"status": "failed", "reason": "Duplicate or reserved path in backup manifest"}
                    seen_paths.add(normalized_relative)
                    member = f"{manifest['project']}/{normalized_relative}"
                    expected_members.add(member)
                    info = archive.getinfo(member)
                    if info.file_size > self.MAX_FILE_BYTES:
                        return {"status": "failed", "reason": f"File exceeds limit: {relative}"}
                    verified_size += info.file_size
                    if verified_size > self.MAX_TOTAL_BYTES:
                        return {"status": "failed", "reason": "Backup exceeds total size limit"}
                    digest = hashlib.sha256()
                    actual_size = 0
                    with archive.open(info, "r") as source:
                        while chunk := source.read(1024 * 1024):
                            actual_size += len(chunk)
                            digest.update(chunk)
                    if actual_size != declared_size:
                        return {"status": "failed", "reason": f"Size mismatch: {relative}"}
                    if digest.hexdigest() != declared_hash:
                        return {"status": "failed", "reason": f"Hash mismatch: {relative}"}
                if (
                    not isinstance(manifest.get("total_size_bytes"), int)
                    or isinstance(manifest.get("total_size_bytes"), bool)
                    or verified_size != manifest.get("total_size_bytes")
                    or set(members) != expected_members
                ):
                    return {"status": "failed", "reason": "Manifest total size or member list does not match archive"}
                return {
                    "status": "verified",
                    "file_count": len(entries),
                    "total_size_bytes": verified_size,
                }
        except (OSError, zipfile.BadZipFile, KeyError, TypeError, ValueError, UnicodeError) as exc:
            return {"status": "failed", "reason": f"{type(exc).__name__}: {str(exc)[:500]}"}

    def verify_backup(self, backup_name: str) -> dict[str, Any]:
        if (
            not isinstance(backup_name, str)
            or Path(backup_name).name != backup_name
            or "/" in backup_name or "\\" in backup_name
        ):
            raise ProjectBackupError("A backup file name, not a path, is required")
        path = (self.backup_dir / backup_name).resolve()
        if not self._is_relative_to(path, self.backup_dir) or not path.is_file() or path.suffix != ".zip":
            raise ProjectBackupError("Backup file is not available")
        return self._verify_archive(path)

    def restore_backup(self, backup_name: str, destination: Path) -> dict[str, Any]:
        """Restore a verified archive into a brand-new directory; never overwrite."""
        verification = self.verify_backup(backup_name)
        if verification.get("status") != "verified":
            raise ProjectBackupError("Backup must pass integrity verification before restore")
        destination_path = Path(destination).expanduser()
        if not destination_path.is_absolute():
            raise ProjectBackupError("Restore destination must be an absolute path")
        parent = destination_path.parent.resolve()
        if not parent.is_dir():
            raise ProjectBackupError("Restore destination parent must already exist")
        target = parent / destination_path.name
        if target.exists() or target.is_symlink():
            raise ProjectBackupError("Restore destination already exists; overwrite is never implicit")
        if target == Path(target.anchor) or self._is_relative_to(target, self.data_dir):
            raise ProjectBackupError("Restore destination cannot be a filesystem root or NEUROCORE data directory")
        archive_path = self.backup_dir / backup_name
        temporary = parent / (target.name + ".restore-" + uuid4().hex)
        try:
            temporary.mkdir(mode=0o700)
            with zipfile.ZipFile(archive_path, "r") as archive:
                manifest_name = next(
                    name for name in archive.namelist()
                    if name.endswith("/NEUROCORE_BACKUP_MANIFEST.json")
                )
                manifest = json.loads(archive.read(manifest_name).decode("utf-8"))
                project_name = manifest["project"]
                for entry in manifest["files"]:
                    relative = Path(entry["path"])
                    if relative.is_absolute() or ".." in relative.parts or "\\" in entry["path"]:
                        raise ProjectBackupError("Unsafe path encountered during restore")
                    member = f"{project_name}/{relative.as_posix()}"
                    output = temporary.joinpath(*relative.parts)
                    output.parent.mkdir(parents=True, exist_ok=True)
                    if output.exists() or output.is_symlink():
                        raise ProjectBackupError("Archive contains a duplicate restore target")
                    with archive.open(member, "r") as source, output.open("xb") as target_file:
                        while chunk := source.read(1024 * 1024):
                            target_file.write(chunk)
            os.replace(temporary, target)
        except Exception as exc:
            import shutil
            shutil.rmtree(temporary, ignore_errors=True)
            if isinstance(exc, ProjectBackupError):
                raise
            raise ProjectBackupError(f"Restore failed: {type(exc).__name__}: {exc}") from exc
        return {
            "status": "restored",
            "backup_name": backup_name,
            "destination": str(target),
            "file_count": verification["file_count"],
            "total_size_bytes": verification["total_size_bytes"],
        }

    def list_backups(self, project: str | None = None) -> list[dict[str, Any]]:
        result = []
        for path in sorted(self.backup_dir.glob("*.zip"), key=lambda item: item.name, reverse=True):
            if path.is_symlink() or not path.is_file():
                continue
            if project and not path.name.startswith(project + "-"):
                continue
            result.append({
                "backup_name": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": self._sha256_file(path),
            })
        return result[:100]
