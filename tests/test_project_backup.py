"""Project backup tests: explicit registration, secret exclusions and hash verification."""
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile
import unittest

from neurocore.tools.project_backup import ProjectBackupService, ProjectBackupError


class ProjectBackupServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.data_dir = self.base / "neurocore-data"
        self.data_dir.mkdir()
        self.project = self.base / "demo-project"
        self.project.mkdir()
        self.service = ProjectBackupService(self.data_dir)

    def tearDown(self):
        self.temp.cleanup()

    def test_only_registered_project_can_be_backed_up(self):
        with self.assertRaises(ProjectBackupError):
            self.service.backup_project("unknown")
        self.service.register_project("demo", self.project)
        result = self.service.backup_project("demo")
        self.assertEqual(result["verification"], "verified")
        self.assertTrue(Path(result["backup_path"]).is_file())

    def test_backup_excludes_secrets_and_generated_dependency_directories(self):
        (self.project / "src").mkdir()
        (self.project / "src" / "main.py").write_text("print('hello')", encoding="utf-8")
        (self.project / ".env").write_text("TOKEN=secret", encoding="utf-8")
        (self.project / ".git").mkdir()
        (self.project / ".git" / "config").write_text("private", encoding="utf-8")
        (self.project / "node_modules" / "pkg").mkdir(parents=True)
        (self.project / "node_modules" / "pkg" / "index.js").write_text("vendor", encoding="utf-8")
        self.service.register_project("demo", self.project)
        result = self.service.backup_project("demo")
        with zipfile.ZipFile(result["backup_path"]) as archive:
            names = archive.namelist()
            self.assertIn("demo/src/main.py", names)
            self.assertFalse(any(".env" in name for name in names))
            self.assertFalse(any(".git/" in name for name in names))
            self.assertFalse(any("node_modules/" in name for name in names))
        self.assertEqual(self.service.verify_backup(result["backup_name"])["status"], "verified")

    def test_project_registry_persists_and_duplicate_names_need_explicit_replace(self):
        self.service.register_project("demo", self.project)
        with self.assertRaises(ProjectBackupError):
            self.service.register_project("demo", self.base)
        restored = ProjectBackupService(self.data_dir)
        self.assertEqual(restored.list_projects()[0]["root"], str(self.project.resolve()))
        restored.register_project("demo", self.base, replace=True)
        self.assertEqual(restored.list_projects()[0]["root"], str(self.base.resolve()))

    def test_invalid_names_and_neurocore_backup_roots_are_rejected(self):
        with self.assertRaises(ProjectBackupError):
            self.service.register_project("../bad", self.project)
        with self.assertRaises(ProjectBackupError):
            self.service.register_project("data", self.data_dir)
        with self.assertRaises(ProjectBackupError):
            self.service.register_project("backups", self.service.backup_dir)

    def test_backup_hash_verification_detects_modified_payload(self):
        (self.project / "main.py").write_text("print('original')", encoding="utf-8")
        self.service.register_project("demo", self.project)
        result = self.service.backup_project("demo")
        backup_path = Path(result["backup_path"])
        temporary = backup_path.with_suffix(".tampered.zip")
        with zipfile.ZipFile(backup_path, "r") as source, zipfile.ZipFile(temporary, "w") as target:
            for name in source.namelist():
                payload = source.read(name)
                if name == "demo/main.py":
                    payload = b"print('tampered')"
                target.writestr(name, payload)
        temporary.replace(backup_path)
        self.assertEqual(self.service.verify_backup(result["backup_name"])["status"], "failed")

    def test_restore_verified_backup_into_new_directory(self):
        (self.project / "src").mkdir()
        (self.project / "src" / "main.py").write_text("print('restored')", encoding="utf-8")
        self.service.register_project("demo", self.project)
        result = self.service.backup_project("demo")
        destination = self.base / "restored-project"
        restored = self.service.restore_backup(result["backup_name"], destination)
        self.assertEqual(restored["status"], "restored")
        self.assertEqual((destination / "src" / "main.py").read_text(encoding="utf-8"), "print('restored')")
        with self.assertRaises(ProjectBackupError):
            self.service.restore_backup(result["backup_name"], destination)

    def test_backup_verification_rejects_path_arguments(self):
        self.service.register_project("demo", self.project)
        result = self.service.backup_project("demo")
        with self.assertRaises(ProjectBackupError):
            self.service.verify_backup("../" + result["backup_name"])


if __name__ == "__main__":
    unittest.main()
