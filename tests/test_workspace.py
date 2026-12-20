"""Security boundary tests for the scoped text workspace."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from neurocore.tools.workspace import WorkspaceService, WorkspaceError


class WorkspaceServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name) / "workspace"
        self.workspace = WorkspaceService(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_write_read_and_list_text_files_inside_workspace(self):
        result = self.workspace.write_text("project/README.md", "# Demo\n")
        self.assertEqual(result["path"], "project/README.md")
        self.assertEqual(self.workspace.read_text("project/README.md"), "# Demo\n")
        files = self.workspace.list_files()
        self.assertEqual([item["path"] for item in files], ["project/README.md"])

    def test_workspace_scan_skips_git_and_dependency_directories(self):
        (self.root / ".git").mkdir()
        (self.root / ".git" / "config.py").write_text("private", encoding="utf-8")
        (self.root / "node_modules" / "package").mkdir(parents=True)
        (self.root / "node_modules" / "package" / "index.js").write_text("vendor", encoding="utf-8")
        self.workspace.write_text("src/main.py", "print('ok')")
        paths = [item["path"] for item in self.workspace.list_files()]
        self.assertEqual(paths, ["src/main.py"])

    def test_existing_file_requires_explicit_overwrite(self):
        self.workspace.write_text("notes.txt", "first")
        with self.assertRaises(WorkspaceError):
            self.workspace.write_text("notes.txt", "second")
        self.workspace.write_text("notes.txt", "second", overwrite=True)
        self.assertEqual(self.workspace.read_text("notes.txt"), "second")

    def test_rejects_path_traversal_absolute_paths_and_non_text_extensions(self):
        for path in ("../outside.txt", str(self.root.parent / "outside.txt"), "code.exe", ".env"):
            with self.subTest(path=path):
                with self.assertRaises(WorkspaceError):
                    self.workspace.write_text(path, "blocked")

    def test_rejects_sensitive_files_and_oversized_content(self):
        with self.assertRaises(WorkspaceError):
            self.workspace.read_text(".env")
        with self.assertRaises(WorkspaceError):
            self.workspace.write_text("large.txt", "x" * (self.workspace.MAX_TEXT_BYTES + 1))

    def test_user_selected_workspace_root_persists_across_service_restart(self):
        config = Path(self.temp.name) / "workspace_root.txt"
        selected = Path(self.temp.name) / "selected-project"
        selected.mkdir()
        service = WorkspaceService(self.root, config_path=config)
        self.assertEqual(service.configure_root(selected), selected.resolve())
        service.write_text("README.md", "selected root")
        restored = WorkspaceService(self.root, config_path=config)
        self.assertEqual(restored.root, selected.resolve())
        self.assertEqual(restored.read_text("README.md"), "selected root")

    def test_filesystem_root_cannot_be_selected_as_workspace(self):
        with self.assertRaises(WorkspaceError):
            self.workspace.configure_root(Path(self.root.anchor))

    def test_rejects_symlink_escape_when_supported(self):
        outside = Path(self.temp.name) / "outside.txt"
        outside.write_text("private", encoding="utf-8")
        link = self.root / "escape.txt"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("Symbolic links are unavailable in this environment")
        with self.assertRaises(WorkspaceError):
            self.workspace.read_text("escape.txt")
        with self.assertRaises(WorkspaceError):
            self.workspace.write_text("escape.txt", "overwrite", overwrite=True)


if __name__ == "__main__":
    unittest.main()
