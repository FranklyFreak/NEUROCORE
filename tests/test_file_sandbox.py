"""Security and behavior tests for Chronicle's project-scoped file sandbox."""
import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from neurocore.tools.file_sandbox import FileSandboxService, FileSandboxError


class FileSandboxServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name) / "sandbox"
        self.audit = Path(self.temp.name) / "audit.jsonl"
        self.service = FileSandboxService(self.root, audit_path=self.audit)

    def tearDown(self):
        self.temp.cleanup()

    def test_create_read_and_list_binary_file(self):
        payload = bytes(range(256)) + b"\x00\xff"
        result = self.service.write("assets/blob.bin", base64.b64encode(payload).decode("ascii"))
        self.assertEqual(result["size_bytes"], len(payload))
        read = self.service.read("assets/blob.bin")
        self.assertEqual(base64.b64decode(read["content_base64"]), payload)
        self.assertEqual(read["encoding"], "base64")
        entries = self.service.list_entries("assets")
        self.assertEqual([item["path"] for item in entries], ["assets/blob.bin"])
        self.assertEqual(self.service.stat("assets/blob.bin")["kind"], "file")

    def test_mkdir_copy_move_rename_and_delete(self):
        self.service.mkdir("src")
        self.service.write("src/a.dat", base64.b64encode(b"payload").decode("ascii"))
        self.service.copy("src", "copy")
        self.assertEqual(
            self.service.read("copy/a.dat")["content_text"],
            "payload",
        )
        self.service.move("copy/a.dat", "copy/b.dat")
        self.service.rename("copy/b.dat", "renamed.bin")
        self.assertTrue(self.service.stat("copy/renamed.bin")["is_file"])
        self.service.delete("copy", recursive=True)
        self.assertFalse((self.root / "copy").exists())

    def test_text_write_and_read_preserve_utf8(self):
        self.service.write_text("notes/chronicle.md", "Привет, Хроника")
        result = self.service.read("notes/chronicle.md")
        self.assertEqual(result["encoding"], "utf-8")
        self.assertEqual(result["content_text"], "Привет, Хроника")
        self.assertFalse(result["is_binary"])

    def test_large_text_file_can_be_read_in_bounded_chunks(self):
        content = "A" * 14000
        self.service.write_text("large.txt", content)
        first = self.service.read("large.txt", length_bytes=6000)
        self.assertEqual(first["content_text"], content[:6000])
        self.assertTrue(first["truncated"])
        second = self.service.read(
            "large.txt", offset_bytes=first["next_offset_bytes"], length_bytes=6000,
        )
        self.assertEqual(second["content_text"], content[6000:12000])
        third = self.service.read(
            "large.txt", offset_bytes=second["next_offset_bytes"], length_bytes=6000,
        )
        self.assertEqual(third["content_text"], content[12000:])
        self.assertTrue(third["eof"])

    def test_chunked_utf8_read_rewinds_incomplete_codepoint(self):
        content = "A" * 5999 + "я" + "tail"
        self.service.write_text("utf8-boundary.txt", content)
        first = self.service.read("utf8-boundary.txt", length_bytes=6000)
        self.assertEqual(first["content_text"], "A" * 5999)
        self.assertEqual(first["next_offset_bytes"], 5999)
        second = self.service.read(
            "utf8-boundary.txt", offset_bytes=first["next_offset_bytes"],
        )
        self.assertTrue(second["content_text"].startswith("я"))

    def test_existing_file_requires_explicit_overwrite(self):
        encoded = base64.b64encode(b"first").decode("ascii")
        self.service.write("note.txt", encoded)
        with self.assertRaises(FileSandboxError):
            self.service.write("note.txt", base64.b64encode(b"second").decode("ascii"))
        self.service.write("note.txt", base64.b64encode(b"second").decode("ascii"), overwrite=True)
        self.assertEqual(self.service.read("note.txt")["content_text"], "second")

    def test_rejects_absolute_traversal_and_drive_paths(self):
        for path in ("../outside.txt", "/etc/passwd", "C:\\Windows\\win.ini", "\\\\server\\share\\x", "notes:secret", "CON.txt", "folder. "):
            with self.subTest(path=path):
                with self.assertRaises(FileSandboxError):
                    self.service.stat(path)

    def test_copy_and_move_overwrite_existing_destination(self):
        self.service.write_text("source.txt", "new content")
        self.service.write_text("target.txt", "old content")
        self.service.copy("source.txt", "target.txt", overwrite=True)
        self.assertEqual(self.service.read("target.txt")["content_text"], "new content")
        self.service.write_text("move-target.txt", "old destination")
        self.service.move("source.txt", "move-target.txt", overwrite=True)
        self.assertEqual(self.service.read("move-target.txt")["content_text"], "new content")
        self.assertFalse((self.root / "source.txt").exists())

    def test_refuses_copy_into_itself_and_root_deletion(self):
        self.service.mkdir("parent", parents=True)
        self.service.mkdir("parent/child")
        with self.assertRaises(FileSandboxError):
            self.service.copy("parent", "parent/child/copy")
        with self.assertRaises(FileSandboxError):
            self.service.delete("")

    def test_rejects_symlink_escape_when_supported(self):
        outside = Path(self.temp.name) / "outside.bin"
        outside.write_bytes(b"secret")
        link = self.root / "escape.bin"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("Symbolic links are unavailable in this environment")
        with self.assertRaises(FileSandboxError):
            self.service.read("escape.bin")

    def test_audit_contains_success_and_failure_records(self):
        self.service.mkdir("docs")
        with self.assertRaises(FileSandboxError):
            self.service.stat("../outside")
        records = [line for line in self.audit.read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(len(records), 2)
        self.assertIn('"status": "success"', records[0])
        self.assertIn('"status": "failed"', records[1])

    def test_stop_blocks_operations_until_explicit_reset(self):
        self.service.request_stop()
        with self.assertRaises(FileSandboxError):
            self.service.list_entries()
        self.service.reset_stop()
        self.assertEqual(self.service.list_entries(), [])


if __name__ == "__main__":
    unittest.main()
