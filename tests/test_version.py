"""Keep the importable package version aligned with project metadata."""
from __future__ import annotations

from pathlib import Path
import re
import unittest

import neurocore


class VersionConsistencyTests(unittest.TestCase):
    def test_package_version_matches_pyproject(self):
        project_file = Path(__file__).resolve().parents[1] / "pyproject.toml"
        content = project_file.read_text(encoding="utf-8")
        match = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', content)
        self.assertIsNotNone(match, "pyproject.toml must declare a project version")
        self.assertEqual(neurocore.__version__, match.group(1))


if __name__ == "__main__":
    unittest.main()
