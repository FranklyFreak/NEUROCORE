import unittest

from neurocore.tools.restricted_sandbox import RestrictedSandbox, SandboxError


class RestrictedSandboxTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = RestrictedSandbox()

    def test_runs_bounded_calculations_and_loops(self):
        result = self.sandbox.execute(
            "total = 0\nfor value in range(5):\n    total += value\nprint(total)"
        )
        self.assertEqual(result["output"], "10")
        self.assertEqual(result["variables"]["total"], 10)
        self.assertEqual(result["execution_mode"], "restricted_ast_interpreter")
        self.assertFalse(result["is_os_isolated"])

    def test_supports_data_transformations(self):
        result = self.sandbox.execute(
            "values = [3, 1, 2]\nordered = sorted(values)\nprint(sum(ordered))"
        )
        self.assertEqual(result["output"], "6")

    def test_rejects_imports_attributes_and_file_access(self):
        for source in (
            "import os",
            "x = (1).__class__",
            "open('secret.txt')",
            "().__class__.__mro__",
            "exec('print(1)')",
        ):
            with self.subTest(source=source):
                with self.assertRaises(SandboxError):
                    self.sandbox.execute(source)

    def test_rejects_while_and_function_definitions(self):
        with self.assertRaises(SandboxError):
            self.sandbox.execute("while True:\n    pass")
        with self.assertRaises(SandboxError):
            self.sandbox.execute("def f():\n    return 1")

    def test_enforces_loop_and_source_limits(self):
        with self.assertRaises(SandboxError):
            self.sandbox.execute("for x in range(1001):\n    print(x)")
        with self.assertRaises(SandboxError):
            self.sandbox.execute("x = 1\n" * 10001)


if __name__ == "__main__":
    unittest.main()
