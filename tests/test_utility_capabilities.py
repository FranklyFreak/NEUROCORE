"""Tests for bounded, deterministic utility capabilities."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from neurocore.tools.json_parser import JSONParser, JSONParseError
from neurocore.tools.system_info import SystemInfoService


class JSONParserTests(unittest.TestCase):
    def test_parses_valid_json_as_data(self):
        parser = JSONParser()
        self.assertEqual(parser.parse('{"name":"Хроника","steps":[1,true,null]}'), {
            "name": "Хроника", "steps": [1, True, None],
        })

    def test_rejects_nonstandard_constants_and_malformed_input(self):
        parser = JSONParser()
        with self.assertRaises(JSONParseError):
            parser.parse('{"value":NaN}')
        with self.assertRaises(JSONParseError):
            parser.parse('{"value":')

    def test_enforces_byte_depth_and_item_limits(self):
        with self.assertRaises(JSONParseError):
            JSONParser(max_bytes=4).parse('"12345"')
        with self.assertRaises(JSONParseError):
            JSONParser(max_depth=2).parse('{"a":{"b":{"c":1}}}')
        with self.assertRaises(JSONParseError):
            JSONParser(max_items=2).parse('{"a":1,"b":2,"c":3}')


class SystemInfoTests(unittest.TestCase):
    def test_returns_basic_diagnostics_without_personal_or_network_identifiers(self):
        with TemporaryDirectory() as temp:
            result = SystemInfoService(Path(temp)).snapshot()
        self.assertIn("system", result["os"])
        self.assertIsInstance(result["cpu_logical_count"], (int, type(None)))
        self.assertIn("total", result["memory_bytes"])
        self.assertFalse(result["privacy"]["hostname_included"])
        self.assertFalse(result["privacy"]["username_included"])
        self.assertFalse(result["privacy"]["environment_variables_included"])
        self.assertFalse(result["privacy"]["network_addresses_included"])
        self.assertNotIn("hostname", result)
        self.assertNotIn("username", result)


if __name__ == "__main__":
    unittest.main()
