import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from flatbread.config.service import ConfigService, find_project_config


FILENAME = ".test-flatbread.json"


# region layers
class TestConfigServiceLayers(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.home = self.root / "home"
        self.project = self.home / "project"
        self.cwd = self.project / "notebooks"
        self.cwd.mkdir(parents=True)

        self.defaults_path = self.root / "defaults.json"
        self.write(self.defaults_path, {"label": "Totals", "nested": {"a": 1, "b": 2}, "locale": None})

        self._home_patch = mock.patch.object(Path, "home", return_value=self.home)
        self._home_patch.start()
        self._old_cwd = os.getcwd()
        os.chdir(self.cwd)

    def tearDown(self):
        os.chdir(self._old_cwd)
        self._home_patch.stop()
        self._tmp.cleanup()

    def write(self, path, content):
        path.write_text(json.dumps(content))

    def make_service(self):
        return ConfigService(FILENAME, self.defaults_path)

    def test_defaults_only(self):
        service = self.make_service()
        self.assertEqual(service["label"], "Totals")
        self.assertEqual(service.sources, [str(self.defaults_path)])

    def test_read_files_false_skips_user_and_project(self):
        self.write(self.home / FILENAME, {"label": "User"})
        self.write(self.project / FILENAME, {"label": "Project"})
        service = ConfigService(FILENAME, self.defaults_path, read_files=False)
        self.assertEqual(service["label"], "Totals")
        self.assertEqual(service.sources, [str(self.defaults_path)])

    def test_setting_read_files_rereads(self):
        self.write(self.project / FILENAME, {"label": "Project"})
        service = self.make_service()
        service.update_runtime({"nested": {"a": 10}})
        self.assertEqual(service["label"], "Project")
        service.read_files = False
        self.assertEqual(service["label"], "Totals")
        self.assertEqual(service["nested"], {"a": 10, "b": 2})
        service.read_files = True
        self.assertEqual(service["label"], "Project")

    def test_files_merge_in_order(self):
        self.write(self.home / FILENAME, {"label": "User", "nested": {"a": 10}})
        self.write(self.project / FILENAME, {"label": "Project"})
        service = self.make_service()
        self.assertEqual(service["label"], "Project")
        self.assertEqual(service["nested"], {"a": 10, "b": 2})
        self.assertEqual(len(service.sources), 3)

    def test_runtime_overrides_files(self):
        self.write(self.project / FILENAME, {"label": "Project"})
        service = self.make_service()
        service.update_runtime({"nested": {"b": 20}, "label": "Runtime"})
        self.assertEqual(service["label"], "Runtime")
        self.assertEqual(service["nested"], {"a": 1, "b": 20})
        self.assertEqual(service.sources[-1], "runtime")

    def test_runtime_updates_accumulate(self):
        service = self.make_service()
        service.update_runtime({"nested": {"a": 10}})
        service.update_runtime({"nested": {"b": 20}})
        self.assertEqual(service["nested"], {"a": 10, "b": 20})

    def test_reload_keeps_runtime(self):
        service = self.make_service()
        service.update_runtime({"label": "Runtime"})
        service.reload()
        self.assertEqual(service["label"], "Runtime")

    def test_reload_rereads_files(self):
        service = self.make_service()
        self.assertEqual(service["label"], "Totals")
        self.write(self.project / FILENAME, {"label": "Project"})
        self.assertEqual(service["label"], "Totals")
        service.reload()
        self.assertEqual(service["label"], "Project")

    def test_clear_runtime(self):
        service = self.make_service()
        service.update_runtime({"label": "Runtime"})
        service.clear_runtime()
        self.assertEqual(service["label"], "Totals")
        self.assertNotIn("runtime", service.sources)

    def test_runtime_before_load(self):
        service = self.make_service()
        service.update_runtime({"label": "Runtime"})
        self.assertEqual(service["label"], "Runtime")
        self.assertEqual(service["nested"], {"a": 1, "b": 2})

    def test_update_does_not_mutate_loaded_layer(self):
        service = self.make_service()
        service.update_runtime({"nested": {"a": 10}})
        service.clear_runtime()
        self.assertEqual(service["nested"], {"a": 1, "b": 2})

    def test_files_are_read_lazily(self):
        service = self.make_service()
        self.write(self.project / FILENAME, {"label": "Project"})
        self.assertEqual(service["label"], "Project")

    def test_user_config_read_once_from_home(self):
        self.write(self.home / FILENAME, {"label": "User"})
        os.chdir(self.home)
        service = self.make_service()
        self.assertEqual(service["label"], "User")
        self.assertEqual(service.sources, [str(self.defaults_path), str(self.home / FILENAME)])

    def test_get_with_default(self):
        service = self.make_service()
        self.assertIsNone(service.get("missing"))
        self.assertEqual(service.get("missing", "-"), "-")


# region find_project_config
class TestFindProjectConfig(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.home = self.root / "home"
        self._home_patch = mock.patch.object(Path, "home", return_value=self.home)
        self._home_patch.start()
        self._old_cwd = os.getcwd()

    def tearDown(self):
        os.chdir(self._old_cwd)
        self._home_patch.stop()
        self._tmp.cleanup()

    def test_finds_nearest(self):
        outer = self.home / "a"
        inner = outer / "b"
        inner.mkdir(parents=True)
        (outer / FILENAME).write_text("{}")
        (inner / FILENAME).write_text("{}")
        os.chdir(inner)
        self.assertEqual(find_project_config(FILENAME), inner / FILENAME)

    def test_respects_max_levels(self):
        deep = self.home / "a" / "b" / "c"
        deep.mkdir(parents=True)
        (self.home / "a" / FILENAME).write_text("{}")
        os.chdir(deep)
        self.assertEqual(find_project_config(FILENAME, max_levels=2), self.home / "a" / FILENAME)
        self.assertIsNone(find_project_config(FILENAME, max_levels=1))

    def test_stops_at_home(self):
        inner = self.home / "a"
        inner.mkdir(parents=True)
        (self.root / FILENAME).write_text("{}")
        os.chdir(inner)
        self.assertIsNone(find_project_config(FILENAME))


if __name__ == "__main__":
    unittest.main()
