import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.deploy import apply_run


class ApplyRunTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        root = Path(workspace.name)
        self.run_dir = root / "run"
        self.models_dir = root / "live" / "models"
        self.results_dir = root / "live" / "results"
        (self.run_dir / "models").mkdir(parents=True)
        (self.run_dir / "results").mkdir()
        (self.run_dir / "models" / "best_model.keras").write_bytes(b"updated model")
        (self.run_dir / "results" / "results.csv").write_bytes(b"updated results")

    def test_promotes_artifacts_into_fresh_destinations(self):
        installed = apply_run(self.run_dir, self.models_dir, self.results_dir)

        model = self.models_dir / "best_model.keras"
        results = self.results_dir / "results.csv"
        self.assertCountEqual(installed, [str(model), str(results)])
        self.assertEqual(model.read_bytes(), b"updated model")
        self.assertEqual(results.read_bytes(), b"updated results")

    def test_replaces_previous_model_format_and_keeps_metadata(self):
        self.models_dir.mkdir(parents=True)
        (self.models_dir / "best_model.joblib").write_bytes(b"previous model")
        (self.run_dir / "models" / "best_model.json").write_text('{"name": "Neural Network"}')

        apply_run(self.run_dir, self.models_dir, self.results_dir)

        self.assertEqual(
            {entry.name for entry in self.models_dir.iterdir()},
            {"best_model.keras", "best_model.json"},
        )

    def test_failed_copy_keeps_live_files_and_discards_partial_staging(self):
        self.models_dir.mkdir(parents=True)
        self.results_dir.mkdir()
        model = self.models_dir / "best_model.joblib"
        model.write_bytes(b"previous model")
        results = self.results_dir / "results.csv"
        results.write_bytes(b"previous results")
        copy = shutil.copy2

        def fail_during_results_copy(source, destination):
            if source.name == "results.csv":
                destination.write_bytes(b"partial copy")
                raise OSError("copy interrupted")
            return copy(source, destination)

        with patch("src.deploy.shutil.copy2", side_effect=fail_during_results_copy):
            with self.assertRaisesRegex(OSError, "copy interrupted"):
                apply_run(self.run_dir, self.models_dir, self.results_dir)

        self.assertEqual(list(self.models_dir.iterdir()), [model])
        self.assertEqual(list(self.results_dir.iterdir()), [results])
        self.assertEqual(model.read_bytes(), b"previous model")
        self.assertEqual(results.read_bytes(), b"previous results")
