"""deploy.py - promote a finished training run (staged in models/runs/<ts>/) to the live models/ + outputs/results/."""
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from src.config import MODELS_DIR, RESULTS_DIR, RUNS_DIR


def _stage(src_dir, staging_dir, dst_dir):
    staged = []
    for source in sorted(src_dir.iterdir()):
        if source.is_file():
            staged_file = staging_dir / source.name
            shutil.copy2(source, staged_file)
            staged.append((staged_file, dst_dir / source.name))
    return staged


def apply_run(run_dir, models_dir=MODELS_DIR, results_dir=RESULTS_DIR):
    """Copy a run's artifacts into the live folders. Returns the list of live files replaced/added."""
    run_dir = Path(run_dir)
    models_dir, results_dir = Path(models_dir), Path(results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Stage both sets on their destination filesystems before replacing any live files.
    with (
        TemporaryDirectory(prefix=".incoming-", dir=models_dir) as model_stage,
        TemporaryDirectory(prefix=".incoming-", dir=results_dir) as result_stage,
    ):
        models = _stage(run_dir / "models", Path(model_stage), models_dir)
        results = _stage(run_dir / "results", Path(result_stage), results_dir)
        for staged_file, destination in models + results:
            os.replace(staged_file, destination)

    best_artifacts = {models_dir / "best_model.joblib", models_dir / "best_model.keras"}
    incoming_best = best_artifacts.intersection(destination for _, destination in models)
    if incoming_best:
        for obsolete in best_artifacts - incoming_best:
            obsolete.unlink(missing_ok=True)

    return [str(destination) for _, destination in models + results]


def discard_run(run_dir):
    shutil.rmtree(run_dir, ignore_errors=True)


def clean_runs(root=RUNS_DIR):
    if Path(root).exists():
        shutil.rmtree(root, ignore_errors=True)
