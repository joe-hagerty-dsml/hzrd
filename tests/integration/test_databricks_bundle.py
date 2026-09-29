"""Phase D5: the bundle's foundation jobs are well-formed and point at real files.

A Databricks bundle fails at deploy time, on someone else's machine, often
hours after the change that broke it. These checks are cheap and local: every
task's ``python_file`` resolves to a script that exists, every ``depends_on``
names a task in the same job, and the daily-core DAG matches the build order in
docs/architecture/run_order.md.

What this cannot check is that the jobs produce correct tables - the
``jobs/run_foundation_*.py`` scripts are development harnesses that synthesize
their inputs from the mock generators rather than reading silver, which the
bundle comments say plainly.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
BUNDLE = REPO / "databricks.yml"

#: Step 3c..3h from docs/architecture/run_order.md: each engine and the engine
#: it must not start before. Terrain (3a) and climatology (3b) are separate jobs.
EXPECTED_DAILY_CHAIN = [
    ("forecast_translation", None),
    ("energy_balance", "forecast_translation"),
    ("moisture", "energy_balance"),
    ("phase", "moisture"),
    ("hydrology", "phase"),
    ("soil_state", "hydrology"),
]

FOUNDATION_JOBS = (
    "foundation_static",
    "foundation_climatology_rebuild",
    "foundation_daily_core",
)


@pytest.fixture(scope="module")
def bundle():
    return yaml.safe_load(BUNDLE.read_text())


@pytest.fixture(scope="module")
def jobs(bundle):
    return bundle["resources"]["jobs"]


def _workspace_relative(path: str) -> Path:
    """Map a ``/Workspace/${workspace.root_path}/x`` path back to the repo."""
    stripped = re.sub(r"^/Workspace/\$\{workspace\.root_path\}/", "", path)
    return REPO / stripped


@pytest.mark.integration
class TestBundleParses:
    def test_the_bundle_is_valid_yaml_with_the_expected_shape(self, bundle) -> None:
        assert bundle["bundle"]["name"] == "hazard-platform"
        assert "jobs" in bundle["resources"]
        assert set(bundle["targets"]) >= {"dev", "staging", "prod"}

    @pytest.mark.parametrize("job", FOUNDATION_JOBS)
    def test_the_foundation_jobs_are_present(self, jobs, job) -> None:
        """Phase D5's actual deliverable.

        Before this, the bundle shipped only generate_mock_data and
        run_etl_pipeline - the eight foundation engines had job scripts in
        jobs/ but no way to schedule them.
        """
        assert job in jobs, f"{job} missing from the bundle"
        assert jobs[job].get("tasks"), f"{job} has no tasks"


@pytest.mark.integration
class TestEveryTaskPointsAtSomethingReal:
    def test_referenced_python_files_exist(self, jobs) -> None:
        missing = []
        for name, job in jobs.items():
            for task in job.get("tasks", []):
                spec = task.get("spark_python_task")
                if not spec:
                    continue
                target = _workspace_relative(spec["python_file"])
                if not target.is_file():
                    missing.append(f"{name}/{task['task_key']} -> {target}")
        assert not missing, f"tasks point at files that do not exist: {missing}"

    def test_referenced_configs_exist(self, jobs) -> None:
        missing = []
        for name, job in jobs.items():
            for task in job.get("tasks", []):
                spec = task.get("spark_python_task") or task.get("python_wheel_task")
                for param in spec.get("parameters", []):
                    if not isinstance(param, str) or "/configs/" not in param:
                        continue
                    target = _workspace_relative(param)
                    if not target.is_file():
                        missing.append(f"{name}/{task['task_key']} -> {target}")
        assert not missing, f"tasks reference configs that do not exist: {missing}"

    def test_every_task_declares_a_cluster_and_the_wheel(self, jobs) -> None:
        for name, job in jobs.items():
            for task in job.get("tasks", []):
                key = f"{name}/{task['task_key']}"
                assert task.get("new_cluster"), f"{key} has no cluster"
                assert task.get("libraries"), f"{key} does not install the wheel"


@pytest.mark.integration
class TestTaskGraph:
    def test_depends_on_only_names_tasks_in_the_same_job(self, jobs) -> None:
        for name, job in jobs.items():
            keys = {t["task_key"] for t in job.get("tasks", [])}
            for task in job.get("tasks", []):
                for dep in task.get("depends_on", []) or []:
                    assert dep["task_key"] in keys, (
                        f"{name}/{task['task_key']} depends on "
                        f"{dep['task_key']}, which is not a task in this job"
                    )

    def test_the_daily_core_matches_the_documented_build_order(self, jobs) -> None:
        """The DAG is a physics ordering, not a preference.

        Energy balance needs forecast forcing, moisture needs energy, phase
        needs moisture, hydrology needs phase, soil state needs hydrology.
        Reordering these silently feeds an engine a stale upstream.
        """
        tasks = {t["task_key"]: t for t in jobs["foundation_daily_core"]["tasks"]}
        assert set(tasks) == {name for name, _ in EXPECTED_DAILY_CHAIN}
        for engine, required in EXPECTED_DAILY_CHAIN:
            deps = {
                d["task_key"] for d in (tasks[engine].get("depends_on") or [])
            }
            if required is None:
                assert not deps, f"{engine} should start the chain, got {deps}"
            else:
                assert required in deps, (
                    f"{engine} must depend on {required}; got {deps or 'nothing'}"
                )

    def test_the_graph_is_acyclic(self, jobs) -> None:
        for name, job in jobs.items():
            edges = {
                t["task_key"]: {d["task_key"] for d in (t.get("depends_on") or [])}
                for t in job.get("tasks", [])
            }
            seen, stack = set(), set()

            def visit(node: str) -> None:
                if node in stack:
                    raise AssertionError(f"cycle in {name} at {node}")
                if node in seen:
                    return
                stack.add(node)
                for parent in edges.get(node, ()):
                    visit(parent)
                stack.discard(node)
                seen.add(node)

            for task_key in edges:
                visit(task_key)
