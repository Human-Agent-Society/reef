"""A recipe whose stage classes come from uploaded code, a recipe source (RFC #1861 step 2, Part D): control keeps
the source's bytes and never imports its classes; the recipe process and a sample worker unpack and import them."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from tests.support.recipe_sources import tar_gz

from reef.control.recipe.channel import RecipeFailedError
from reef.control.recipe.host import HostedSampleWorkers, InProcessHost, SubprocessHost, recipe_host
from reef.control.recipe.sources import (
    MAX_SOURCE_BYTES,
    DirectorySources,
    RecipeSourceError,
    RecipeSourceNotFoundError,
    source_digest,
    unpack_source,
)
from reef.control.recipe.stages import NamedStage, PipelineSettings, PipelineSpec, staleness_rule
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.plugins import PluginConfigError
from reef.core.work.samples import SampleWork, SetToMake
from reef.samples.context import PipelineContext
from reef.samples.service.making import SampleMaker, StoredSampleSources
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

#: The package of the tests' source. The test process never imports it.
PACKAGE = "uploaded_recipe_source_pkg"
STAGES = '''
from reef.samples.reports import ReportSamples
from reef.train.jobs.base import NoJobData


class UploadedSamples(ReportSamples):
    """Samples of an uploaded recipe."""


class UploadedTaskJobs(NoJobData):
    """Jobs of an uploaded recipe, every one of them a task job."""

    task_jobs_only = True
'''


SOURCE = tar_gz({f"{PACKAGE}/__init__.py": b"", f"{PACKAGE}/stages.py": STAGES.encode()})
DIGEST = source_digest(SOURCE)


def source_stages(samples: str = "UploadedSamples", jobs: str = "UploadedTaskJobs") -> PipelineSettings:
    return PipelineSettings.from_setting(
        {
            "source": {"sha256": DIGEST},
            "samples": {"module": f"{PACKAGE}.stages:{samples}"},
            "jobs": {"module": f"{PACKAGE}.stages:{jobs}", "config": {}},
        },
        spec=PipelineSpec(),
        environ={},
    )


@pytest.fixture
def sources(tmp_path: Path) -> DirectorySources:
    kept = DirectorySources(tmp_path / "sources")
    kept.put(DIGEST, SOURCE)
    return kept


@pytest.mark.unit
def test_a_directory_keeps_a_source_by_its_digest_and_refuses_other_bytes(tmp_path: Path) -> None:
    kept = DirectorySources(tmp_path / "sources")
    assert not kept.contains(DIGEST)
    with pytest.raises(RecipeSourceNotFoundError):
        kept.get(DIGEST)
    kept.put(DIGEST, SOURCE)
    kept.put(DIGEST, SOURCE)
    assert kept.contains(DIGEST) and kept.get(DIGEST) == SOURCE
    assert [path.name for path in (tmp_path / "sources").iterdir()] == [f"{DIGEST}.tar.gz"]

    with pytest.raises(RecipeSourceError, match="another SHA-256"):
        kept.put(source_digest(b"other"), SOURCE)
    with pytest.raises(RecipeSourceError, match="64 lowercase hex"):
        kept.put("../escape", SOURCE)
    large = b"x" * (MAX_SOURCE_BYTES + 1)
    with pytest.raises(RecipeSourceError, match="at most"):
        kept.put(source_digest(large), large)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("data", "message"),
    [
        (tar_gz({"pkg/__init__.py": b""}, links={"pkg/link.py": "/etc/passwd"}), "not a file or a directory"),
        (tar_gz({"../escape.py": b""}), "does not unpack"),
        (b"not a tar.gz", "does not unpack"),
    ],
    ids=["link", "parent", "garbage"],
)
def test_a_source_unpacks_only_files_and_directories_inside_its_directory(
    tmp_path: Path, data: bytes, message: str
) -> None:
    with pytest.raises(RecipeSourceError, match=message):
        unpack_source(data, tmp_path / "unpacked")
    assert not (tmp_path / "escape.py").exists()


@pytest.mark.unit
def test_an_absolute_name_of_a_source_unpacks_inside_its_directory(tmp_path: Path) -> None:
    unpack_source(tar_gz({"/pkg/abs.py": b"x = 1"}), tmp_path)
    assert (tmp_path / "pkg" / "abs.py").read_bytes() == b"x = 1"


@pytest.mark.unit
def test_control_keeps_the_stages_of_a_source_as_names_and_imports_nothing() -> None:
    stages = source_stages()

    assert stages.source == DIGEST
    assert stages.samples == NamedStage(f"{PACKAGE}.stages:UploadedSamples", {})
    assert stages.jobs == NamedStage(f"{PACKAGE}.stages:UploadedTaskJobs", {})
    assert staleness_rule(stages) != staleness_rule(
        PipelineSettings.from_setting(None, spec=PipelineSpec(), environ={})
    )
    # A stage without a module stays the recipe's installed class.
    default_jobs = PipelineSettings.from_setting(
        {"source": {"sha256": DIGEST}, "samples": {"module": f"{PACKAGE}.stages:UploadedSamples"}},
        spec=PipelineSpec(),
        environ={},
    )
    assert not isinstance(default_jobs.jobs, NamedStage)
    assert PACKAGE not in sys.modules


@pytest.mark.unit
@pytest.mark.parametrize(
    ("section", "message"),
    [
        ({"source": DIGEST, "samples": {"module": "a.b:C"}}, "must be"),
        ({"source": {"sha256": "abc"}, "samples": {"module": "a.b:C"}}, "64 lowercase hex"),
        ({"source": {"sha256": DIGEST}}, "no stage names a module"),
        ({"source": {"sha256": DIGEST}, "samples": {"module": "no_class"}}, "package.module:ClassName"),
        ({"source": {"sha256": DIGEST}, "samples": {"module": "a.b:C", "extra": 1}}, "unknown key"),
    ],
)
def test_a_pipeline_section_with_a_malformed_source_is_refused(section: dict, message: str) -> None:
    with pytest.raises(PluginConfigError, match=message):
        PipelineSettings.from_setting(section, spec=PipelineSpec(), environ={})


@pytest.mark.unit
def test_control_runs_no_recipe_of_a_source_in_its_own_process() -> None:
    with pytest.raises(PluginConfigError, match="process of its own"):
        InProcessHost().start(source_stages(), PipelineContext("s"))
    with pytest.raises(PluginConfigError, match="process of its own"):
        TrainingPipeline.of(source_stages(), PipelineContext("s"))
    with pytest.raises(PluginConfigError, match="keeps no recipe sources"):
        SubprocessHost().start(source_stages(), PipelineContext("s"))
    assert PACKAGE not in sys.modules


@pytest.mark.unit
def test_a_recipe_process_resolves_a_stored_stage_alongside_uploaded_jobs(sources: DirectorySources) -> None:
    stages = PipelineSettings.from_setting(
        {
            "source": {"sha256": DIGEST},
            "samples": {"module": "reef.samples:NoSamples"},
            "jobs": {"module": f"{PACKAGE}.stages:UploadedTaskJobs"},
        },
        spec=PipelineSpec(),
        environ={},
    )
    channel = SubprocessHost(sources=sources).start(stages, PipelineContext("s"))
    try:
        assert channel.facts.samples_class == "reef.samples.base:NoSamples"
        assert channel.facts.task_jobs_only
    finally:
        channel.close()
    assert PACKAGE not in sys.modules


@pytest.mark.unit
def test_a_recipe_process_imports_the_classes_of_its_source_and_reports_their_facts(
    sources: DirectorySources,
) -> None:
    channel = SubprocessHost(sources=sources).start(source_stages(), PipelineContext("s"))
    try:
        facts = channel.facts
    finally:
        channel.close()

    assert facts.samples_class == f"{PACKAGE}.stages:UploadedSamples"
    assert facts.task_jobs_only is True
    assert PACKAGE not in sys.modules


@pytest.mark.unit
def test_a_recipe_process_refuses_a_class_that_its_source_does_not_have(sources: DirectorySources) -> None:
    with pytest.raises(RecipeFailedError, match="cannot import"):
        SubprocessHost(sources=sources).start(source_stages(jobs="Missing"), PipelineContext("s"))
    other = DirectorySources(sources.directory.parent / "empty")
    with pytest.raises(RecipeSourceNotFoundError):
        SubprocessHost(sources=other).start(source_stages(), PipelineContext("s"))


@pytest.mark.unit
def test_a_sample_worker_builds_a_samples_class_of_a_source(sources: DirectorySources) -> None:
    from tests.samples.test_make_samples import call, report

    storage = SQLiteScenarioStorage()
    session = storage.open("math")
    try:
        for record in (call("i1"), report("r1", "i1", 0.9)):
            session.records.append(record)
        work = SampleWork(
            "weights",
            "",
            f"{PACKAGE}.stages:UploadedSamples",
            {},
            None,
            (SetToMake("r1", "report", ("i1", "r1")),),
            DIGEST,
        )
        assert SampleWork.from_json(work.to_json()) == work
        with pytest.raises(PluginConfigError, match="in its own process"):
            SampleMaker(StoredSampleSources(storage), {}).make("math", work)
        workers = HostedSampleWorkers(SubprocessHost(sources=sources))
        try:
            (made,) = SampleMaker(StoredSampleSources(storage), {}, workers).make("math", work).sets
        finally:
            workers.close()
    finally:
        session.close()
        storage.close()

    assert made.status == "ready"
    assert PACKAGE not in sys.modules


@pytest.mark.unit
def test_the_subprocess_host_names_its_store_of_sources(tmp_path: Path) -> None:
    host = recipe_host(
        {"module": "subprocess", "config": {"sources": {"module": "directory", "config": {"path": str(tmp_path)}}}}
    )
    assert isinstance(host, SubprocessHost) and isinstance(host.sources, DirectorySources)
    assert host.sources.directory == tmp_path
    with pytest.raises(PluginConfigError):
        recipe_host({"module": "subprocess", "config": {"sources": {"module": "directory", "config": {}}}})


@pytest.mark.unit
def test_the_recipe_host_runs_the_recipes_of_the_deployment_s_store(tmp_path: Path, sources: DirectorySources) -> None:
    own = {"module": "directory", "config": {"path": str(tmp_path / "own")}}
    for config in ({}, {"sources": own}):
        # Control puts each upload in the deployment's store, so this one also holds when the host names another.
        host = recipe_host({"module": "subprocess", "config": config}, sources)
        assert isinstance(host, SubprocessHost) and host.source(DIGEST) == sources.get(DIGEST)
    with pytest.raises(PluginConfigError, match=r"set reef\.recipe-sources"):
        recipe_host("subprocess").source(DIGEST)
    assert isinstance(recipe_host(None, sources), InProcessHost)
