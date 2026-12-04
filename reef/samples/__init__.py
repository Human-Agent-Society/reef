"""Samples: the classes that decide which records Reef trains on, and turn them into samples.

Reef reuses records in a pipeline of two steps::

    record ─► samples ─► sample ─► jobs ─► job data

This package reads records and makes samples. A sample is a ``Sample``: a ``TrajectorySample`` that trains
directly, or a ``TaskSample`` that the algorithm rolls out. A recipe's ``Jobs`` (``reef.train.sample2job``) shapes
the samples into job data, and ``reef.control.trainers.pipeline.TrainingPipeline`` drives both stages.

Entry point: ``Samples`` in ``base.py``.

* Each training pipeline has one samples class: the class that the recipe names in its attribute ``samples``, or
  the one the deployment's ``pipeline.samples`` names, built with ``from_config``. A recipe writes only that class.
* Each base of ``Samples`` names its stage (``Samples.make_stage``), a ``SampleStage`` that Reef runs: the pipeline
  pushes every record to it (``push``). The stage collects the records that train together into ``RecordSet``
  values and forms each one (``form``). No record is in two record sets. ``form`` asks the samples class for the
  set's samples (``Samples.make_samples``) and holds them in a ``RecordSetUnit``, the record sets that train
  together, until the unit is ready. The pipeline takes the ready units with their samples (``take_ready_units``),
  stores the samples, and the stage ends the unit (``consume``). The stage never calls the pipeline.
* Before sample creation, ``form`` rejects any set containing an incomplete inference
  (``reef.core.errors.inference_incomplete``): an engine abort, or a stream whose delivery did not complete. This
  includes report references. Replay applies the same check; stored response data stays unchanged.
* Every samples class decides when its stored samples go stale (``Samples.is_stale``). It is the only place where
  Reef compares the artifact that produced training data with the artifacts that the scenario served. The samples
  service asks it and marks the stale samples in the store; control's automatic jobs leave them out. The default
  is on-policy; a class whose method accepts a bounded lag, or none, overrides it.

Samples classes, each with its stage:

* ``NoSamples`` (``base.py``, ``NoStage``): the default of a pipeline that trains nothing.
* ``TrajectorySamples`` (``trajectories.py``, ``TrajectoryStage``): each trajectory that ended without a report, after
  ``trajectory_idle_seconds`` without a continuing call, into one ATIF trajectory sample. A method without reports
  extends it.
* ``ReportSamples`` (``reports.py``, ``ReportStage``): one valid report and the calls of the trajectories that it scores into one
  sample, alone or in groups. A report references the last call of each trajectory; the stage expands it to the
  trajectory's calls (``reef.core.trajectory.index``). The default sample is the trajectory with the report's score;
  a recipe overrides ``make_sample``, and its ``ReportGrouping`` decides which reports train and how they form
  groups.
* ``JudgedSamples`` (``judging.py``, ``JudgedStage``): records that a model judges on a background worker after later traffic
  completes them, one sample each. A recipe's ``RecordJudging`` holds the correlation and the judge.
* ``InferenceRecordSamples`` (``base.py``, ``InferenceRecordStage``): one set per inference record.
* ``TraceSamples`` and ``InferenceSamples`` (``traces.py``): the requests a session sent, as served, into one trace
  sample for harness evolution, with the reported score or unscored.
* ``DistillSamples`` (``distill.py``): one report into one distillation sample, the student's sample plus the
  teacher sequence. ``TeacherRenderer`` renders the teacher's request with the served model's chat template.
* ``SFTSamples`` (``sft.py``): the samples class of the built-in SFT recipe (``reef.recipe.sft``): one report into
  the recorded request with its target response.
* ``GeneratedTaskSamples`` (subpackage ``generated_tasks``): the samples class of the built-in generated-task recipe
  (``reef.recipe.generated_tasks``): new Harbor tasks from a description and, optionally, from recorded sessions.
  Its stage gives each published train task to the pipeline (``made_samples``), which stores it as a sample; the
  training component rolls the tasks out.

Values and shared parts:

* ``RecordSet`` and ``RecordSetUnit`` (``sets.py``): the records whose samples are made together, and the record
  sets whose samples the pipeline stores as one group, which trains together.
* ``ServedArtifacts`` and ``lags_behind`` (``staleness.py``): the artifacts that the scenario served, and whether
  training data lags more than a given number of them behind the served one.
* ``SampleAssembly`` (``assembly.py``): a report and its inference records into one policy sample, or one
  multi-turn sample. ``samples.py``: readers of recorded inferences and the policy sample builders.

The subpackage ``generator``, which this module does not import, is the generator process. It runs the slow steps
that need containers (the designer prompt, the authoring rules, the oracle check, and the task rollouts) in a
process beside the Reef server.

The subpackage ``generated_tasks`` holds ``GeneratedTaskSamples``, the task generator contract, the generation
runner, the training pool and the task results. It also reads and writes the scenario's task store
(``reef.storage``).

The modules in this directory depend only on ``reef.core``, ``reef.execution.jobs``
and ``reef.samples.context``. Thus the trainer can use them without the generator.
"""

from reef.samples.base import (
    InferenceRecordSamples,
    InferenceRecordStage,
    NoSamples,
    NoStage,
    ReadyUnit,
    Record2Sample,
    SampleResult,
    Samples,
    SampleStage,
    SampleStatus,
)
from reef.samples.judging import JudgedSamples, JudgedSet, JudgedStage, RecordJudging
from reef.samples.reports import (
    GroupDecision,
    ReportCandidate,
    ReportContext,
    ReportGrouping,
    ReportSamples,
    ReportSet,
    ReportStage,
    SkippedReport,
)
from reef.samples.sets import RecordSet, RecordSetUnit, SingleRecordSet, SingleSetUnit
from reef.samples.trajectories import TrajectorySamples, TrajectorySet, TrajectorySettings, TrajectoryStage

__all__ = [
    "GroupDecision",
    "InferenceRecordSamples",
    "InferenceRecordStage",
    "JudgedSamples",
    "JudgedSet",
    "JudgedStage",
    "NoSamples",
    "NoStage",
    "ReadyUnit",
    "Record2Sample",
    "RecordJudging",
    "RecordSet",
    "RecordSetUnit",
    "ReportCandidate",
    "ReportContext",
    "ReportGrouping",
    "ReportSamples",
    "ReportSet",
    "ReportStage",
    "SampleResult",
    "SampleStage",
    "SampleStatus",
    "Samples",
    "SingleRecordSet",
    "SingleSetUnit",
    "SkippedReport",
    "TrajectorySamples",
    "TrajectorySet",
    "TrajectorySettings",
    "TrajectoryStage",
]
