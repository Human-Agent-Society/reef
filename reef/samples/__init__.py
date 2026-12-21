"""Samples: the classes that decide which records Reef trains on, and turn them into samples.

The stage returns ``SampleResult`` from ``reef.protocol.samples``.
Reef reuses records in a pipeline of two steps::

    record ─► samples ─► sample ─► jobs ─► job data

This package reads records and makes samples. A sample is a ``Sample``: a ``TrajectorySample`` that trains
directly, or a ``TaskSample`` that the algorithm rolls out. A recipe's ``Jobs`` (``reef.train.jobs``) shapes
the samples into job data, and ``reef.control.trainers.pipeline.TrainingPipeline`` drives both stages.

Entry point: ``Samples`` in ``base.py``.

* Each training pipeline has one samples class: the class that the recipe names in its attribute ``samples``, or
  the one the deployment's ``pipeline.samples`` names, built with ``from_config``. A recipe writes only that class.
* Each base of ``Samples`` names its stage (``Samples.make_stage``), a ``SampleStage`` that Reef runs: the pipeline
  pushes every record to it (``push``). The stage collects the records that train together into ``RecordSet``
  values and forms each one (``form``). No record is in two record sets. ``form`` asks for the set's samples
  (``Samples.make_samples``) through the stage's ``SampleRequests``: in this process, or later from the samples
  service, which the recipe asks control for (``LaterSampleRequests``): the stage touches no queue. It holds them in a ``RecordSetUnit``, the record sets that train together, until the unit is ready. The pipeline takes the ready units with their samples (``take_ready_units``),
  stores the samples, and the stage ends the unit (``consume``). The stage never calls the pipeline.
* Before sample creation, ``form`` rejects any set containing an incomplete inference
  (``reef.core.errors.inference_incomplete``): an engine abort, or a stream whose delivery did not complete. This
  includes report references. Replay applies the same check; stored response data stays unchanged.
* A sample records where its data came from (``TrajectorySample.artifact_id``, ``policy_sampled``). How old a sample
  may be is the recipe's algorithm's decision (``WeightAlgorithm.max_artifact_lag``): control's trainer compares
  each stored sample with the artifacts that the scenario served (``staleness.lags_behind``) and marks the stale
  ones; control's automatic jobs leave them out. A recipe that trains no weights judges no sample stale.

Samples classes, each with its stage:

* ``NoSamples`` (``base.py``, ``NoStage``): the default of a pipeline that trains nothing.
* ``TrajectorySamples`` (``trajectories.py``, ``TrajectoryStage``): each run that ended without a report into one ATIF
  trajectory sample. The class's end condition (``run_ends_after``) says where a run ends; by default after
  ``trajectory_idle_seconds`` without a continuing call. A class can admit only some calls (``admits``), name the call
  that a call follows when its messages do not (``follows``), and name the call after a run that its sample reads
  (``next_state``), as a judge reads a run's next state. A method without reports extends it.
* ``ReportSamples`` (``reports.py``, ``ReportStage``): one valid report and the calls of the trajectories that it scores into one
  sample, alone or in groups. A report references the last call of each trajectory; the stage expands it to the
  trajectory's calls (``reef.core.trajectory.index``). The default sample is the trajectory with the report's score;
  a recipe overrides ``make_sample``, and its ``ReportGrouping`` decides which reports train and how they form
  groups.
* ``InferenceSamples`` (``traces.py``): a ``TrajectorySamples`` whose every call is its own run: each recorded request,
  as served, into one unscored trace sample, for harness evolution without reports. ``FinishedRunSamples``, in the
  same module, keeps only the calls that end a run with a final reply.
* ``DistillSamples`` (``distill.py``): one report into one distillation sample, the student's sample plus the
  teacher's request (``TeacherRequest``), which the training component renders with the chat template.
  ``DemonstrationSamples`` adds the report's demonstration to the teacher's request, and ``StudentSequenceSamples``
  gives the teacher the student's own sequence.
* ``GridSamples`` (``grid.py``): the reports of one complete sampling grid (``GridRolloutReport``), one sample for
  each rollout; ``reef.train.jobs.grid`` writes each teacher's request from a correct sibling.
* ``TTTDSamples`` (``tttd.py``): TTT-Discover's reports of one complete step (``TTTDGroupedRolloutReport``), one
  sample for each rollout; a step of more than one artifact never trains.
* ``SFTSamples`` (``sft.py``): the samples class of supervised fine-tuning: one report into the recorded request with
  its target response.
* ``ScoredRolloutSamples`` (``scored_rollout.py``): one scored rollout into one trajectory sample that trains by
  itself, with the time of its last call; SAO's examples use it.
* ``GeneratedTaskSamples`` (subpackage ``generated_tasks``): the samples class of the generated-task method: new
  Harbor tasks from a description and, optionally, from recorded sessions.
  Its stage gives each published train task to the pipeline (``made_samples``), which stores it as a sample; the
  training component rolls the tasks out.

Values and shared parts:

* ``RecordSet`` and ``RecordSetUnit`` (``sets.py``): the records whose samples are made together, and the record
  sets whose samples the pipeline stores as one group, which trains together.
* ``ServedArtifacts`` and ``lags_behind`` (``staleness.py``): the artifacts that the scenario served, and whether
  training data lags more than a given number of them behind the served one.
* ``recorded.py``: readers of recorded inferences and the policy sample builders. Its ``SampleAssembly`` makes a
  report and its inference records, or the calls of a task rollout, into one policy sample, or one multi-turn
  sample.

The subpackage ``generator``, which this module does not import, is the generator process. It runs the slow steps
that need containers (the designer prompt, the authoring rules, the oracle check, and the task rollouts) in a
process beside the Reef server.

The subpackage ``generated_tasks`` holds ``GeneratedTaskSamples``, the task generator contract, the generation
runner, the training pool and the task results. It also reads and writes the scenario's task store
(``reef.storage``).

The modules in this directory depend only on ``reef.core``, ``reef.execution.jobs``
and ``reef.samples.context``. Thus the trainer can use them without the generator.
"""

from reef.samples.base import NoSamples, NoStage, ReadyUnit, Samples, SampleStage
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
    "NoSamples",
    "NoStage",
    "ReadyUnit",
    "RecordSet",
    "RecordSetUnit",
    "ReportCandidate",
    "ReportContext",
    "ReportGrouping",
    "ReportSamples",
    "ReportSet",
    "ReportStage",
    "SampleStage",
    "Samples",
    "SingleRecordSet",
    "SingleSetUnit",
    "SkippedReport",
    "TrajectorySamples",
    "TrajectorySet",
    "TrajectorySettings",
    "TrajectoryStage",
]
