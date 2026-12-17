"""Saved weight files: what a training component's snapshots hold and what serving engines load.

``ArtifactFormat`` is what a training component declares about its snapshots.
``ArtifactWeights`` gives a serving runtime the ``WeightFiles`` of one snapshot.
Training and inference both read these values, and neither imports the other.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from reef.core.plugins import ConfiguredPlugin
from reef.protocol import weights
from reef.protocol.artifact import WEIGHT_LAYOUTS, WeightLayout

__all__ = ["ADAPTER_DIR", "WEIGHT_LAYOUTS", "ArtifactFormat", "ArtifactWeights", "WeightFiles", "WeightLayout"]

ADAPTER_DIR = weights.ADAPTER_DIR
ArtifactFormat = weights.ArtifactFormat
WeightFiles = weights.WeightFiles


class ArtifactWeights(ConfiguredPlugin, ABC):
    """Where a serving runtime gets the weight files of a published snapshot.

    ``weight_files(artifact_dir, layout)`` takes the local directory ``artifact_dir`` of
    a materialized snapshot and the ``layout`` that the engines load, and
    returns ``WeightFiles`` of that layout with the snapshot's weights. Equal
    snapshots give files of equal content. It raises ``ReefError`` when the
    snapshot gives no files of ``layout``. The runtimes do not call it for a base root
    (``reef.artifact.base_root``), which holds no weight files.

    Purpose: the serving runtimes of ``reef.inference.serving`` call it at each load. ``ArtifactWeightFiles``,
    the default, reads the snapshot's own files. A training backend whose
    snapshots name weights on a service instead names the plugin that fetches
    them (``TrainingDeployment.engine_weights``).
    """

    @abstractmethod
    def weight_files(self, artifact_dir: Path, layout: WeightLayout) -> WeightFiles: ...
