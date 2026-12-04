"""Send a Megatron actor's weights to Reef's serving engines over NCCL, with Slime's weight sender.

``ReefMegatronTrainRayActor.push_weights_to_engines`` imports this module when it pushes, so that the worker
module loads without Megatron's parallel state.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.distributed as dist
from ray.actor import ActorHandle
from slime.backends.megatron_utils.update_weight.update_weight_from_distributed import UpdateWeightFromDistributed
from slime.utils.distributed_utils import get_gloo_group
from tqdm import tqdm


class EngineWeightPush(UpdateWeightFromDistributed):
    """Slime's NCCL weight sender, without the pause and the resume of the engines that it sends to.

    Values: as Slime's sender. Purpose: ``push_weights_to_engines`` sends a checkpoint's weights to Reef's serving
    engines, which the inference component pauses before the push and resumes after it.
    """

    @torch.no_grad()
    def update_weights(self) -> None:
        progress = tqdm(desc=f"[{self._group_name}] Push weights", total=0) if self._is_pp_src_rank else None
        self._send_weights(progress)

    def push(
        self, engines: Sequence[ActorHandle], engine_gpu_counts: Sequence[int], lock: ActorHandle, runtime_load_id: str
    ) -> None:
        """Connect to ``engines``, send the weights so that each engine reports ``runtime_load_id``, and disconnect.

        Every rank of the actor calls it. ``lock`` is the Ray lock that the pipeline stages share.
        """
        self.weight_version = runtime_load_id
        self.connect_rollout_engines(list(engines), lock, engine_gpu_counts=list(engine_gpu_counts))
        dist.barrier(group=get_gloo_group())
        try:
            self.update_weights()
        finally:
            self.disconnect_rollout_engines()
