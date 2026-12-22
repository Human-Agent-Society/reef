"""Select automatic training samples and track consumption for one trainer."""

from collections.abc import Sequence

from reef.control.recipe.interface.algorithm import RecipeAlgorithm, RecipeFacts
from reef.protocol.samples import TrajectorySample
from reef.storage.scenario.samples import ListedSample, TrainerSamples


class SampleSelection:
    """Untrained listings and consumption for one trainer, in store order.

    The cursor is the last listing sequence read, initially zero. Held maps untrained sample IDs
    to metadata only. Trained IDs include local acknowledgements that may precede durable counts.
    Changing mode resets the scan and preserves those acknowledgements.
    """

    def __init__(self) -> None:
        self.held: dict[str, ListedSample] = {}
        self.trained_sample_ids: set[str] = set()
        self.store_sequence = 0

    def reset_scan(self) -> None:
        self.held.clear()
        self.store_sequence = 0

    def discard(self, sample_ids: Sequence[str]) -> None:
        for sample_id in sample_ids:
            self.held.pop(sample_id, None)

    def consume(self, sample_ids: Sequence[str]) -> None:
        self.discard(sample_ids)
        self.trained_sample_ids.update(sample_ids)

    def reconcile_held(self, store: TrainerSamples) -> None:
        """Remove held sample IDs that left the store, left ``train``, or became stale."""
        if not self.held:
            return
        ids = tuple(self.held)
        live = {entry.sample_id for entry in store.listed(ids) if entry.split == "train" and not entry.stale}
        for sample_id in ids:
            if sample_id not in live:
                self.held.pop(sample_id, None)

    def scan(self, store: TrainerSamples, facts: RecipeFacts, recipe: RecipeAlgorithm) -> None:
        """Read new listings in store order. Fetch uploaded trajectories once per page for recipe filtering."""
        while listed_samples := store.listing(after_sequence=self.store_sequence):
            # Read the content of the untrained uploads of the page together: the recipe decides on the content.
            upload_ids = [
                listed.sample_id
                for listed in listed_samples
                if listed.component is None
                and listed.kind == "trajectory"
                and facts.accepts_trajectories
                and not self.trained_or_stale(listed, store.trainer)
            ]
            uploads = {stored.sample_id: stored for stored in store.read(upload_ids)} if upload_ids else {}
            untrainable: list[str] = []
            for listed in listed_samples:
                self.store_sequence = listed.sequence
                if self.trained_or_stale(listed, store.trainer):
                    self.held.pop(listed.sample_id, None)
                    continue
                if listed.component is None and listed.kind == "trajectory":
                    upload = uploads.get(listed.sample_id)
                    keeps = (
                        facts.accepts_trajectories
                        and upload is not None
                        and isinstance(upload.sample, TrajectorySample)
                        and recipe.trains_upload(upload.sample_id, upload.sample)
                    )
                else:
                    keeps = self.listed_trains(listed, store.trainer, facts)
                if keeps:
                    self.held[listed.sample_id] = listed
                elif listed.sample_id in self.held:
                    untrainable.append(listed.sample_id)
            if untrainable:
                # A scenario can use one item more than once (RFC #1420). A use that does not train ends the held
                # sample only when no use of the item trains now.
                trains = {entry.sample_id for entry in store.listed(untrainable) if entry.split == "train"}
                for sample_id in untrainable:
                    if sample_id not in trains:
                        self.held.pop(sample_id, None)

    def trained_or_stale(self, listed: ListedSample, trainer: str) -> bool:
        """Whether no automatic job of this trainer takes the sample of ``listed`` again: a commit counted it trained
        by this trainer, job data of this process consumed it (``trained_sample_ids``), or it carries the stale
        mark."""
        return listed.train_counts.get(trainer, 0) > 0 or listed.sample_id in self.trained_sample_ids or listed.stale

    @staticmethod
    def listed_trains(listed: ListedSample, trainer: str, facts: RecipeFacts) -> bool:
        """Whether this trainer trains the sample of ``listed``, as ``trainable`` decides from the content: a sample of
        a component when it is this trainer's, an imported task when it is in ``train`` and the jobs class accepts
        imported tasks, and an upload when the jobs class accepts uploads. It does not render an upload, so an upload
        that ``trainable`` skips can pass."""
        if listed.component is not None:
            return listed.component == trainer
        if listed.kind == "task":
            return listed.split == "train" and facts.accepts_imported_tasks
        return facts.accepts_trajectories
