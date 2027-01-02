"""The artifact evaluations of a deployment's scenarios: start, settle, run again, activate and read them.

- ``service`` holds ``ArtifactEvaluations``, which starts, cancels and runs evaluations again.
- ``admission`` validates requests, prepares work items, and stores an accepted evaluation with its first work.
- ``settlement`` advances and ends evaluations from the work queue (``EvaluationResults``).
- ``reruns`` selects the rollouts of a retry or a resume, and journals each accepted plan.
- ``activation`` retries and recovers artifact activations, and starts evaluations of new training artifacts.
- ``reads`` answers the read routes: evaluations, rollouts, calls and trajectories. It imports none of the above.
- ``progress`` holds the pure rollout state, stop reasons and counts that the others share.
- ``work`` holds the queue lookups that reads and settlement share.

Import each module directly; this package exports nothing.
"""
