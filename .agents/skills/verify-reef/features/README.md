# Feature map

Each file holds one feature, with its journey in a `bash` block that assumes `verify`, `D` and `call` from
[Launch](../SKILL.md#launch) and a new instance. `tests/deploy/test_verification_skill.py` runs every block, so a
journey that the code outgrows fails CI. When a user-facing route changes, change its journey in the same pull request.

- [Call a model](call-a-model.md): chat, streaming, the record of each call
- [Report feedback](report-feedback.md): a score on a call
- [Manage scenarios](manage-scenarios.md): create, restart, delete
- [Store data](store-data.md): upload, delete, restore

Not mapped, because each needs more than this instance: recipe rounds and evaluations (a Docker, E2B or Modal sandbox),
weight training (a GPU or Tinker), and harness artifacts (a `harness` section and an agent). `tests/smoke` covers some.
