# Contributing to Reef

Thank you for helping improve Reef. Contributions can include bug reports,
documentation, tests, examples, code, design proposals, and reviews.

## Before you start

- Search the existing issues and pull requests before opening a new one.
- Keep each issue and pull request focused on one problem or proposal.
- For a bug, use the bug report form and include a reproducible example.
- For a change whose direction or scope is uncertain, open an issue before
  investing in an implementation.
- Never include credentials, private data, model-provider tokens, or other
  secrets in an issue, pull request, log, fixture, or prompt transcript.

## Choose the right issue path

Use the [issue form](https://github.com/Human-Agent-Society/reef/issues/new/choose) that matches the work. Each form
says what it is for and sets the title prefix and the first labels. Use a feature proposal while the scope needs no
durable architecture decision, and an RFC when it does. File a task
only as a maintainer or when a maintainer asks you to. Roadmaps are for maintainers.

### Issue and RFC writing

Write for a reviewer deciding what to do next. Ordinary issues usually need
only a few paragraphs; aim for roughly 300–500 words for a focused RFC.
These are defaults, not limits: include detail when it changes the decision.

- Lead with the concrete problem and requested outcome or decision. Use one
  short example when it makes the proposed behavior clearer.
- Describe the smallest useful change and what existing mechanisms it reuses.
  Do not add frameworks, configuration, or requirements without a concrete need.
- State each point once. Cut repeated summaries, conversational history,
  speculative edge cases, and lists of unrelated non-goals.
- Use plain language and short paragraphs or bullets. Include implementation
  details only when needed to assess feasibility, compatibility, or a trade-off.
- Use the template to check coverage, not to generate length. Keep required
  answers brief; use “Not applicable” where appropriate. When writing outside
  the form, group related topics under a few headings while covering the
  applicable questions.
- Preserve material risks, compatibility constraints, and acceptance checks.
  Separate verified behavior from proposals and untested assumptions. Link
  supporting code, results, and related work instead of copying them into the body.

Before submitting, remove any sentence that neither helps explain the problem
nor affects the decision or its verification. The concise proposal in
[#688](https://github.com/Human-Agent-Society/reef/issues/688) illustrates this
style; it is not a required outline or an endorsement of its design.

### Issue titles

Keep the one prefix that the form sets. Write the rest as a concise outcome, normally beginning with a verb:
`[Feature] Add W&B experiment tracking for training`. An area, a project, a status or a method belongs in a label or
the body, not in a second prefix. [`labels.json`](.github/labels.json) lists the labels.

Security vulnerabilities do not belong in public issues. Follow
[SECURITY.md](SECURITY.md) and establish a private reporting channel before
sending exploit details.

`help wanted` means that maintainers welcome an external contributor to propose a plan and request assignment. It is
not an invitation to submit competing pull requests without coordination.

## Changes that need an RFC

Write an RFC before implementing a change that:

- adds a new top-level package under `reef`;
- adds a shared training backend or changes the recipe extension contract;
- makes a significant or backwards-incompatible public interface change;
- changes a persisted format, wire contract, trust boundary, or service
  topology; or
- establishes a project-wide policy that will constrain later work.

Small bug fixes, documentation improvements, tests, internal refactors that
preserve behavior, and implementation work for an accepted RFC do not normally
need a new RFC.

Open an [RFC issue](https://github.com/Human-Agent-Society/reef/issues/new?template=rfc.yml)
and complete the full proposal in the issue body. The issue is the RFC and its
decision record; do not add an RFC document to the repository. Keep material
design changes, the maintainer decision, and implementation links on the issue.
An RFC must be explicitly accepted there before its implementation is treated
as approved project direction.

## AI-assisted contributions

AI-assisted work is welcome when it is directed, understood, and verified by
the human contributor. Do not submit autonomous or bulk-generated issues,
pull requests, reviews, or comments.

When an AI tool makes a non-trivial contribution:

- disclose the tool and how it was used in the pull request;
- review and understand every submitted line and factual claim;
- reproduce the problem yourself instead of trusting a generated diagnosis;
- run the relevant checks and report their actual results;
- remove speculative fixes, unrelated cleanup, generated commentary, and
  unnecessary abstractions; and
- communicate with maintainers in your own words and remain responsible for
  follow-up review and maintenance.

AI assistance does not lower the bar for tests, documentation, compatibility,
security, or long-term maintenance. Low-effort or unverifiable generated work
may be closed without detailed review when reviewing it would cost more than
reproducing or implementing the change directly.

## Set up the repository

Follow the [development guide](https://reefinfra.ai/docs/contributing/development/). The codebase map,
[`reef/README.md`](reef/README.md), says which package owns a change, and
[Extending Reef](https://reefinfra.ai/docs/contributing/codebase-structure/#extending-reef) gives the guide for each
kind of extension.

`README.md` and `README.zh.md` are one reviewed pair. The check compares their structure, not the translation: read
both languages before you record them with `python .github/scripts/check_readme_i18n.py --write`.

## Check a change

Pre-commit, mypy and the tests of `tests/contributing/` hold Reef's rules for style, names, types, imports, test
placement and generated pages. A check that fails says what to write instead. Before requesting review, run:

```bash
pre-commit run --all-files
python -m mypy
pytest tests/ -n 8
```

The checks cannot tell whether a class is the right abstraction or a name is the clearest one. Reviewers judge that.

## Make a pull request

Before requesting review:

- keep the diff as small as practical and remove unrelated changes;
- explain what changed, why it is needed, and how it was verified;
- link the relevant issue or RFC when one exists;
- add or update tests for behavior changes;
- add a contract test for a public interface change;
- update user, operator, or developer documentation affected by the change;
- run the relevant local checks and report the commands and results.

Use a draft pull request when the design or implementation is not ready for
acceptance. Do not mix a functional change with drive-by formatting, generated
rewrites, or unrelated cleanup.

Run relevant checks locally and batch each round of review fixes before pushing. The required checks must pass on the
latest revision. The [maintenance model](.github/MAINTAINER.md#5-continuous-integration) says how to rerun one.

## Review and acceptance

GitHub requests reviews from the code owners of the affected areas. The
[maintenance model](.github/MAINTAINER.md) defines Maintainer, Code Owner, and
Area Reviewer responsibilities and the merge process. Reviewers may ask for
changes to correctness, interfaces, tests, documentation, compatibility,
operability, or scope. Authors are expected to respond to substantive comments
and to say when a request is unclear or when they disagree.

A pull request is ready to merge only when required reviews are complete,
required checks pass, and no blocking discussion remains. Passing CI does not
guarantee acceptance: maintainers also consider project direction, long-term
maintenance cost, compatibility, and reviewer capacity.

If a review has gone quiet, a concise and courteous reminder on the pull request is welcome. The project cannot
guarantee a response or merge timeline. Inactive work is marked stale and then closed. Reopen or resubmit it when it
becomes current again.

## License

By contributing, you agree that your contribution may be distributed under
the repository's [Apache License 2.0](LICENSE).
