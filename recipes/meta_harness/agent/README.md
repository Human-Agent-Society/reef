# Meta-Harness with a coding agent as the proposer

This folder holds a prompt for the upstream form of Meta-Harness, in which a coding agent with the filesystem of the
search proposes each tree. The [recipe directory](../README.md) does not use it: it runs the same search with one model
call for each proposal, which sees an excerpt of the history in its prompt. No example runs the prompt.

## What the prompt asks

[`START.md`](START.md) is the whole prompt. It asks the coding agent to:

1. read the search's history as files: the trees, their runs and their scores;
2. branch from any candidate and write one complete tree in `harness/`;
3. check the tree, and score it when the run budget allows;
4. write its parent, its hypothesis and its changes to `output/summary.md`.
