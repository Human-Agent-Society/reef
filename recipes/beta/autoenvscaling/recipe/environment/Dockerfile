# The image of the AutoEnvScaling recipe's rounds: Python and Reef's client, whose reef_client.recipe the script imports,
# the client of E2B, whose sandboxes run Claude Code, and the writer of task.toml.
FROM python:3.12-slim
RUN pip install --no-cache-dir "reef-client>=0.18" "e2b>=2.64,<3" "tomli-w>=1"
