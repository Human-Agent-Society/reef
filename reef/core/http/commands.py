"""Route names and request limits for recipe commands."""

RECIPE_COMMAND_ROUTE = "/reef/scenarios/{scenario}/recipe/commands"
RECIPE_QUEUE_ROUTE = "/reef/scenarios/{scenario}/recipe/commands/queue"
RECIPE_STATUS_ROUTE = "/reef/scenarios/{scenario}/recipe/commands/queue/{command_id}"
RECIPE_SNAPSHOT_ROUTE = "/reef/scenarios/{scenario}/recipe/snapshot"
INTERNAL_COMMANDS_PATH = "/recipe/commands"
# The idempotency store keys receipts by the path relative to the scenario.
COMMAND_QUEUE_PATH = RECIPE_QUEUE_ROUTE.removeprefix("/reef/scenarios/{scenario}")
# Leave room for the assignment and reply in the worker transport.
MAX_COMMAND_BYTES = 4 * 1024 * 1024
