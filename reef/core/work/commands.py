"""Queue registration for recipe commands submitted through Data."""

from reef.core.messages import EmptyMessage
from reef.core.recipe_commands import RecipeCommand, RecipeCommandResult
from reef.core.work.queue import QueueContract, WorkKind

RECIPE_COMMANDS = "recipe_commands"

RECIPE_COMMAND = WorkKind(
    "recipe_command",
    "Apply one command to the selected trainer's recipe if the snapshot version and mounted recipe still match.",
    RecipeCommand,
    RecipeCommandResult,
    EmptyMessage,
)
RECIPE_COMMAND_CONTRACT = QueueContract(
    RECIPE_COMMANDS,
    "Commands accepted by Data and executed by Control in submission order within each scenario.",
    ("data",),
    ("control",),
    (RECIPE_COMMAND,),
)
