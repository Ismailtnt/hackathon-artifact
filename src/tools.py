"""Loads the organizers' data/bank_tools.py (never modified) and exposes it for function calling."""
import copy
import os
import sys

from src import config

DATA_DIR = os.getenv("BANK_DATA_DIR", str(config.ROOT / "data"))
sys.path.insert(0, DATA_DIR)  # bank_tools imports banking_schema from the same folder
import bank_tools  # noqa: E402

# bank_tools writes its log next to itself (inside data/); keep data/ untouched and log here instead.
bank_tools.LOG_PATH = os.getenv("ACTIONS_LOG", str(config.ROOT / "actions_log.jsonl"))

FIELDS = list(bank_tools.FIELDS)
ESCALATION_THRESHOLD_MAD = bank_tools.ESCALATION_THRESHOLD_MAD
FUNCTIONS = dict(bank_tools.TOOLS)


def _openai_specs():
    specs = []
    for spec in copy.deepcopy(bank_tools.TOOL_SPECS):
        if spec["name"] == "create_ticket":
            # the original says only "the 8 fields": spell them out so the model fills them right
            spec["parameters"]["properties"]["declaration"] = {
                "type": "object",
                "description": "The incident declaration, same fields and formats as the dataset.",
                "properties": {f: {"type": "string"} for f in FIELDS},
            }
        specs.append({"type": "function", "function": spec})
    return specs


TOOLS = _openai_specs()
reset = bank_tools.reset
