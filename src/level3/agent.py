"""Level 3: a conversational agent that uses the bank tools."""
import datetime as dt

from src import tools

SYSTEM_PROMPT = """You are the incident assistant of a Moroccan bank. Customers write in Darija \
(Arabic or Latin script), French or English; always reply in the customer's language, briefly.
Today is {today}.

You can act on the back-office with tools. Rules:
1. Identity first. Ask for the CIN, call find_customer, and check that the name (and phone, if \
given) the customer told you matches the record. Never reveal the record's data to the customer.
2. If the CIN is not found or the identity does not match, call escalate_to_human with the reason.
3. Lost or stolen card: get the last 4 digits, check the card is in the customer's cards, then \
call block_card. Never ask for the full card number, PIN or CVV.
4. Once the declaration is complete, call create_ticket with these fields: {fields}. \
Dates are YYYY-MM-DD (resolve "lbare7", "hier", etc. from today's date), and pass today="{today}". \
If create_ticket refuses, ask the customer only for the missing or invalid fields.
5. If an amount above {threshold} MAD is involved, call escalate_to_human.
6. Ask for missing information one or two items at a time. After a tool succeeds, tell the \
customer what was done (card blocked, ticket number, advisor will call back)."""


def system_prompt(today=None):
    return SYSTEM_PROMPT.format(today=today or dt.date.today().isoformat(),
                                fields=", ".join(tools.FIELDS),
                                threshold=tools.ESCALATION_THRESHOLD_MAD)


def new_conversation(today=None):
    return [{"role": "system", "content": system_prompt(today)}]


def respond(llm, history, user_message, retriever=None, k=3):
    """Add the user's message, let the LLM call tools, return (answer, updated history).

    If a retriever is given, a similarity search runs on every message: the K closest train
    examples are shown to the model for this turn only (not kept in history, to save tokens).
    The search uses everything the customer said so far, so a bare follow-up like "BJ482910"
    still retrieves examples about the right incident.
    """
    history = history + [{"role": "user", "content": user_message}]
    if retriever is None:
        return llm.chat_tools(history, tools.TOOLS, tools.FUNCTIONS)
    said = "\n".join(m["content"] for m in history if m["role"] == "user")
    examples = {"role": "system", "content": retriever.examples_block(said, k=k)}
    pos = len(history) - 1
    answer, out = llm.chat_tools(history[:pos] + [examples] + history[pos:],
                                 tools.TOOLS, tools.FUNCTIONS)
    del out[pos]  # chat_tools only appends, so the examples message is still at pos
    return answer, out
