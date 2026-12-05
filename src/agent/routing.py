def after_extraction(state):
    if state["blocked_input"] or state["extraction_error"] or state["status"] == "out_of_scope":
        return "respond"
    return "bank"
