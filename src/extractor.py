from src.prompts import messages_for
from src.schemas import Declaration


class Extractor:
    def __init__(self, client, postprocess=None, retriever=None):
        self.client = client
        self.postprocess = postprocess
        self.retriever = retriever

    def extract(self, turns, today, expected_field=None):
        examples = self.retriever.select("\n".join(turns)) if self.retriever else ()
        declaration, metrics = self.client.generate(
            messages_for(turns, today, examples, expected_field), Declaration.model_validate
        )
        if self.postprocess:
            declaration = self.postprocess(declaration, turns, today)
        return declaration, metrics
