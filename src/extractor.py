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
        return self.finish(declaration, turns, today), metrics

    def extract_batch(self, inputs):
        prompts = [messages_for(turns, today) for turns, today in inputs]
        outcomes = self.client.generate_many(prompts, Declaration.model_validate)
        return [None if output is None else (self.finish(output[0], turns, today), output[1])
                for output, (turns, today) in zip(outcomes, inputs)]

    def extract_conversation(self, turns, today, expected_field=None):
        proposal, metrics = self.client.generate(
            messages_for(turns, today, expected_field=expected_field), Declaration.model_validate
        )
        # Conversational state owns earlier values. Only the newest turn can
        # supply evidence for a replacement.
        return self.finish(proposal, turns[-1:], today), metrics

    def finish(self, declaration, turns, today):
        if declaration is None:
            from src.offline import OfflineExtractor, language, reply_for
            from src.validators import finalize

            if self.postprocess:
                return OfflineExtractor().extract(turns, today)[0]
            empty = finalize({}, today)
            return empty.model_copy(update={"reply": reply_for(empty, language("\n".join(turns)))})
        if self.postprocess:
            return self.postprocess(declaration, turns, today)
        return declaration
