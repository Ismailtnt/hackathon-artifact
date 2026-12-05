import json
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.prompts import TRAIN


@lru_cache(maxsize=1)
def train_index():
    with TRAIN.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    examples = tuple({
        "today": row["today"],
        "customer_turns": row["messages"][1]["content"].splitlines(),
        "answer": json.loads(row["messages"][2]["content"]),
    } for row in rows)
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    vectors = vectorizer.fit_transform("\n".join(row["customer_turns"]) for row in examples)
    return examples, vectorizer, vectors


class Retriever:
    def __init__(self, k=3):
        if not 2 <= k <= 4:
            raise ValueError("Choose between two and four demonstrations.")
        self.k = k
        self.examples, self.vectorizer, self.vectors = train_index()

    def select(self, text):
        query = self.vectorizer.transform([text])
        scores = (self.vectors @ query.T).toarray().ravel()
        indices = np.argsort(-scores, kind="stable")[: self.k]
        return [self.examples[index] for index in indices if scores[index] > 0]
