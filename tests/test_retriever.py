from src.retriever import Retriever


def test_train_fewshot():
    retriever = Retriever(k=3)
    examples = retriever.select("salam karta day3at w cin dyali")
    assert 1 <= len(examples) <= 3
    assert examples == retriever.select("salam karta day3at w cin dyali")
    assert all(set(row) == {"today", "customer_turns", "answer"} for row in examples)
    assert len(retriever.examples) == 2500
