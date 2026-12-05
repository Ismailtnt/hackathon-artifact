from time import perf_counter

from src.retriever import train_index


def main():
    start = perf_counter()
    examples, _, vectors = train_index()
    print(f"Train TF-IDF: {len(examples)} examples, {vectors.shape[1]} features, "
          f"{perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
