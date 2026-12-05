import argparse
from pathlib import Path

from data.banking_schema import FIELDS
from scripts.run_inference import by_id, read_rows
from src.schemas import Declaration, InputRow
from src.validators import finalize


def validate(source, output):
    inputs = by_id(read_rows(source))
    predictions = by_id(read_rows(output))
    if not inputs or inputs.keys() != predictions.keys():
        raise ValueError("Input and prediction IDs must match, with one prediction per ID.")
    for identifier, row in predictions.items():
        example = InputRow.model_validate(inputs[identifier])
        result = Declaration.model_validate({key: value for key, value in row.items() if key != "id"})
        if set(row["fields"]) != set(FIELDS):
            raise ValueError("Every prediction must carry exactly the eight official fields.")
        canonical = finalize(result.fields.model_dump(), example.today,
                             out_of_scope=result.status == "out_of_scope", reply=result.reply)
        if (canonical.fields != result.fields or canonical.status != result.status
                or set(canonical.missing) != set(result.missing)
                or len(canonical.missing) != len(result.missing)):
            raise ValueError("Prediction violates the official format or required-field rules.")
    return len(inputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, default=Path("predictions.jsonl"))
    args = parser.parse_args()
    print(f"Valid predictions: {validate(args.input, args.predictions)}")


if __name__ == "__main__":
    main()
