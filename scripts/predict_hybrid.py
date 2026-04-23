from __future__ import annotations

import argparse
import json

from src.inference.predictor import get_predictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--team1", required=True)
    parser.add_argument("--team2", required=True)
    args = parser.parse_args()

    predictor = get_predictor()
    result = predictor.predict_match(args.team1, args.team2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()