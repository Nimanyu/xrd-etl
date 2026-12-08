import json
from pathlib import Path

RESULTS = Path("results")


def read_json(path):
    return json.loads(path.read_text())


def main():

    results = {
        "simpod": read_json(
            RESULTS / "final_simpod_test/results.json"
        ),
        "rruff": read_json(
            RESULTS / "final_rruff_test/results.json"
        ),
        "positive_control": read_json(
            RESULTS / "positive_control/results.json"
        ),
        "cnn_search": read_json(
            RESULTS / "cnn_search/grid_results.json"
        ),
        "moderate_cnn": read_json(
            RESULTS / "moderate_cnn/grid_results.json"
        ),
    }

    output = RESULTS / "results.json"

    output.write_text(
        json.dumps(results, indent=2)
    )

    print("Combined results saved:", output)


if __name__ == "__main__":
    main()
