import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "downsample_simpod.py",
    "train_cnn.py",
    "train_moderate_cnn.py",
    "positive_control.py",
    "train_positive_control.py",
    "evaluate_simpod.py",
    "evaluate_rruff.py",
]

def main():
    for script in SCRIPTS:
        print(f"\n{'=' * 60}", flush=True)
        print(f"Running {script}", flush=True)
        print("=" * 60, flush=True)

        subprocess.run(
            [sys.executable, str(Path("scripts") / script)],
            check=True,
        )

    print("\nALL MODEL EXPERIMENTS COMPLETE")

if __name__ == "__main__":
    main()
