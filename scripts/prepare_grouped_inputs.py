from pathlib import Path
import shutil
import numpy as np

SOURCE = Path("data/simpod_grouped")
OUTPUT = Path("data/simpod_grouped_downsample_8")
OUTPUT.mkdir(parents=True, exist_ok=True)

for partition in ["train", "val", "test"]:
    X = np.load(
        SOURCE / f"X_{partition}.npy",
        mmap_mode="r",
    )

    X = X.reshape(len(X), -1, 8).mean(axis=2)

    X /= np.maximum(
        X.max(axis=1, keepdims=True),
        1e-8,
    )

    X = np.ascontiguousarray(X, dtype=np.float32)

    assert X.shape[1] == 1353
    assert np.isfinite(X).all()

    np.save(OUTPUT / f"X_{partition}.npy", X)

    for prefix in ["y", "groups", "indices"]:
        shutil.copy2(
            SOURCE / f"{prefix}_{partition}.npy",
            OUTPUT / f"{prefix}_{partition}.npy",
        )

    print(partition, X.shape)

shutil.copy2(
    SOURCE / "metadata.json",
    OUTPUT / "metadata.json",
)

theta = np.load("resources/simpod_theta.npy")

np.save(
    OUTPUT / "two_theta.npy",
    theta.reshape(-1, 8).mean(axis=1),
)

print("GROUPED CNN INPUTS READY")

import json

metadata_path = OUTPUT / "metadata.json"
metadata = json.loads(metadata_path.read_text())

metadata["n_features"] = int(
    np.load(
        OUTPUT / "X_train.npy",
        mmap_mode="r",
    ).shape[1]
)

metadata["downsampling_factor"] = 8

metadata_path.write_text(
    json.dumps(metadata, indent=2)
)

print("Metadata feature count:", metadata["n_features"])
