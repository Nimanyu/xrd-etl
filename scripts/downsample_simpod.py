
import json
import shutil
from pathlib import Path

import numpy as np


# CONFIGURATION

FACTORS = [2, 4, 8]
SOURCE_DIR = Path("data/simpod")
CHUNK_SIZE = 256

# Leave held-out test data untouched for now.
SPLITS = ["train", "val"]


# LOAD METADATA

with (SOURCE_DIR / "metadata.json").open() as f:
    metadata = json.load(f)

original_features = metadata["n_features"]


# DOWNSAMPLE

for factor in FACTORS:

    if original_features % factor != 0:
        raise ValueError(
            f"{original_features} is not divisible by {factor}"
        )

    n_features = original_features // factor

    output_dir = Path(f"data/simpod_downsample_{factor}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 50)
    print(f"Downsampling factor: {factor}")
    print(f"Features: {original_features} -> {n_features}")
    print("=" * 50)

    for split in SPLITS:

        X = np.load(
            SOURCE_DIR / f"X_{split}.npy",
            mmap_mode="r",
        )

        n_samples = len(X)

        X_out = np.lib.format.open_memmap(
            output_dir / f"X_{split}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(n_samples, n_features),
        )

        for start in range(0, n_samples, CHUNK_SIZE):

            end = min(start + CHUNK_SIZE, n_samples)

            chunk = X[start:end]

            pooled = chunk.reshape(
                end - start,
                n_features,
                factor,
            ).mean(axis=2)

            X_out[start:end] = pooled

        X_out.flush()

        # Preserve the original class labels.
        shutil.copyfile(
            SOURCE_DIR / f"y_{split}.npy",
            output_dir / f"y_{split}.npy",
        )

        print(f"{split}: {X.shape} -> {X_out.shape}")

        del X, X_out

    new_metadata = metadata.copy()

    new_metadata["n_features"] = n_features
    new_metadata["original_n_features"] = original_features
    new_metadata["downsampling_factor"] = factor
    new_metadata["downsampling_method"] = "average pooling"
    new_metadata["prepared_splits"] = SPLITS

    with (output_dir / "metadata.json").open("w") as f:
        json.dump(new_metadata, f, indent=2)

    print(f"Saved to {output_dir}")

print("\nDownsampling complete.")

