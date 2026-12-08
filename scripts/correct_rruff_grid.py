from pathlib import Path
import json
import numpy as np

SOURCE = Path("data/source/AGI-XRDs/Data/Generated/XRDs_RRUFF")
OUTPUT = Path("data/rruff_corrected")
OUTPUT.mkdir(parents=True, exist_ok=True)

SPACE_GROUPS = [14, 2, 15, 19, 4]
SG_TO_CLASS = {sg: i for i, sg in enumerate(SPACE_GROUPS)}

theta_corrected = np.load("resources/simpod_theta.npy")
theta_original = np.linspace(5, 90, 10824)
theta_rruff = 5 + np.arange(8500) * 0.01

assert theta_corrected.shape == (10824,)
assert np.all(np.diff(theta_corrected) > 0)

def preprocess(intensity, grid):
    x = np.interp(grid, theta_rruff, intensity)
    x = x.astype(np.float32)
    x = x.reshape(-1, 8).mean(axis=1)
    x /= max(float(x.max()), 1e-8)
    return x

X_original = []
X_corrected = []
y = []
files = []

for path in sorted(SOURCE.glob("*.npy")):
    obj = np.load(path, allow_pickle=True).item()
    sg = int(obj["labels230"]) + 1

    if sg not in SG_TO_CLASS:
        continue

    intensity = np.asarray(
        obj["features"], dtype=np.float32
    ).flatten()

    if len(intensity) != 8500:
        continue
    if not np.isfinite(intensity).all():
        continue
    if intensity.max() <= 0:
        continue

    X_original.append(preprocess(intensity, theta_original))
    X_corrected.append(preprocess(intensity, theta_corrected))
    y.append(SG_TO_CLASS[sg])
    files.append(path.name)

X_original = np.asarray(X_original, dtype=np.float32)
X_corrected = np.asarray(X_corrected, dtype=np.float32)
y = np.asarray(y, dtype=np.int64)

old_X = np.load("data/rruff_prepared/X_test.npy")
old_y = np.load("data/rruff_prepared/y_test.npy")

assert np.array_equal(y, old_y)
assert np.array_equal(X_corrected, old_X), \
    "Corrected database preprocessing reproduction failed"

print("Corrected database preprocessing reproduction: PASS")

assert X_corrected.shape == (274, 1353)
assert np.isfinite(X_corrected).all()

np.save(OUTPUT / "X_test.npy", X_corrected)
np.save(OUTPUT / "y_test.npy", y)
np.save(
    OUTPUT / "two_theta.npy",
    theta_corrected.reshape(-1, 8).mean(axis=1),
)

metadata = json.loads(
    Path("data/rruff_prepared/metadata.json").read_text()
)

metadata.update({
    "target_grid": "Dans_Diffraction 3.0.0 uniform-Q grid",
    "rruff_source_grid": "Nominal uniform two_theta, unverified",
    "source_files": files,
    "purpose": "Controlled angular alignment diagnostic",
})

(OUTPUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("Corrected preprocessing: PASS")
print("Shape:", X_corrected.shape)
print("Maximum angular correction:",
      np.abs(theta_original - theta_corrected).max())
print("Mean absolute intensity change:",
      np.abs(X_original - X_corrected).mean())
print("Maximum absolute intensity change:",
      np.abs(X_original - X_corrected).max())
print("Saved to:", OUTPUT)
