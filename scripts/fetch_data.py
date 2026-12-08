
import hashlib
import shutil
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen


# ============================================================
# PINNED DATA SOURCES
# ============================================================

DATA = Path("data/source")

HF_REPO = "nimanyuj/simpod-five-class"

HF_REVISION = (
    "9a991c45368d7a49edc2f0c0ae69827d23a03d8c"
)

RRUFF_REPO = "https://github.com/AGI-init/XRDs.git"

RRUFF_REVISION = (
    "94ab78472f014a43489c928c692823d7b8d179d5"
)

CHECKSUM_FILE = Path("scripts/simpod.SHA256SUMS")


# ============================================================
# CHECKSUM UTILITIES
# ============================================================

def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        while chunk := f.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def download(url, destination, expected_hash):

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination.exists():

        if sha256(destination) == expected_hash:
            print("Verified existing:", destination)
            return

        print("Checksum mismatch:", destination)

    temporary = destination.with_suffix(
        destination.suffix + ".part"
    )

    print("Downloading:", destination, flush=True)

    request = Request(
        url,
        headers={"User-Agent": "mseml-xrd-pipeline/1.0"},
    )

    try:

        with urlopen(request, timeout=120) as response:
            with temporary.open("wb") as output:
                shutil.copyfileobj(
                    response,
                    output,
                    length=1024 * 1024,
                )

        actual_hash = sha256(temporary)

        if actual_hash != expected_hash:
            raise RuntimeError(
                f"SHA256 mismatch for {destination}"
            )

        temporary.replace(destination)

        print("Downloaded and verified:", destination)

    finally:

        if temporary.exists():
            temporary.unlink()


# ============================================================
# SIMPOD DOWNLOAD
# ============================================================

def fetch_simpod():

    print("\nFETCHING SIMPOD")
    print("=" * 60)

    base_url = (
        f"https://huggingface.co/datasets/"
        f"{HF_REPO}/resolve/{HF_REVISION}"
    )

    with CHECKSUM_FILE.open() as f:

        for line in f:

            if not line.strip():
                continue

            expected_hash, filename = (
                line.strip().split(maxsplit=1)
            )

            filename = filename.lstrip("*")

            url = f"{base_url}/{filename}"

            destination = DATA / filename

            download(
                url,
                destination,
                expected_hash,
            )

    print("SIMPOD data verified successfully.")


# ============================================================
# RRUFF DOWNLOAD
# ============================================================

def fetch_rruff():

    print("\nFETCHING EXPERIMENTAL RRUFF")
    print("=" * 60)

    destination = DATA / "AGI-XRDs"

    if not destination.exists():

        subprocess.run(
            [
                "git", "clone",
                "--no-checkout",
                RRUFF_REPO,
                str(destination),
            ],
            check=True,
        )

        subprocess.run(
            [
                "git", "-C", str(destination),
                "checkout", "--detach",
                RRUFF_REVISION,
            ],
            check=True,
        )

    revision = subprocess.check_output(
        [
            "git", "-C", str(destination),
            "rev-parse", "HEAD",
        ],
        text=True,
    ).strip()

    if revision != RRUFF_REVISION:
        raise RuntimeError(
            f"Unexpected RRUFF revision: {revision}"
        )

    modifications = subprocess.check_output(
        [
            "git", "-C", str(destination),
            "status", "--porcelain",
            "--untracked-files=no",
        ],
        text=True,
    ).strip()

    if modifications:
        raise RuntimeError(
            "RRUFF repository contains modified files"
        )

    pattern_dir = (
        destination
        / "Data/Generated/XRDs_RRUFF"
    )

    count = len(list(pattern_dir.glob("*.npy")))

    if count != 908:
        raise RuntimeError(
            f"Expected 908 RRUFF patterns, found {count}"
        )

    print("RRUFF repository revision:", revision)
    print("Available RRUFF patterns:", count)
    print("RRUFF data verified successfully.")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    DATA.mkdir(parents=True, exist_ok=True)

    fetch_simpod()
    fetch_rruff()

    print("\n" + "=" * 60)
    print("ALL SOURCE DATASETS VERIFIED")
    print("=" * 60)
