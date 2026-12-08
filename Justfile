default: pipeline

pipeline:
    podman run --rm -v "$PWD":/work -w /work $(podman build -q .) make all

check:
    podman run --rm -v "$PWD":/work -w /work $(podman build -q .) make check

full:
    podman run --rm -v "$PWD":/work -w /work $(podman build -q .) make full

research:
    podman run --rm -v "$PWD":/work -w /work -e XRD_DB_MEMORY=16GB -e XRD_DB_THREADS=8 $(podman build -q .) make research
