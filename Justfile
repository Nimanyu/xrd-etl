default: pipeline

pipeline:
    podman run --rm -v .:/work -w /work $(podman build -q .) make all

check:
    podman run --rm -v .:/work -w /work $(podman build -q .) make check

full:
    podman run --rm -v .:/work -w /work $(podman build -q .) make full
