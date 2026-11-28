"""Replay a trained WonderDuck ONNX policy in a browser."""

import os


def main():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    from .infer_velocity import main as serve_replay

    serve_replay(replay=True)


if __name__ == "__main__":
    main()
