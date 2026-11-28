"""Replay a trained WonderDuck ONNX policy in a browser."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        choices=("velocity", "stand", "velstand", "sitstand", "ground-pick",
                 "ball-kick-left", "ball-kick-right"),
        help="Task used to train the policy",
    )
    parser.add_argument("model", type=Path, help="Trained ONNX policy")
    parser.add_argument("--host", default="0.0.0.0", help="Browser server listen address (default: %(default)s)")
    parser.add_argument("--port", type=int, default=8765, help="Browser server port (default: %(default)s)")
    parser.add_argument("--collision-profile", choices=("walk", "ground", "full"),
                        help="Override the export and task contact profile")
    args = parser.parse_args()
    args.model = args.model.expanduser()
    if not args.model.is_file():
        parser.error(f"ONNX model file not found: {args.model}")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    from .policy_replay import PolicyReplay, serve_replay

    try:
        replay = PolicyReplay(args.task, args.model, args.collision_profile)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    serve_replay(replay, args.host, args.port)


if __name__ == "__main__":
    main()
