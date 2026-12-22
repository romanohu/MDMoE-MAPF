import argparse
import json
from pathlib import Path

from moe_mapf.movingai_random512 import prepare_random512_eval


def main():
    parser = argparse.ArgumentParser(description="Prepare the fixed MovingAI random512 population")
    parser.add_argument("--max-start-goal-distance", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.max_start_goal_distance is not None and args.max_start_goal_distance <= 0:
        parser.error("--max-start-goal-distance must be positive")
    manifest = prepare_random512_eval(
        args.output_dir,
        max_start_goal_distance=args.max_start_goal_distance,
    )
    print(json.dumps({
        "dataset_dir": str(args.output_dir.resolve()),
        "set_id": manifest["set_id"],
        "maps": len(manifest["maps"]),
        "scenarios": len(manifest["scenarios"]),
        "instances": len(manifest["instances"]),
    }, indent=2))


if __name__ == "__main__":
    main()
