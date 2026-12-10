"""Record a video of a clearing episode (pip install -e ".[video]").

    python scripts/record_episode.py --planner TD-D+F --scene data/scenes/test/H30/0020.json --out outputs/h30.mp4
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio

from debrisbench.benchmark import MEMORY_RADIUS, build_planner
from debrisbench.env import ClearingEnv, run_episode
from debrisbench.pile import SceneSpec
from debrisbench.scene import CameraConfig, SceneConfig, default_cameras


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--planner", default="TD-D+F")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--speed", type=float, default=4.0, help="playback speed relative to simulated time")
    args = ap.parse_args()
    cameras = default_cameras() + [CameraConfig("film", (0.74, -0.74, 0.62), (0.0, 0.0, 0.07), fovy=40.0, width=960, height=720)]
    env = ClearingEnv(SceneSpec.load(args.scene), SceneConfig(cameras=cameras))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.out, fps=args.fps, quality=7, macro_block_size=None)
    every = max(int(round(args.speed / (args.fps * env.dt))), 1)  # simulation steps per video frame
    count = [0]

    def on_step() -> None:
        count[0] += 1
        if count[0] % every == 0:
            writer.append_data(env.scene.render("film")["rgb"])

    env.on_step = on_step
    record = run_episode(env, build_planner(args.planner), memory_radius=MEMORY_RADIUS if args.planner == "TD-D+M" else 0.0)
    writer.close()
    env.close()
    print(f"cleared {record['n_cleared']} of {record['n_objects']} in {record['n_attempts']} attempts -> {args.out}")


if __name__ == "__main__":
    main()
