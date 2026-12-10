"""Plan grasps on a depth image of your own camera. The example is a heap that our robot cleared.

    python examples/plan_from_depth.py examples/real_heap.npz --image examples/real_heap.jpg --out outputs/real_heap.png

The .npz file holds `depth` (meters along the optical axis, 0 where there is no reading), `K` (3 x 3 intrinsics), `T_wc`
(4 x 4 camera pose in the workspace frame: origin in the middle of the workspace on the floor, z up) and `workspace_half`
(half the side of the square workspace, m).
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from debrisbench.benchmark import PREDICTOR
from debrisbench.planners import HeightMapPlanner
from debrisbench.scene import GripperConfig


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("view")
    ap.add_argument("--image", default=None, help="photograph with the pixels of the depth image, to draw the grasps on")
    ap.add_argument("--out", default="outputs/grasps.png")
    ap.add_argument("--n", type=int, default=5, help="grasps to show")
    args = ap.parse_args()
    data = np.load(args.view)
    K, T = data["K"], data["T_wc"]
    obs = {"views": [{"depth": data["depth"], "K": K, "T_wc": T}], "workspace_half": float(data["workspace_half"]), "gripper": GripperConfig()}
    # A margin of 4 cm per side opens the 8 cm gripper fully before every grasp, as on our robot.
    planner = HeightMapPlanner(PREDICTOR, reject_below=0.5, width_margin=0.04)
    grasps = planner.plan(obs)[: args.n]
    for g in grasps:
        print(f"fingertips at ({g.pos[0]:+.3f}, {g.pos[1]:+.3f}, {g.pos[2]:.3f}) m, yaw {np.rad2deg(g.info['yaw']):5.1f} deg, predicted success {g.score:.2f}")
    # On a robot: execute grasps[0], then call planner.feedback(grasps[0], result) with result.outcome, one of "success", "slip",
    # "empty" and "collision", so that the planner infers the pad friction. debrisbench/calibration.py adds touch-based calibration.

    if args.image:
        image = Image.open(args.image).convert("RGB")
        draw = ImageDraw.Draw(image)

        def pixel(p) -> tuple[float, float]:
            c = (np.asarray(p) - T[:3, 3]) @ T[:3, :3]
            return K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2]

        for k, g in reversed(list(enumerate(grasps))):
            top = np.array([g.pos[0], g.pos[1], g.info["z_top"]])
            closing, across, color = g.R[:, 1], g.R[:, 0], (230, 60, 40) if k == 0 else (60, 130, 220)
            draw.line([pixel(top - g.width / 2 * closing), pixel(top + g.width / 2 * closing)], fill=color, width=2)
            for side in (-1, 1):  # the two fingers
                tip = top + side * g.width / 2 * closing
                draw.line([pixel(tip - 0.010 * across), pixel(tip + 0.010 * across)], fill=color, width=6)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        image.save(args.out)
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
