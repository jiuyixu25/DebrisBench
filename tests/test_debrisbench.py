"""python -m pytest -q tests     (about a minute on a CPU)"""

from pathlib import Path

import numpy as np
import pytest

from debrisbench.benchmark import DEBRIS, PREDICTOR, SETS, SHIPPED, build_planner, describe, make_scene, scene_files, sites
from debrisbench.calibration import TouchCalibrated
from debrisbench.env import ClearingEnv, ExecConfig, Grasp, by_failures, run_episode
from debrisbench.materials import CLASSES
from debrisbench.oracle import run_oracle_episode
from debrisbench.pile import SceneSpec
from debrisbench.planners import HeightMapPlanner
from debrisbench.planners.predictor import FRICTION_GRID, Predictor, build_net, friction_prior, update_belief
from debrisbench.recognition import named_class
from debrisbench.sorting import sort_episodes

SCENES = Path(__file__).resolve().parents[1] / "data" / "scenes" / "test"


def scene(name: str, index: int = 0) -> SceneSpec:
    return SceneSpec.load(SCENES / name / f"{index:04d}.json")


def test_test_scenes():
    for name in (*SETS, *SHIPPED):
        files = scene_files(SCENES, name)
        assert len(files) == 100
        assert 8 <= len(SceneSpec.load(files[0]).objects) <= 30
    assert [len(s) for s in sites(scene_files(SCENES, "E20"))] == [5] * 20
    assert [len(s) for s in sites(scene_files(SCENES, "P20", 3))] == [1] * 3


def test_generator_gives_the_objects_of_the_test_scenes():
    for name in ("S10", "CP10", "N20"):
        made, shipped = make_scene(name, 4, "test"), scene(name, 4)
        assert made.meta["tier"] == shipped.meta["tier"] == name
        assert [(o.cls, round(o.mass, 4)) for o in made.objects] == [(o.cls, round(o.mass, 4)) for o in shipped.objects]
    assert [o.mass for o in make_scene("S10", 4, "train").objects] != [o.mass for o in scene("S10", 4).objects]


@pytest.mark.parametrize("name", ["TD-M", "TD-D", "TD-D+F"])
def test_planners_clear_regular_objects(name):
    env = ClearingEnv(scene("C10"))
    record = run_episode(env, build_planner(name))
    env.close()
    assert record["clearance"] == 1.0 and record["termination"] == "cleared"
    assert record["grasp_success_rate"] > 0.7


def test_reject_option():
    env = ClearingEnv(scene("P20", 4))
    obs = env.observe(("top",))
    env.close()
    everything = HeightMapPlanner(PREDICTOR).plan(obs)
    accepted = HeightMapPlanner(PREDICTOR, reject_below=0.9).plan(obs)
    assert 0 < len(accepted) < len(everything)
    assert min(g.score for g in accepted) >= 0.9
    assert [g.score for g in everything] == sorted((g.score for g in everything), reverse=True)


def test_predictor():
    assert sum(p.numel() for p in build_net().parameters()) == 62_811
    rng = np.random.default_rng(0)
    crops, scalars = rng.uniform(-1, 1, (3, 2, 32, 32)).astype(np.float32), rng.uniform(0, 1, (3, 7)).astype(np.float32)
    p = Predictor.load(PREDICTOR)
    table = p(crops, scalars)
    assert table.shape == (3, len(FRICTION_GRID), 3) and np.allclose(table.sum(axis=2), 1.0, atol=1e-5)
    assert np.allclose(table, p(crops[:, :, ::-1].copy(), scalars), atol=1e-5)  # the mirrored gripper is the same gripper


def test_friction_belief():
    slippery = np.stack([np.linspace(0.2, 0.95, 9), np.linspace(0.7, 0.02, 9), np.linspace(0.1, 0.03, 9)], axis=1)  # slips are likely at low friction
    prior = friction_prior()
    after_slip, after_success = update_belief(prior, slippery, "slip"), update_belief(prior, slippery, "success")
    mean = np.array(FRICTION_GRID)
    assert after_slip @ mean < prior @ mean < after_success @ mean
    assert after_slip.sum() == pytest.approx(1.0) and after_slip.min() > 0


def test_touch_calibration_finds_the_error():
    spec = scene("E20", 0)
    env = ClearingEnv(spec)
    planner = TouchCalibrated(HeightMapPlanner(PREDICTOR))
    run_episode(env, planner)
    error = np.append(env.offset, env.yaw)
    env.close()
    left = error - planner.calibration.estimate()
    assert np.linalg.norm(error[:3]) > 0.004
    assert np.linalg.norm(left[:3]) < 0.5 * np.linalg.norm(error[:3])


def test_memory_of_failed_attempts():
    a, b, c = (Grasp.top_down((x, 0.0), 0.02, 0.0, 0.08) for x in (0.0, 0.1, 0.2))
    assert by_failures([a, b, c], [a.pos, a.pos, b.pos], radius=0.05) == [c, b, a]
    assert by_failures([a, b, c], [a.pos], radius=0.0) == [a, b, c]


def test_oracle_and_sorting():
    path = SCENES / "S10" / "0003.json"
    spec = SceneSpec.load(path)
    env = ClearingEnv(spec, exec_cfg=ExecConfig(depth_noise=False))
    record = run_oracle_episode(env)
    env.close()
    assert record["clearance"] >= 0.9
    record.update(describe(spec, str(path), record))
    classes = np.arange(len(CLASSES))
    perfect = sort_episodes([record], classes, classes, draws=1)
    assert perfect["purity"] == 1.0 and perfect["recovery"] == pytest.approx(record["clearance"])
    wrong = sort_episodes([record], classes, np.roll(classes, 1), draws=1)
    assert wrong["purity"] == 0.0
    abstaining = sort_episodes([record], classes, classes, confidence=np.zeros(len(classes)), threshold=0.5, draws=1)
    assert abstaining["residue"] == 1.0 and abstaining["recovery"] == 0.0


def test_replies_of_a_generative_model():
    phrases = ["plastic", "plastic pipe", "concrete"]
    assert [named_class(t, phrases) for t in ("Plastic pipe.", "It is made of plastic", "**Concrete**", "I cannot tell")] == [1, 0, 2, -1]


def test_sets_of_the_paper():
    assert set(DEBRIS) < set(SETS) and len(SETS) + len(SHIPPED) == 15  # fourteen sets and B20g, the control of B20
