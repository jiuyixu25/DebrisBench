"""Grasp planners. A planner has `cameras`, the views it needs, and `plan(observation)`, which returns grasps, best first."""

from debrisbench.planners.heightmap import HeightMapPlanner
from debrisbench.planners.topdown import TopDownPlanner

__all__ = ["HeightMapPlanner", "TopDownPlanner"]
