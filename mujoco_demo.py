"""Closed-loop demonstration on a small headless MuJoCo model."""

import mujoco as mj
import numpy as np

from arm import Batch, COMMANDS, DT, L1, L2, STEPS, choose

SUBSTEPS = 4
MODEL = f"""
<mujoco model="two-link">
  <option gravity="0 0 0" timestep="{DT / SUBSTEPS}" integrator="implicitfast"/>
  <default>
    <joint type="hinge" axis="0 0 1" armature="0.05" damping="0.03"/>
    <geom type="capsule" size="0.02" contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <body name="upper">
      <joint name="shoulder"/>
      <geom fromto="0 0 0 {L1} 0 0" mass="0.5"/>
      <body name="lower" pos="{L1} 0 0">
        <joint name="elbow"/>
        <geom fromto="0 0 0 {L2} 0 0" mass="0.35"/>
        <site name="tip" pos="{L2} 0 0" size="0.01"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity joint="shoulder" kv="5"/>
    <velocity joint="elbow" kv="5"/>
  </actuator>
</mujoco>
"""


def advance(model, state, command):
    state.ctrl[:] = command
    mj.mj_step(model, state, nstep=SUBSTEPS)
    # Recompute forward kinematics after the final integration step.
    mj.mj_forward(model, state)
    return state.site("tip").xpos[:2].copy()


def rollouts(model, current, commands=COMMANDS):
    """Restart every action from the same simulator state."""
    trace = np.empty((len(commands), STEPS + 1, 2))
    probe = mj.MjData(model)
    for i, command in enumerate(commands):
        mj.mj_resetData(model, probe)
        probe.qpos[:] = current.qpos
        probe.qvel[:] = current.qvel
        probe.time = current.time
        probe.qacc_warmstart[:] = current.qacc_warmstart
        trace[i, 0] = current.site("tip").xpos[:2]
        for step in range(1, STEPS + 1):
            trace[i, step] = advance(model, probe, command)
    return trace


def run():
    model = mj.MjModel.from_xml_string(MODEL)
    current = mj.MjData(model)
    current.qpos[:] = [-0.25, 0.65]
    mj.mj_forward(model, current)
    target = np.array([[0.30, 0.44]])
    centre = np.array([[0.50, 0.22]])
    radius = np.array([0.045])
    start = np.linalg.norm(current.site("tip").xpos[:2] - target[0])
    rejected = 0
    for cycle in range(1, 61):
        trace = rollouts(model, current)
        batch = Batch(trace[None], target, centre, radius)
        full = choose(batch, conditional=False)
        sparse = choose(batch, conditional=True)
        np.testing.assert_array_equal(full.action, sparse.action)
        np.testing.assert_array_equal(full.cost, sparse.cost)
        winner = sparse.action[0]
        if winner < 0:
            raise RuntimeError("No feasible command. Stopping the simulation.")
        rejected += len(COMMANDS) - full.eligible[0]
        # Apply just the first 80 ms of the 240 ms plan, then replan.
        for step in range(1, 5):
            actual = advance(model, current, COMMANDS[winner])
            np.testing.assert_allclose(actual, trace[winner, step], rtol=0, atol=1e-10)
        error = np.linalg.norm(actual - target[0])
        if error < 0.025:
            break
    print(f"{cycle} matching commands, {rejected} infeasible rollouts")
    print(f"Tip error: {start:.4f} m -> {error:.4f} m")
    if error >= 0.025:
        raise RuntimeError("Goal tolerance not reached in 60 decisions.")


if __name__ == "__main__":
    run()
