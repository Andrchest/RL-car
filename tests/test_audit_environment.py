"""Environment regressions for step-level bookkeeping."""
from dataclasses import replace
import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from env.robotaxi import RobotaxiEnv, RobotaxiParams
from env.maps.schema import Obstacle
from helpers import make_map


@pytest.mark.parametrize('mode', ['stage1','stage2'])
def test_goal_crossing_uses_minimum_for_success_but_endpoints_for_reward(mode):
    params = replace(RobotaxiParams().with_reward_mode(mode), dt=.3)
    params,s = RobotaxiEnv.init_params(None, make_map(start=(20.,20.), goal=(22.25,20.)), params, initial_speed=15.)
    before=float(s.prev_goal_distance)
    _,out,reward,done,info = RobotaxiEnv.step(None,s,jnp.zeros(2),params)
    after=float(jnp.linalg.norm(out.vehicle.position-out.map.goal_position))
    assert bool(done) and float(info['min_goal_distance']) < 1. and after > 1.
    expected=100.-2.*params.dt + (2.*(before-after) if mode=='stage1' else 0.)
    assert float(reward)==pytest.approx(expected, abs=2e-5)
    assert float(out.prev_goal_distance)==pytest.approx(after)


def test_repeated_actions_are_reproducible_and_observation_is_43():
    import jax
    p,initial=RobotaxiEnv.init_params(None,make_map())
    outputs=[]
    for _ in range(2):
        s=initial
        for action in ([1.,.2],[-1.,-.3],[0.,0.]):
            obs,s,reward,done,info=RobotaxiEnv.step(None,s,jnp.array(action),p)
        assert obs.as_vector().shape==(43,)
        outputs.append((s,reward,done))
    for a,b in zip(jax.tree_util.tree_leaves(outputs[0]),jax.tree_util.tree_leaves(outputs[1])):
        np.testing.assert_array_equal(a,b)


def test_contact_diagnostics_aggregate_all_substeps(monkeypatch):
    from env.vehicle import dynamics
    from env.maps.jax_adapter import to_arrays
    from env.vehicle.state import VehicleState
    from env.vehicle.params import VehicleParams
    from env.vehicle.collisions import CollisionParams
    def advance(state, action, params, dt):
        return eqx.tree_at(lambda v: v.x, state, state.x + 1), {}
    def contact(state, arrays, params, cp):
        # Four substeps: impulses 2, 5, 1, 0; the last one has no contact.
        index=state.x.astype(jnp.int32)-1
        impulse=jnp.array([2.,5.,1.,0.])[index]
        depth=jnp.array([.2,.5,.1,0.])[index]
        active=impulse>0
        return state, {'contact_normals':jnp.array([[1.,0.]]),
                       'contact_points':jnp.reshape(jnp.array([state.x,0.]),(1,2)),
                       'contact_depths':jnp.array([depth]),'contact_active':jnp.array([active]),
                       'residual_contact_count':jnp.array(0),'contact_count':active.astype(jnp.int32),
                       'impulse':impulse,'penetration':depth/10,'max_penetration':depth}
    monkeypatch.setattr(dynamics,'substep_physics',advance)
    monkeypatch.setattr(dynamics.collisions_mod,'resolve',contact)
    _,diag=dynamics.simulate_step(VehicleState.create(),jnp.zeros(2),to_arrays(make_map()),
                                  VehicleParams(),CollisionParams(),1/60,4)
    assert int(diag['intra_step_contacts'])==3
    assert float(diag['impulse'])==5.
    assert float(diag['max_contact_penetration'])==.5
    assert float(diag['penetration'])==pytest.approx(.05)
    assert float(diag['contact_points'][0,0])==2.
    assert bool(diag['contact_active'][0])


def test_contact_info_includes_early_substep_contact():
    p,s = RobotaxiEnv.init_params(None, make_map(start=(20.,20.), goal=(80.,80.), obstacles=(Obstacle(25.,20.),)), initial_speed=15.)
    found=False
    for _ in range(40):
        _,s,_,_,info=RobotaxiEnv.step(None,s,jnp.zeros(2),p)
        if bool(info['contact_occurred']):
            found=True
            assert int(info['contact_count']) > 0
            assert float(info['contact_impulse']) > 0
            assert float(info['max_contact_penetration']) > 0
            assert bool(jnp.any(info['contact_active']))
            assert float(info['residual_penetration']) <= float(info['max_contact_penetration']) + 1e-4
            break
    assert found
