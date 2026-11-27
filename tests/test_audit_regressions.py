"""Independent invariants for the physics and episode semantics."""
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from env.robotaxi import RobotaxiEnv, RobotaxiParams
from env.vehicle.state import VehicleState
from env.vehicle.params import VehicleParams
from env.vehicle.dynamics import substep_physics
from env.vehicle.collisions import CollisionParams, _apply_impulses, gather_contacts, resolve
from helpers import make_map
from env.maps.schema import Obstacle
from env.maps.jax_adapter import to_arrays


@pytest.mark.parametrize('v,omega', [(0.,1.), (0.,-1.), (0.3,0.), (-0.3,0.), (2.,1.), (-2.,-1.)])
def test_contact_impulse_matches_wheel_reaction(v, omega):
    p = replace(VehicleParams(), rolling_resistance=0., drag_coefficient=0.)
    s = VehicleState.create(v_long=v, wheel_omega=jnp.array([0.,0.,omega,omega]))
    out, _ = substep_physics(s, jnp.zeros(2), p, 1/240)
    def momentum(x):
        return p.mass * float(x.v_long) + p.wheel_inertia / p.wheel_radius * float(jnp.sum(x.wheel_omega))
    assert momentum(out) == pytest.approx(momentum(s), abs=5e-4)


@pytest.mark.parametrize('e', [0., .2, .5, 1.])
@pytest.mark.parametrize('friction', [0., .5])
@pytest.mark.parametrize('offset,lat,yaw', [(0.,0.,0.),(-.443619,-3.910479,-2.535807),(0.,5.,0.)])
def test_passive_contact_no_energy_injection(e, friction, offset, lat, yaw):
    p = VehicleParams()
    m = to_arrays(make_map(start=(20.,20.), goal=(80.,80.), obstacles=(Obstacle(35.,20.),)))
    s = VehicleState.create(x=33.100006,y=20.+offset, v_long=10.855226,v_lat=lat,yaw_rate=yaw)
    contacts = gather_contacts(s,m,p)
    assert bool(jnp.any(contacts['active']))
    def energy(x): return .5*p.mass*float(x.v_long**2+x.v_lat**2)+.5*p.inertia_z*float(x.yaw_rate**2)
    for _ in range(3):
        new, _ = _apply_impulses(s, contacts, p, CollisionParams(restitution=e, friction=friction))
        assert energy(new) <= energy(s) + .05
        s = new


def test_simultaneous_wall_and_obstacle_contacts_are_passive():
    p=VehicleParams()
    m=to_arrays(make_map(obstacles=(Obstacle(2.5,2.),)))
    s=VehicleState.create(x=.8,y=2.,v_long=-7.,v_lat=4.,yaw_rate=2.)
    assert int(jnp.sum(gather_contacts(s,m,p)['active'])) >= 2
    def energy(x): return .5*p.mass*float(x.v_long**2+x.v_lat**2)+.5*p.inertia_z*float(x.yaw_rate**2)
    for _ in range(4):
        new,_=resolve(s,m,p,CollisionParams(restitution=1.,friction=.5))
        assert energy(new) <= energy(s)+.05
        s=new


def test_random_passive_impacts_do_not_gain_energy():
    p = VehicleParams()
    m = to_arrays(make_map(obstacles=(Obstacle(35.,20.),)))
    rng = np.random.default_rng(112358)
    values = jnp.asarray(np.column_stack((rng.uniform(-.7,.7,512), rng.uniform(1,15,512),
                                           rng.uniform(-10,10,512), rng.uniform(-3,3,512))), dtype=jnp.float32)
    def one(row):
        s=VehicleState.create(x=33.1,y=20.+row[0],v_long=row[1],v_lat=row[2],yaw_rate=row[3])
        out,_=resolve(s,m,p,CollisionParams(restitution=1.,friction=.5))
        def energy(x): return .5*p.mass*(x.v_long**2+x.v_lat**2)+.5*p.inertia_z*x.yaw_rate**2
        return energy(s),energy(out)
    before,after=jax.jit(jax.vmap(one))(values)
    assert np.all(np.asarray(after) <= np.asarray(before)*1.00001 + .03)


@pytest.mark.parametrize('speed', [-5., 10.])
def test_initial_speed_is_pure_rolling(speed):
    p,s = RobotaxiEnv.init_params(None, make_map(), initial_speed=speed)
    np.testing.assert_allclose(s.vehicle.wheel_omega, speed/p.vehicle.wheel_radius, rtol=1e-6)


@pytest.mark.parametrize('terminal', ['goal', 'timeout'])
def test_full_terminal_pytree_is_frozen_even_in_contact(terminal):
    p,s = RobotaxiEnv.init_params(None, make_map())
    v = eqx.tree_at(lambda x:(x.x,x.v_long), s.vehicle, (jnp.array(.5),jnp.array(-5.)))
    s = eqx.tree_at(lambda x:(x.vehicle,x.goal_reached,x.time), s,
                    (v,jnp.array(terminal=='goal'),jnp.array(p.max_episode_steps if terminal=='timeout' else 0)))
    for _ in range(3):
        _,out,reward,done,_ = RobotaxiEnv.step(None,s,jnp.array([1.,1.]),p)
        for a,b in zip(jax.tree_util.tree_leaves(s),jax.tree_util.tree_leaves(out)):
            np.testing.assert_array_equal(a,b)
        assert float(reward)==0 and bool(done)
        s=out
