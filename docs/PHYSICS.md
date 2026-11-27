# Physics model

[Documentation guide](README.md) · [Environment report](../reports/assignment1.md)

The vehicle is a rigid body with four independently spinning wheels, rear-wheel
drive, Ackermann front steering and slip-based tyre forces. The model is
deliberately small: it captures acceleration, braking, cornering, load-free tyre
saturation, spinning wheels and impulse collisions, and it is stable at
standstill — but it is *not* a suspension, transmission or aero model.

## State and actions

| quantity | symbol | units | note |
| --- | --- | --- | --- |
| position | `x, y` | m | world frame |
| heading | `psi` | rad | 0 = +x, CCW positive |
| body velocity | `v_long, v_lat` | m/s | longitudinal / lateral |
| yaw rate | `r` | rad/s | |
| steering | `delta` | rad | centre wheel angle, rate limited |
| wheel spin | `omega[4]` | rad/s | FL, FR, RL, RR |
| wheel rotation | `phase[4]` | rad | for rendering only |

The action is a two-element vector clipped to `[-1, 1]`:

```
action = [throttle, steering]
  throttle  +1 full drive forward, 0 coast, -1 full drive backward
  steering  +1 full left, 0 straight, -1 full right
```

The action space stays two-dimensional (`[-1, 1] x [-1, 1]`); there is no
separate brake channel and no third component. NaN or infinite actions are
sanitised to `0` inside the jitted step, so a bad policy cannot poison the state.

### Longitudinal command: drive, brake, reverse

`throttle` is a *signed* command. The actuator mode is chosen from the command
and the current longitudinal velocity, with a hysteresis band
`direction_hysteresis = 0.15 m/s` around zero:

| command | moving forward (`v > +0.15`) | moving backward (`v < -0.15`) | at rest (`abs(v) <= 0.15`) |
| --- | --- | --- | --- |
| `+1` | drive forward | **brake** | drive forward |
| `0` | coast | coast | coast |
| `-1` | **brake** | drive backward | drive backward |

A command that opposes the motion therefore brakes first and only becomes
traction once the car is nearly stopped, so `+10 m/s` with `-1` decelerates
through zero instead of flipping the sign of the velocity. The hysteresis is what
keeps a command like `-1` at `v = +0.02 m/s` from chattering between "brake" and
"drive backwards" every substep.

Reverse is *not* a special motion path: the rear wheels receive a negative torque
(`drive_command * max_drive_torque`), `omega` becomes negative, and everything
downstream — slip ratio `kappa = (omega r - v_long) / max(|v_long|, eps)`, the
friction circle, the wheel spin equation, resistances, yaw response — is
symmetric in the sign of the velocity. Nothing multiplies by `sign(v_long)`.

Speed limits are separate and asymmetric:

```
-max_reverse_speed <= v_long <= max_speed        (5.0 and 15.0 m/s by default)
```

The longitudinal clamp keeps the sign, so it can never reverse the direction of
travel; an additional envelope clamp keeps `hypot(v_long, v_lat) <= max_speed`.

Steering while reversing inverts the response (`yaw_rate ~ v * tan(delta) / L`
with `v < 0`), which falls out of the dynamics and is asserted in
`tests/test_reverse.py`.

## Substep loop

One external step is `dt = 1/60 s`, executed as `substeps = 4` physics
sub-steps of `1/240 s` each. Per sub-step:

1. **Steering actuator** — rate limited to `steering_rate = 1.5 rad/s`:
   `delta_new = delta + clip(delta_target - delta, -rate*dt, +rate*dt)`.
2. **Ackermann geometry** — inner and outer front wheel angles
   `atan2(tan(delta), 1 ∓ (t/2) tan(delta) / L)`, where `L = 1.4 m` is the
   wheelbase and `t = 0.9 m` the track. Rear wheels stay straight. Centre angles
   beyond the geometrically feasible range are clamped (the actuator limit of
   `0.55 rad` never reaches it).
3. **Contact kinematics** — the contact velocity of wheel *i* at body position
   `(x_w, y_w)` is `(v_long - r*y_w, v_lat + r*x_w)`, rotated into the wheel frame
   by that wheel's steering angle.
4. **Slip** with regularised denominators (finite at standstill):

   ```
   kappa = (omega*r_w - v_long_w) / max(|v_long_w|, slip_speed_eps)
   alpha = atan2(v_lat_w, max(|v_long_w|, slip_speed_eps))
   ```

5. **Tyre force** — one expression gives a linear tyre, saturation and an
   elliptical friction circle:

   ```
   s      = hypot(kappa/kappa_peak, alpha/alpha_peak)
   |F|    = mu * Fz * min(s, 1)
   F      = |F| * (kappa/kappa_peak, -alpha/alpha_peak) / max(s, 1e-6)
   ```

   with `Fz = m g / 4 = 2452.5 N` and `mu Fz = 2207.25 N` per wheel.
6. **Wheel spin** `I_w * domega/dt = T_drive + T_brake - F_x * r_w`, integrated
   with **8 internal sub-cycles** per physics sub-step. The wheel time constant
   (`I/(mu Fz r) ≈ 0.5 ms`) is much shorter than the body one; without
   sub-cycling the explicit Euler update oscillates at low speed. The mean
   longitudinal and lateral forces over those same internal cycles are applied
   to the body, so wheel reaction and body contact impulses agree. Braking torque
   is clipped to the value that stops the wheel in the sub-step, and a brake may
   never reverse a wheel (no creep after stopping).
7. **Body forces**, including the Coriolis terms that come from writing the
   equations in a rotating frame:

   ```
   a_long = sum(F_x)/m + r*v_lat
   a_lat  = sum(F_y)/m - r*v_long
   a_yaw  = sum(M_z)/I_z
   ```

8. **Resistance** — rolling plus quadratic aero drag, applied as a velocity
   *factor* so it can slow the car but never push it backwards:

   ```
   F = c_rr*m*g + c_d*v^2 ,  factor = max(0, 1 - F*dt/(m*max(v,1e-6)))
   ```

9. **Speed envelope** — the velocity is rescaled if `|v| > max_speed`.
10. **Pose** with semi-implicit Euler using the *new* heading for the position
    update (the wheels' angular positions are advanced as well).

## Collisions

The collision body is an **oriented bounding box**: `body_length x
body_width = 2.0 x 0.9 m`, centred on the centre of mass and rotated with
`heading`. The four wheels have no individual collision shapes (documented
simplification); the car still *drives* through its four wheels, only the contact
geometry is a box.

### box vs disc (obstacles)

The disc centre is transformed into the body frame and clamped onto the box:

```
d      = c_obstacle - p_centre            (body frame)
q      = clamp(d, -half_size, +half_size)  (closest point on the box)
n_body = -(d - q) / |d - q|                (normal, points into the car)
depth  = r_obstacle - |d - q|
```

When the disc centre is **inside** the box, `d == q` and `|d - q| = 0`, so the
standard form divides by zero. That case switches to minimum translation: the
nearest face is chosen from `half_length - |d_u|` and `half_width - |d_v|`, the
normal is the outward face normal negated, and the depth is the distance to that
face plus the obstacle radius. Both branches are finite for every input and are
covered by `test_normal_is_defined_when_the_disc_centre_is_inside_the_box`.

### box vs arena wall (polygon edges)

Each edge contributes **two** contacts, one per corner of the penetrating face:

```
inward  = (-e_y, e_x) / |e|              (arena ring is CCW: inside is on the left)
h       = (p_centre - a) . inward         (signed distance of the centre of mass)
e_box   = hl |u . inward| + hw |v . inward|   (box extent along the normal)
depth   = e_box - h                       (per corner: -(corner - a) . inward)
```

Two contacts instead of one is what makes a flush side contact a proper
manifold: the friction impulses at the two corners cancel, so sliding along a
wall does not spin the car (asserted by
`test_wall_manifold_does_not_invent_torque_when_flush`). A corner-first impact
activates only one of the two corners.

The plane test alone is not enough for **non-convex** arenas (a box in one arm of
an L can be "behind" the infinite line of an unrelated wall), so a corner is only
reported when it projects inside the edge *segment*.

### Impulses

```
r      = point - centre_of_mass
v_c    = v + omega x r
k_n    = 1/m + (r x n)^2 / I_z
j_n    = -(1 + e_eff) * min(v_c . n, 0) / k_n     # only closing contacts
j_t    = -|v_t| / k_t,   |j_t| <= mu_c * j_n
v     += (j_n n + j_t t) / m
omega += (r x (j_n n + j_t t)) / I_z
```

`e_eff` is the restitution (`0.2`) for a real impact and `0` when the approach
speed is below `restitution_threshold = 0.5 m/s`, which is what stops a resting
box from buzzing. Because the impulse is applied at the true contact point, a
non-central hit produces yaw torque through the lever arm `r` — no torque is
injected "because it was a side hit".

Resolution is a **Jacobi sweep** (`iterations = 3`, impulses within each
normal or friction phase scaled by `1/n_contacts`). Friction is computed after
applying the normal sweep, accounting for their rotational coupling. Then come
`positional_correction = 0.85` passes,
two exact depenetration passes and a final zero-restitution pass. (`slop = 1e-4`
is a reserved tolerance that is currently *not* subtracted from the correction:
the solver removes the whole depth, which keeps the residual penetration at 0.) Diagnostics report the contacts that were *detected*
(before the impulses), because a resting contact is fully separated afterwards
and would otherwise look contact-free. `info.contact_count` sums contact
counts across substeps, `contact_impulse` is the maximum per-contact impulse,
`max_contact_penetration` is maximum detected depth, and `penetration` is the
maximum residual depth after resolution across the substeps. The visualised
contact is selected from a substep with a maximum impulse (or first contact).

Measured residual penetration over the whole test suite is **< 1e-3 m**
(`test_obb_collisions.py`, `test_collisions.py`); the energy ratio of a passive
impact is `<= 1.0` for restitution `0, 0.5, 1.0`
(`test_passive_contact_never_adds_energy`).

At `max_speed = 15 m/s` the car moves `0.0625 m` per physics sub-step.
Tests cover selected full-speed impacts, but there is no swept CCD and these
cases do not prove the absence of tunnelling in every configuration.

**Collisions never terminate the episode** — they cost speed and therefore time.

## Parameters

| parameter | value | note |
| --- | --- | --- |
| `mass` | 1000 kg | |
| `inertia_z` | 1200 kg·m² | yaw |
| `wheelbase` | 1.4 m | front to rear axle |
| `track_width` | 0.9 m | left to right |
| `body_length`, `body_width` | 2.0 × 0.9 m | **the collision box** (drawing uses the same numbers) |
| `bounding_radius` | 1.0966 m | half the body diagonal, used by the map validator |
| `wheel_radius` | 0.28 m | |
| `wheel_inertia` | 1.2 kg·m² | per wheel |
| `max_steering_angle` | 0.55 rad | at the wheel centre |
| `steering_rate` | 1.5 rad/s | actuator slew |
| `tire_friction` | 0.9 | `mu` |
| `kappa_peak`, `alpha_peak` | 0.15, 0.12 rad | saturation slips |
| `slip_speed_eps` | 1.0 m/s | regularisation |
| `max_drive_torque` | 420 N·m | per rear wheel |
| `max_brake_torque` | 500 N·m | per wheel |
| `rolling_resistance` | 0.015 | `c_rr` |
| `drag_coefficient` | 0.42 | `0.5 rho Cd A` |
| `max_speed` | 15 m/s | forward envelope |
| `max_reverse_speed` | 5.0 m/s | reverse envelope |
| `direction_hysteresis` | 0.15 m/s | drive/brake mode switch band |
| `restitution` | 0.2 | contact restitution |
| `collision_friction` | 0.5 | contact friction |
| `restitution_threshold` | 0.5 m/s | below this a contact is resting (`e = 0`) |

The model does not limit wheel angular velocity: sustained wheelspin at low
friction can produce very large `wheel_omega` and observation values. This is a
known modelling limitation, not a numerical wheel-speed clamp.

Derived: drive force ≈ 3000 N (tyre-limited to 2207 N per wheel), brake force
≈ 7143 N, friction limit 2207 N per wheel.

Historical longitudinal measurements below predate the audited wheel-force
fix and should be remeasured before use:

| quantity | measured |
| --- | --- |
| 0 → 10 m/s | 3.95 s |
| 0 → 15 m/s (speed limit) | 5.87 s |
| average acceleration over the first second | 2.36 m/s² |
| braking 15 m/s → 0 | 2.53 s (mean 5.92 m/s²) |
| 0 → reverse 5 m/s | 2.0 s (`-1` from rest) |
| 15 m/s → 0 → reverse 5 m/s | 4.4 s with `-1` held (brake, stop, reverse) |

## Verified behaviour

All of the following are asserted in `tests/test_vehicle_dynamics.py`,
`tests/test_steering.py`, `tests/test_collisions.py`, `tests/test_obb_collisions.py`
and `tests/test_reverse.py`:

| property | result |
| --- | --- |
| standing still, zero action, 10 s | drift < 1e-3 m, no NaN |
| full throttle from rest | accelerates within the configured speed envelope |
| coasting from forward speed | rolling resistance and drag slow the car |
| braking from forward speed | decelerates through the brake/reverse transition without an instantaneous sign flip |
| reversing from rest | `v_long < 0` immediately, all four `wheel_omega < 0` |
| reverse steering | yaw response inverted (as in a real car) |
| reverse speed limit | saturates at `-max_reverse_speed = -5 m/s` |
| 10 000 random actions | finite, speed ≤ 15 m/s, steering ≤ 0.55 rad |
| steering left/right | yaw rate changes sign, Ackermann inner wheel turns more |
| low friction (0.4 vs 0.9) | smaller yaw rate, tyres saturate earlier |
| head-on at 15 m/s | never passes the obstacle, penetration < 1e-3 m |
| corner impact | yaw rate changes sign with the impact side |
| sliding contact | keeps most of its speed, no head-on rebound |
| passive impact, e <= 1 | kinetic energy ratio <= 1.0 (no energy injection) |
| 20 000 random actions incl. reverse | no NaN, speed within limits |

## What is intentionally missing

* No load transfer: `Fz` is constant, so trail-braking and body roll are absent.
* No suspension, no camber, no toe, no tyre relaxation length.
* No gearbox, no clutch, no engine torque curve: reverse uses the same drive
  torque as first gear, only the speed limit differs.
* The collision body is a box; the wheels are not separate collision shapes.
* No aerodynamic yaw moment, no rolling resistance anisotropy.
* Saturation depends on maneuver and friction settings; historical force-utilization measurements do not establish the behavior of every driving condition.
* The map validator inflates obstacles with the *circumscribed* disc of the box
  (1.0966 m), which is conservative: it can reject a map the box could pass.

These are model limitations, not effects that training removes.
