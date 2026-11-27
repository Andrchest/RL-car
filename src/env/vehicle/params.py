"""Vehicle parameters.

All physical constants live in exactly one frozen dataclass so that they can be
inspected, overridden and serialized instead of being scattered through the
formulas.  Frozen dataclasses are hashable, which lets them be used as *static*
``jax.jit`` arguments (the numerical arrays stay dynamic).

The values are engineering assumptions for an arcade-like sedan, not the
parameters of a real car; :mod:`docs/PHYSICS.md` lists them and explains which
ones need calibration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class VehicleParams:
    """Rigid-body + tyre parameters of the vehicle.

    The body footprint (:attr:`body_length` / :attr:`body_width`) is the *single*
    source of truth for the vehicle geometry: it drives the oriented bounding box
    used by the collision solver and the browser renderer, and
    :attr:`bounding_radius` (half the diagonal) is what the map validator inflates
    obstacles with.  Nothing else in the code base hard-codes a vehicle size.
    """

    # --- body ------------------------------------------------------------- #
    mass: float = 1000.0            # kg
    inertia_z: float = 1200.0       # kg m^2, yaw inertia
    wheelbase: float = 1.4          # m, front to rear axle
    track_width: float = 0.9        # m, left to right wheel
    #: Full body length along the heading (m). The collision box is ``length x width``.
    body_length: float = 2.0
    #: Full body width across the heading (m).
    body_width: float = 0.9

    # --- wheels ----------------------------------------------------------- #
    wheel_radius: float = 0.28      # m
    wheel_inertia: float = 1.2      # kg m^2 per wheel

    # --- steering --------------------------------------------------------- #
    max_steering_angle: float = 0.55    # rad at the wheel centre
    steering_rate: float = 1.5          # rad/s, actuator slew limit

    # --- tyres ------------------------------------------------------------ #
    tire_friction: float = 0.9      # mu, dimensionless
    #: Slip ratio at which the longitudinal force saturates.
    kappa_peak: float = 0.15
    #: Slip angle (rad) at which the lateral force saturates.
    alpha_peak: float = 0.12
    #: Regularisation speed (m/s) used in the slip denominators.
    slip_speed_eps: float = 1.0

    # --- longitudinal actuators ------------------------------------------- #
    #: Drive torque per *rear* wheel at full throttle (N m), RWD.
    max_drive_torque: float = 420.0
    #: Brake torque per wheel at full brake (N m).
    max_brake_torque: float = 500.0

    # --- resistances ------------------------------------------------------ #
    gravity: float = 9.81
    #: Rolling resistance coefficient (force = c_rr * m * g, opposed to motion).
    rolling_resistance: float = 0.015
    #: Aero drag factor (force = c_d * v * |v|), 0.5 * rho * Cd * A.
    drag_coefficient: float = 0.42

    # --- limits ----------------------------------------------------------- #
    #: Forward speed limit (m/s), hard safety envelope.
    max_speed: float = 15.0
    #: Reverse speed limit (m/s), applied to negative longitudinal velocity.
    max_reverse_speed: float = 5.0
    #: Speed below which the drive/brake mode may switch (m/s).  Without this
    #: hysteresis a command that opposes the motion would chatter between
    #: "brake" and "drive" around zero speed.
    direction_hysteresis: float = 0.15

    # --- derived quantities (properties so they cannot drift) ------------- #
    @property
    def weight(self) -> float:
        """Total vehicle weight (N)."""
        return self.mass * self.gravity

    #: Half length / half width of the collision box (m).
    @property
    def half_length(self) -> float:
        return 0.5 * self.body_length

    @property
    def half_width(self) -> float:
        return 0.5 * self.body_width

    @property
    def bounding_radius(self) -> float:
        """Radius of the disc circumscribing the body (half the diagonal).

        Used by the map validator/generator (conservative reachability test) and
        anywhere else that needs a rotation-invariant stand-in for the body.
        """
        return 0.5 * math.hypot(self.body_length, self.body_width)

    @property
    def max_forward_speed(self) -> float:
        """Alias of :attr:`max_speed` (explicit name at the call sites)."""
        return self.max_speed

    @property
    def wheel_load(self) -> float:
        """Constant vertical load per wheel (N): ``m g / 4``."""
        return self.mass * self.gravity / 4.0

    @property
    def max_tire_force(self) -> float:
        """Friction limit per wheel (N): ``mu * Fz``."""
        return self.tire_friction * self.wheel_load

    @property
    def max_drive_force(self) -> float:
        """Total longitudinal force at full throttle, ignoring tyre saturation."""
        return 2.0 * self.max_drive_torque / self.wheel_radius

    @property
    def max_brake_force(self) -> float:
        """Total longitudinal braking force at full brake."""
        return 4.0 * self.max_brake_torque / self.wheel_radius

    def with_overrides(self, **kwargs: float) -> "VehicleParams":
        unknown = set(kwargs) - set(self.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown vehicle parameter(s): {sorted(unknown)}")
        return replace(self, **kwargs)
