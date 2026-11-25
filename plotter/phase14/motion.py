"""Calculate time parametrization, force, and a conservative XY/Z planning surrogate."""
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lsim

from .geometry import curvature, stations, unit


@dataclass
class Phase:
    kind: str
    time: np.ndarray
    xy: np.ndarray
    z: np.ndarray
    xy_speed: np.ndarray
    xy_acceleration: np.ndarray
    owner: int
    z_speed: np.ndarray
    z_acceleration: np.ndarray
    stroke_index: int = -1
    s: np.ndarray | None = None
    tangential_acceleration: np.ndarray | None = None
    target_force: np.ndarray | None = None
    force: np.ndarray | None = None
    actual_z: np.ndarray | None = None
    width: np.ndarray | None = None
    ink: np.ndarray | None = None
    contact: np.ndarray | None = None
    curvature: np.ndarray | None = None
    desired_speed: np.ndarray | None = None
    z_profile: object | None = None
    info: dict = field(default_factory=dict)


def smoothstep(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3-2*x)


def pulse_velocity(progress, gesture):
    # Integrate the temporal pulse mixture on a virtual clock, then invert arclength.
    # The ordered Bézier geometry remains the path; there is no fitted vector ΣΛ model.
    time = np.linspace(0, 1.42, 190)
    active = np.maximum(time+.04, .001)
    def density(x, c, w):
        return np.exp(-.5*(np.log(x/c)/w)**2)/x

    primary = density(active, .48 if gesture.ending == "dot" else .52, .48)
    for at in gesture.turns:
        primary += .54*density(np.maximum(active-.72*at, .001), .22, .46)
    if gesture.ending in {"hook", "sweep"}:
        primary += (1.65 if gesture.ending=="sweep" else 1.25)*density(
            np.maximum(active-.73, .001), .26, .38)
    distance = np.r_[0, np.cumsum((primary[:-1]+primary[1:])*.5)]
    envelope = np.interp(progress, distance/distance[-1], primary/primary.max())
    return .30+.70*envelope


def unconstrained_speed(s, curve_k, turn, gesture, human, rhythm, incoming, outgoing):
    q = s/s[-1]
    turners = gesture.turns
    length_boost = .51 + .49*(1-np.exp(-s[-1]/2.3))
    base = human.normal_speed_mm_s * rhythm * length_boost
    curvature_penalty = (1+(1.55*np.abs(curve_k))**2)**(-1/6)
    curve_ceiling = human.fine_curve_speed_mm_s + (base-human.fine_curve_speed_mm_s)*curvature_penalty
    demand = base*pulse_velocity(q, gesture)*curvature_penalty
    friction = np.prod([1-.22*np.exp(-.5*((q-at)/.057)**2) for at in turners], axis=0) if turners else 1.
    demand *= friction
    approach = (1-smoothstep(q/.17)) * (2.5 + 4.5*incoming)
    released = {"stop": .07, "dot": .38, "hook": .80, "sweep": .98}[gesture.ending]
    flourish = human.flourish_speed_mm_s * length_boost * (.87+.13*outgoing)
    tail = smoothstep((q-.66)/.34)
    top = np.where(np.abs(turn) > .13, curve_ceiling+.8, max(base, flourish))
    demand = np.minimum(np.maximum(demand, approach)*(1-tail) + (released*flourish*curvature_penalty)*tail, top)
    if gesture.ending == "dot":
        demand = np.minimum(demand, human.fine_curve_speed_mm_s*.90)
    return np.maximum(demand, 1.0)


def speed_envelope(s, cap, max_tangential, start, end):
    v = cap.copy()
    v[0], v[-1] = min(start, v[0]), min(end, v[-1])
    work = 2*max_tangential*np.diff(s)
    for i in range(len(work)):
        v[i+1] = min(v[i+1], np.sqrt(v[i]**2+work[i]))
    for i in range(len(work)-1, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i+1]**2+work[i]))
    return v


def target_force(progress, k, gesture, force_scale, rhythm):
    q = progress
    onset = .22 + .35*smoothstep(q/.24)
    turn_pressure = np.minimum(.14, .17*np.abs(k)/(1+np.abs(k)))
    else_force = {"stop": .64, "dot": .28, "sweep": .065, "hook": .105}[gesture.ending]
    release = smoothstep((q-({"stop": .83, "dot": .67, "hook": .78, "sweep": .57}[gesture.ending])) /
                         ({"stop": .17, "dot": .33, "hook": .22, "sweep": .43}[gesture.ending]))
    if gesture.ending == "hook":
        onset += .105*np.exp(-.5*((q-.70)/.10)**2)
    if gesture.ending == "dot":
        onset += .125*np.exp(-.5*((q-.50)/.14)**2)
    return force_scale * (onset + turn_pressure)*(1-release)*rhythm + force_scale*else_force*release


def draw_phase(xy, s, distance_error, gesture, owner, index, human, pen, machine, rhythm, incoming, outgoing):
    k, turn = curvature(xy, s)
    wanted = unconstrained_speed(s, k, turn, gesture, human, rhythm, incoming, outgoing)
    caps = wanted.copy()
    max_tangent = human.tangent_acceleration_mm_s2
    if machine:
        end_cap = machine.xy_flourish_speed_mm_s if gesture.ending in {"hook", "sweep"} else machine.xy_draw_speed_mm_s
        caps = np.minimum(caps, machine.xy_draw_speed_mm_s +
                          max(0, end_cap-machine.xy_draw_speed_mm_s)*smoothstep((s/s[-1]-.56)/.44))
        tangent_budget = .62 * machine.xy_acceleration_mm_s2
        normal_budget = .55 * machine.xy_acceleration_mm_s2
        caps = np.minimum(caps, np.sqrt(normal_budget / np.maximum(abs(k), 1e-8)))
        caps = np.minimum(caps, machine.junction_delta_mm_s/np.maximum(2*np.sin(abs(turn)/2), 1e-8))
        # Bound the time of each hypothetical linear block, including the shortest.
        block = np.diff(s)/machine.min_segment_s
        caps = np.minimum(caps, np.minimum(np.r_[np.inf, block], np.r_[block, np.inf]))
        v = speed_envelope(s, caps, tangent_budget, 0., 0.)
    else:
        exit_speed = {"stop": .0, "dot": .0, "hook": 16., "sweep": 30.}[gesture.ending]
        v = speed_envelope(s, caps, max_tangent, 5.+4.*incoming, exit_speed)
    time = np.r_[0, np.cumsum(2*np.diff(s)/np.maximum(1e-7, v[:-1]+v[1:]))]
    ideal_force = target_force(s/s[-1], gaussian_filter1d(k, 1.4), gesture, pen.reference_force_n, rhythm)
    stiffness = machine.holder_stiffness_n_per_mm if machine else 2.2
    command_force = ideal_force
    if machine and machine.z_force_tracking < 1.:
        command_force = np.maximum(
            .13*pen.reference_force_n,
            ideal_force*machine.z_force_tracking + np.mean(ideal_force)*(1-machine.z_force_tracking))
    z = -command_force/stiffness
    if machine:
        z -= machine.z_backlash_mm
    z_spline = CubicSpline(time, z, bc_type="clamped")
    checked = np.sort(np.r_[time, (time[1:]+time[:-1])*.5])
    first_derivative = z_spline(checked, 1)
    second_derivative = z_spline(checked, 2)
    # A cubic segment's first derivative has an extremum where the second derivative is zero.
    z_extrema = z_spline.derivative(2).roots(extrapolate=False)
    z_extrema = z_extrema[np.isfinite(z_extrema)]
    peak_z_speed = float(max(np.max(abs(first_derivative)), np.max(abs(z_spline(z_extrema, 1)), initial=0.)))
    peak_z_acceleration = float(np.max(abs(second_derivative)))
    block_dt = np.diff(time)
    block_velocity = np.diff(xy, axis=0) / block_dt[:, None]
    block_accel = np.linalg.norm(np.diff(block_velocity, axis=0), axis=1)/((block_dt[:-1]+block_dt[1:])*.5)
    z_stretch, block_stretch = 1., 1.
    if machine:
        z_stretch = max(1., peak_z_speed/machine.z_speed_mm_s,
                        np.sqrt(peak_z_acceleration/machine.z_acceleration_mm_s2))
        block_stretch = max(1., np.sqrt(float(block_accel.max())/machine.xy_acceleration_mm_s2))
    stretch = max(z_stretch, block_stretch)
    dt = time*stretch
    realized_speed = v/stretch
    tangential = np.gradient(realized_speed, dt)
    acceleration = np.hypot(tangential, realized_speed**2*k)
    phase = Phase("stroke", dt, xy, z, realized_speed, acceleration, owner, z_spline(time, 1)/stretch,
                  z_spline(time, 2)/stretch**2, stroke_index=index, s=s, tangential_acceleration=tangential,
                  target_force=ideal_force, curvature=k, desired_speed=wanted,
                  z_profile=CubicSpline(dt, z, bc_type="clamped"))
    phase.info = {
        "ending": gesture.ending, "turn_progress": list(gesture.turns), "path_length_mm": float(s[-1]),
        "break_count": len(time)-1, "sampled_chord_error_bound_mm": distance_error,
        "min_block_time_s": float(np.diff(dt).min()),
        "max_block_length_mm": float(np.diff(s).max()),
        "max_block_mean_acceleration_mm_s2": float(block_accel.max()/stretch**2),
        "peak_junction_delta_mm_s": float((2*np.sin(abs(turn)/2)*realized_speed).max()),
        "ideal_request_peak_mm_s": float(wanted.max()), "z_sync_time_factor": float(z_stretch),
        "block_acceleration_time_factor": float(block_stretch), "applied_time_factor": float(stretch),
        "bounded_peak_z_speed_mm_s": peak_z_speed/stretch,
        "bounded_peak_z_acceleration_mm_s2": peak_z_acceleration/stretch**2,
        "entry_alignment": incoming, "exit_alignment": outgoing,
    }
    return phase


def motion_time(distance, max_speed, max_accel, minimum):
    return max(minimum, 1.875*distance/max_speed, np.sqrt(5.774*distance/max_accel))


def transition(kind, start, end, z0, z1, owner, human, machine, stroke_index, minimum=.015):
    length = np.linalg.norm(end-start)
    air_speed = machine.xy_travel_speed_mm_s if machine else human.air_speed_mm_s
    air_accel = machine.xy_acceleration_mm_s2 if machine else human.tangent_acceleration_mm_s2
    z_speed, z_accel = (machine.z_speed_mm_s, machine.z_acceleration_mm_s2) if machine else (16., 480.)
    duration = max(motion_time(length, air_speed, air_accel, minimum),
                   motion_time(abs(z1-z0), z_speed, z_accel, minimum))
    time = np.linspace(0, duration, max(5, int(np.ceil(duration/.010))+1))
    u = time/duration
    ease = u**3*(10-15*u+6*u*u)
    first = 30*u*u*(u-1)**2/duration
    second = 60*u*(u-1)*(2*u-1)/duration**2
    def z_profile(at):
        q = np.clip(at/duration, 0, 1)
        return z0+(z1-z0)*q**3*(10-15*q+6*q*q)

    return Phase(kind, time, start + (end-start)*ease[:, None], z0+(z1-z0)*ease,
                 length*first, length*abs(second), owner, (z1-z0)*first, (z1-z0)*second,
                 stroke_index, z_profile=z_profile)


def moving_entry_or_exit(phase, axis, speed, entering):
    # Synthesize the last/first part of the free pen motion with the contact tangent.
    duration = phase.time[-1]
    u = phase.time/duration
    offset = (u*u-1) if entering else (2*u-u*u)
    phase.xy += (speed*duration*.5*offset)[:, None]*axis
    phase.xy_speed = speed*(u if entering else 1-u)
    phase.xy_acceleration = np.full_like(u, speed/duration)
    return phase


def directions(records, index):
    record = records[index]
    curve, gesture = record["curve"], record["gesture"]
    start, end = curve[0, 0], curve[-1, -1]
    heading_a, heading_b = gesture.entry_direction, gesture.exit_direction
    prior = records[index-1]["curve"][-1, -1] if index else start
    nxt = records[index+1]["curve"][0, 0] if index+1<len(records) else end
    incoming = float(max(0., np.array([np.cos(heading_a), np.sin(heading_a)]) @ unit(start-prior)))
    outgoing = float(max(0., np.array([np.cos(heading_b), np.sin(heading_b)]) @ unit(nxt-end)))
    return incoming, outgoing


def with_force(phases, pen, machine, clearance, enabled):
    response = None
    if machine:
        end = phases[-1].time[-1]
        regular = np.linspace(0, end, max(20, int(end*650)+1))
        sample_clock = np.maximum(0, regular-machine.holder_delay_s)
        boundaries = [p.time[-1] for p in phases]
        splits = np.searchsorted(sample_clock, boundaries, side="right")
        delayed = np.empty_like(regular)
        for phase, left, right in zip(phases, np.r_[0, splits[:-1]], splits, strict=True):
            delayed[left:right] = phase.z_profile(sample_clock[left:right]-phase.time[0])
        resonance = 2*np.pi*machine.holder_resonance_hz
        _, response, _ = lsim(([resonance**2], [1., 2*machine.holder_damping_ratio*resonance,
                                              resonance**2]), delayed-clearance, regular, interp=True)
        response += clearance
    ink_flow = 0.
    for phase in phases:
        phase.actual_z = np.interp(phase.time, regular, response) if response is not None else phase.z.copy()
        surface = machine.z_surface_offset_mm + machine.z_backlash_mm if machine else 0.
        stiffness = machine.holder_stiffness_n_per_mm if machine else 2.2
        force = stiffness * np.maximum(0., -phase.actual_z-surface)
        phase.contact = force > .022 * pen.reference_force_n
        if enabled:
            phase.force = force
            phase.width, phase.ink, ink_flow = ink_response(phase, force, pen, ink_flow)
        else:
            phase.width = np.where(phase.contact, pen.nominal_line_width_mm, 0.)
            phase.ink = phase.contact.astype(float)*.88


def ink_response(phase, force, pen, previous):
    fraction = np.clip(force/pen.reference_force_n, 0., 1.7)
    speed = phase.xy_speed
    # The fitted recorder may eventually replace these ball, ink and paper coefficients.
    contact_ramp = smoothstep(fraction/.24)
    load = .78 + pen.width_force_gain*np.sqrt(fraction + 1e-9)
    rolling = 1.045 - .145*speed/(speed+21.)
    width = np.minimum(.92*pen.ball_diameter_mm, pen.nominal_line_width_mm*load*rolling*contact_ramp)
    flow = contact_ramp * (.68+.27*smoothstep(fraction)) * (1-.26*speed/(15.+speed))
    target = flow.copy()
    flow[0] = previous
    for i, dt in enumerate(np.diff(phase.time), 1):
        weight = -np.expm1(-dt/pen.ink_response_s)
        flow[i] = flow[i-1] + weight*(target[i]-flow[i-1])
    return np.where(phase.contact, width, 0.), np.where(phase.contact, flow, 0.), float(flow[-1])


def simulate(records, human, pen, machine=None, *, speed_only=False):
    phases, clock = [], 0.
    clearance = machine.lift_clearance_mm if machine else .42
    air_position = None

    def add(phase):
        nonlocal clock
        phase.time += clock
        clock = float(phase.time[-1])
        phases.append(phase)

    for index, entry in enumerate(records):
        curve, gesture, owner = entry["curve"], entry["gesture"], entry["glyph_index"]
        incoming, outgoing = directions(records, index)
        rhythm = 1 + .052*np.sin(.82*owner) + .044*(incoming-outgoing)
        xy, s, error = stations(curve, machine.max_segment_mm if machine else .165,
                                machine.chord_tolerance_mm if machine else .018)
        ink_human, ink_pen = human, pen
        if profile := entry.get("motion_profile"):
            speed = profile["speed"]
            ink_human = replace(human, normal_speed_mm_s=human.normal_speed_mm_s*speed,
                                flourish_speed_mm_s=human.flourish_speed_mm_s*speed,
                                fine_curve_speed_mm_s=human.fine_curve_speed_mm_s*speed,
                                contact_pause_s=human.contact_pause_s*profile["contact"])
            ink_pen = replace(pen, reference_force_n=pen.reference_force_n*profile["pressure"])
        p = draw_phase(xy, s, error, gesture, owner, index, ink_human, ink_pen, machine, rhythm, incoming, outgoing)
        start, end = xy[0], xy[-1]
        approach = transition("approach", start, start, clearance, p.z[0], owner, human, machine, index)
        lift = transition("lift", end, end, p.z[-1], clearance, owner, human, machine, index)
        if machine is None:
            moving_entry_or_exit(approach, unit(xy[1]-xy[0]), p.xy_speed[0], True)
            if gesture.ending in {"hook", "sweep"}:
                moving_entry_or_exit(lift, unit(xy[-1]-xy[-2]), p.xy_speed[-1], False)
        if air_position is not None and np.linalg.norm(air_position-approach.xy[0]) > 1e-7:
            add(transition("travel", air_position, approach.xy[0], clearance, clearance, owner, human, machine, index))
        add(approach)
        add(p)
        pause = ink_human.contact_pause_s if gesture.ending=="stop" else (.005 if gesture.ending=="dot" else 0.)
        if pause:
            add(transition("dwell", end, end, p.z[-1], p.z[-1], owner, human, machine, index, pause))
        add(lift)
        air_position = lift.xy[-1]
    with_force(phases, pen, machine, clearance, not speed_only)
    return phases
