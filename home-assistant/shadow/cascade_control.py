"""First-principles single-room cascade thermostat control.

Architecture:
- Each zone is governed independently by its own home actuator (no global single-owner
  token or cross-zone assistance hijacking).
- Outer loop (temperature): computes desired effort (`off`, `idle`, `cruise`, `boost`)
  from the zone's authoritative reading, target, and single filtered slope.
- Inner loop (power): steps the AC's integer setpoint directly against live electrical
  power (`off` / `fan` / `compressor`) so the unit ignites promptly and modulates into
  quiet low-frequency cruise without brittle offset, maintenance, or coast learners.
- Whole-house coordination enforces only two physical safety constraints:
  1. Coupled zones (or all zones when `opposite_operation` is disabled) cannot actively
     drive opposite thermal directions simultaneously.
  2. Peer comfort risk is diagnostic only when occupied-fan control is enabled.
"""
from math import inf

from fusion import fuse
from house_policy import ACTIVE, POLICY, TEMP_EPSILON
from model import automatic_setpoint, increases_output, numeric, setpoint_bounds
from pilot_gate import credible_output, current_power_evidence
from service import POWER_REPORT_GAP_SECONDS, compressor_cutoff
from topology import fingerprint, sensor_reading, zone_target
import zone_model
from presence_control import fan_quiet, presence
from zone_control import (
    DIRECTION,
    add_points,
    allocation_scope,
    feedback_lag,
    learn_report_intervals,
    quiet_power,
    recent_slope,
    report_overdue,
    season,
    trend,
    unit_conditions,
    interval_power,
)


CASCADE_DEFAULTS = {
    "cascade_control": 1,
    "compressor_min_watts": 45.0,
    "cruise_max_watts": 260.0,
    "boost_min_watts": 240.0,
    "cascade_start_dwell_seconds": 600,
    "cascade_start_span_seconds": 300,
    "cascade_boost_error_c": 0.6,
    "cascade_idle_error_c": -0.25,
    "cascade_ignite_wait_seconds": 240,
    "cascade_heat_ignite_wait_seconds": 480,
    "cascade_modulate_wait_seconds": 180,
    "cascade_boost_wait_seconds": 480,
    "cascade_hysteresis_lock_seconds": 900,
    "cascade_forecast_seconds": 600,
}
MAX_SLOPE_C = 1.5
GAP_DETECT_SECONDS = 300


def setting(policy, key):
    return policy.get(key, CASCADE_DEFAULTS[key])


def coupled(zone_a, zone_b, topology):
    """Whether two zones have physical thermal coupling above `max_cross_influence`."""
    if zone_a == zone_b:
        return True
    ceiling = topology.get("opposite_operation", {}).get("max_cross_influence", 0.1)
    if topology["links"].get(tuple(sorted((zone_a, zone_b))), 0) > ceiling:
        return True
    for unit in topology["actuators"].values():
        home = unit["zone"]
        if home == zone_a and unit["influences"].get(zone_b, 0) > ceiling:
            return True
        if home == zone_b and unit["influences"].get(zone_a, 0) > ceiling:
            return True
    return False


def compatible_opposite(room, mode, peer, peer_mode, topology):
    """Whether `room` acting in `mode` is thermally compatible with `peer` running `peer_mode`."""
    if peer_mode in {mode, "off", "fan_only"}:
        return True
    if peer_mode not in ACTIVE:
        return False
    if not topology.get("opposite_operation", {}).get("enabled", False):
        return False
    home_a = topology["actuators"][room]["zone"]
    home_b = topology["actuators"][peer]["zone"]
    return not coupled(home_a, home_b, topology)


def cascade_exit_wait(room, direction, now, live, readings, state, topology, policy, configurations=None):
    """Require verified low-power shutdown (and post-stop reports on handoff) from incompatible parked peers."""
    for peer, parked in state.get("parked", {}).items():
        if peer == room or peer not in live or live[peer]["adapter"]["mode"] not in {"off", "fan_only"}:
            continue
        prev_mode = parked.get("mode")
        if prev_mode not in ACTIVE or compatible_opposite(room, direction, peer, prev_mode, topology):
            continue
        if live[peer]["adapter"]["mode"] == "fan_only":
            quiet = fan_quiet(now, live[peer], readings.get(peer, {}), (configurations or {}).get(peer, {}),
                              policy, policy["lower_output_observe_seconds"], after=parked["off_at"])
        else:
            quiet = quiet_power(now, live[peer], readings.get(peer, {}), policy["lower_output_observe_seconds"],
                                after=parked["off_at"])
        if not quiet:
            return True
        if parked.get("handoff"):
            if ((live[room].get("temperature_report_at") or 0) <= parked["off_at"]
                    or (live[peer].get("temperature_report_at") or 0) <= parked["off_at"]):
                return True
    return False


def initial_setpoint(room, mode, home_zone, limits, policy=POLICY):
    """Physics-based start setpoint: gentle (+1/-1) for mild error, target for large deficit."""
    bounds = setpoint_bounds(limits)
    if bounds is None or home_zone.get("target") is None:
        return None
    target = home_zone["target"]
    measured = home_zone.get("measured")
    deficit = DIRECTION[mode] * (target - measured) if measured is not None else 0.0
    chosen = round(target) if deficit >= 0.8 - TEMP_EPSILON else round(target) - DIRECTION[mode]
    return max(bounds[0], min(bounds[1], chosen))


def compressor_threshold(room_config, shadow, policy):
    return compressor_cutoff(room_config, policy)


def update_power_timers(mem, mode, report_at, last_mode_change, watts, comp_min, cruise_max, live_reports):
    """Track continuous non-compressor and above-cruise power durations from actual threshold crossings."""
    if mode not in ACTIVE or report_at is None or watts is None:
        for key in ("fan_since", "fan_mode", "high_since", "high_mode"):
            mem.pop(key, None)
        return 0.0, 0.0

    def contiguous_since(since, predicate):
        if not live_reports:
            return since
        ordered = [p for p in live_reports if p[0] <= report_at]
        if not ordered or ordered[-1][0] != report_at:
            return since
        start = None
        for stamp, value in reversed(ordered):
            if (stamp < last_mode_change or value is None or not predicate(value)
                    or (start is not None and start - stamp > POWER_REPORT_GAP_SECONDS)):
                break
            start = stamp
        return report_at if start is None else max(since, start)

    if watts <= comp_min:
        mem.pop("high_since", None)
        mem.pop("high_mode", None)
        if mem.get("fan_mode") != mode or mem.get("fan_since") is None or mem["fan_since"] < last_mode_change:
            mem["fan_since"] = report_at
            mem["fan_mode"] = mode
        else:
            mem["fan_since"] = contiguous_since(mem["fan_since"], lambda w: w <= comp_min)
        return max(0.0, report_at - mem["fan_since"]), 0.0

    mem.pop("fan_since", None)
    mem.pop("fan_mode", None)
    if watts > cruise_max:
        if mem.get("high_mode") != mode or mem.get("high_since") is None or mem["high_since"] < last_mode_change:
            mem["high_since"] = report_at
            mem["high_mode"] = mode
        else:
            mem["high_since"] = contiguous_since(mem["high_since"], lambda w: w > cruise_max)
        return 0.0, max(0.0, report_at - mem["high_since"])

    mem.pop("high_since", None)
    mem.pop("high_mode", None)
    return 0.0, 0.0


def track_zone(row, observation, target, slope, estimate, paused, now, policy):
    """Track whether a zone has a confirmed thermal demand with minimal dwell and noise filtering."""
    measured = observation["value"]
    episode = row.get("recovery") or {}
    result = {
        "measured": measured, "target": target, "at": observation["at"], "quality": observation["quality"],
        "trend": estimate, "paused": paused, "intent": "limited", "reason": "data_missing",
        "direction": episode.get("direction"), "duration": 0, "report_span": 0, "reports": 0,
        "qualified": False, "recovery_active": bool(episode), "settling_reports": 0, "settling_span": 0,
    }
    if target is None or observation["quality"] != "fresh" or measured is None:
        return result
    error = target - measured

    def band_for(gap):
        return policy.get("tracking_bands", {}).get("heat" if gap > 0 else "cool", policy["tracking_band"])

    band = band_for(error)
    result["error"] = error
    if abs(error) <= band + TEMP_EPSILON:
        if episode:
            inside = []
            for at, value in reversed(row["points"]):
                if at <= episode["last_outside"] or abs(value - target) > band_for(target - value) + TEMP_EPSILON:
                    break
                inside.append(at)
            span = inside[0] - inside[-1] if inside else 0
            result.update(
                settling_reports=len(inside), settling_span=span, duration=now - episode["since"],
                evidence_from=episode["since"], intent="observe" if not paused else "limited",
                reason="verify_stable_recovery" if not paused else "zone_paused",
            )
            delta = slope["delta"] if slope else (estimate["delta"] if estimate else 0.0)
            moving_out = (abs(delta) >= policy["minimum_progress_c"]
                          and abs(measured + delta - target) > band_for(target - (measured + delta)) + TEMP_EPSILON)
            if len(inside) < 2 or span < policy["recovery_settle_seconds"] or moving_out:
                return result
            row.pop("recovery", None)
            result.update(direction=None, recovery_active=False, recovery_completed_at=inside[0])
        result.update(intent="maintain" if not paused else "limited", reason="near_target" if not paused else "zone_paused")
        return result

    mode = "heat" if error > 0 else "cool"
    sign = DIRECTION[mode]
    outside = []
    for at, value in reversed(row["points"]):
        if (at < row["changed_at"] or sign * (target - value) <= band + TEMP_EPSILON
                or outside and outside[-1] - at > policy["tracking_gap_seconds"]):
            break
        outside.append(at)
    span = outside[0] - outside[-1] if outside else 0
    duration = now - outside[-1] if outside else 0
    min_span = setting(policy, "cascade_start_span_seconds")
    start_dwell = setting(policy, "cascade_start_dwell_seconds")
    enough = (len(outside) >= 2 and span >= min_span
              and (duration >= start_dwell or abs(error) >= policy["ideal_band"] - TEMP_EPSILON))
    if episode.get("direction") != mode:
        row.pop("recovery", None)
        episode = {}
    if enough and not episode and not paused:
        episode = {"direction": mode, "since": outside[-1], "report_span": span, "reports": len(outside),
                   "last_outside": outside[0]}
        row["recovery"] = episode
    if episode and outside:
        episode["last_outside"] = max(episode["last_outside"], outside[0])
    if episode:
        duration = now - episode["since"]
    returning = (estimate is not None and sign * estimate["delta"] - estimate["uncertainty"]
                 >= max(policy["minimum_progress_c"],
                        (abs(error) - band) * policy["forecast_seconds"] / policy["recovery_horizon_seconds"]))
    result.update(
        direction=mode, duration=duration, report_span=span, reports=len(outside),
        evidence_from=episode["since"] if episode else outside[-1] if outside else None,
        recovery_active=bool(episode),
        recovery_evidence={k: episode[k] for k in ("report_span", "reports")} if episode else None,
        qualified=bool(episode and outside and not returning and not paused),
        intent="limited" if paused else "recover" if episode and not returning else "observe",
        reason="zone_paused" if paused else "returning" if returning else "confirmed_bias" if episode else "waiting_reports_or_dwell",
    )
    return result


def observe_zones(topology, live, inputs, local, actions, paused, now, policy, readings, *, vacant_zones=()):
    """Build single-source-of-truth zone states and keep shadow zone_model updated without control coupling."""
    by_sensor = {key: sensor_reading(s, live, inputs, now) for key, s in topology["sensors"].items()
                 if s.get("enabled", True) and s.get("role") != "occupancy"}
    environment = {k: v for k, v in by_sensor.items() if topology["sensors"][k]["role"] == "environment"}
    targets = [zone_target(zone, live, inputs) for zone in topology["zones"].values()]
    _, bands = season(environment, targets, local, now, policy)
    scoped_policy = dict(policy, tracking_bands=bands)
    local["definition"] = topology["fingerprint"]
    trackers = local.setdefault("trackers", {})
    for removed in trackers.keys() - topology["zones"].keys():
        del trackers[removed]
    fusion_memory = local.setdefault("fusion", {})
    for removed in fusion_memory.keys() - topology["zones"].keys():
        del fusion_memory[removed]
    try:
        learning = zone_model.begin(local, topology, scoped_policy)
    except Exception as error:
        local.pop("model", None)
        learning = zone_model.begin(local, topology, scoped_policy)
        learning["state"]["errors"] = {"model": {"at": now, "error": type(error).__name__}}
    units_now = unit_conditions(topology, live)
    intervened = max((a["proxy_at"] for a in actions), default=0)

    def power(unit, start, end):
        return interval_power((readings or {}).get(unit), start, end)

    out = {}
    for key, zone in topology["zones"].items():
        primary = by_sensor[zone["primary"]]
        try:
            ref, fusion = fuse(zone, topology, by_sensor, fusion_memory.setdefault(key, {}), now, scoped_policy)
        except Exception as error:
            fusion_memory[key] = {}
            ref, fusion = dict(primary), {"mode": zone.get("fusion", "primary"), "error": type(error).__name__}
        sensors = {k: by_sensor[k] for k in zone.get("sensors", ()) if k in by_sensor}
        target = zone_target(zone, live, inputs)
        switched = inputs.get(zone.get("pause_entity"), {}).get("state")
        is_paused = key in paused or bool(zone.get("pause_entity") and switched != "off")
        definition = topology["zone_versions"][key]
        identity = fingerprint([definition, ref["source"], target, is_paused])
        memory = trackers.setdefault(key, {})
        points = add_points(memory, ref, identity, now, scoped_policy)
        memory["zone_version"] = definition
        influencing = sorted((a for a in actions if key in topology["actuators"][a["room"]]["influences"]),
                             key=lambda a: a["proxy_at"])
        changed = influencing[-1]["proxy_at"] if influencing else 0
        after = max(changed, memory["changed_at"])
        forecast = trend(points, after, now, scoped_policy) if ref["quality"] == "fresh" else None
        slope = recent_slope(points, now, scoped_policy) if ref["quality"] == "fresh" else None
        try:
            modeled = zone_model.observe_zone(learning, key, ref, forecast, environment, units_now, power, now, intervened)
        except Exception as error:
            learning["state"]["zones"].pop(key, None)
            learning["state"].setdefault("errors", {})[key] = {"at": now, "error": type(error).__name__}
            modeled = {"forecast": None, "ready": False, "hold": "model_error", "use": False}
        band = topology["vacant_tracking_band_c"] if key in vacant_zones else None
        zone_policy = scoped_policy
        if memory.get("vacant_band") != band:
            memory.pop("recovery", None)
            if band is None:
                memory.pop("vacant_band", None)
            else:
                memory["vacant_band"] = band
        if band is not None:
            zone_policy = dict(scoped_policy, tracking_band=band,
                               tracking_bands={"heat": band, "cool": band})
        result = track_zone(memory, ref, target, slope, forecast, is_paused, now, zone_policy)
        result.update(
            key=key, source_version=identity, observation_definition=definition, source=ref["source"],
            primary=zone["primary"], primary_reading=primary, inputs=sensors,
            constraints={k: s for k, s in sensors.items() if topology["sensors"][k]["role"] == "constraint"},
            fusion=fusion, model_trend=modeled["forecast"], model_hold=modeled["hold"],
            response_trend=slope or forecast, recent_trend=slope,
        )
        out[key] = result
    return out, environment


def coupled_peer_risk(room, mode, zones, topology, policy):
    """Check whether running `room` in `mode` threatens any coupled neighbor zone."""
    unit = topology["actuators"][room]
    home = unit["zone"]
    direction = DIRECTION[mode]
    ceiling = topology.get("opposite_operation", {}).get("max_cross_influence", 0.1)
    limits = []
    for peer, influence in unit["influences"].items():
        if peer != home and influence <= ceiling and not coupled(home, peer, topology):
            continue
        zone = zones[peer]
        checks = []
        if peer != home:
            checks.append((peer, zone["measured"], zone["quality"], zone.get("recent_trend") or zone.get("trend")))
        checks.extend((k, s["value"], s["quality"], None) for k, s in zone["constraints"].items())
        for key, measured, quality, slope in checks:
            if quality != "fresh" or zone["target"] is None or measured is None:
                limits.append({"point": key, "reason": "peer_observation_missing", "influence": influence})
                continue
            side = direction * (measured - zone["target"])
            delta = max(-MAX_SLOPE_C, min(MAX_SLOPE_C, slope["delta"])) if slope else 0.0
            projected = side + max(0.0, direction * delta)
            reason = ("peer_comfort_risk" if max(side, projected) > policy["comfort_band"] + TEMP_EPSILON else
                      "peer_near_boundary" if max(side, projected) >= policy["ideal_band"] - policy["peer_ideal_guard_c"] else None)
            if reason:
                limits.append({"point": key, "reason": reason, "influence": influence,
                               "deviation": side, "projected_adverse": projected})
    return limits


def compute_effort(zone, mode, comp_running, policy):
    """Outer temperature loop: map (error, slope) to desired thermal effort level."""
    sign = DIRECTION[mode]
    deficit = sign * (zone["target"] - zone["measured"])
    slope = zone.get("recent_trend") or zone.get("trend")
    scale = setting(policy, "cascade_forecast_seconds") / max(1.0, policy["forecast_seconds"])
    raw_delta = slope["delta"] * scale if slope else 0.0
    clamped_delta = max(-MAX_SLOPE_C, min(MAX_SLOPE_C, raw_delta))
    eff_deficit = deficit - sign * clamped_delta

    if deficit < -policy["ideal_band"] - TEMP_EPSILON:
        return "off", deficit, eff_deficit
    if deficit <= -policy["tracking_band"] - TEMP_EPSILON or eff_deficit <= setting(policy, "cascade_idle_error_c") + TEMP_EPSILON:
        return "idle", deficit, eff_deficit
    confirmed_need = (zone["qualified"] and zone["direction"] == mode) or zone["recovery_active"]
    boost_c = setting(policy, "cascade_boost_error_c")
    if confirmed_need and (
        deficit >= boost_c - TEMP_EPSILON
        or (deficit >= policy["tracking_band"] - TEMP_EPSILON and eff_deficit >= boost_c - TEMP_EPSILON)
    ):
        return "boost", deficit, eff_deficit
    if comp_running:
        return "cruise", deficit, eff_deficit
    if (zone["qualified"] and zone["direction"] == mode) or (zone["recovery_active"] and deficit > 0.15 - TEMP_EPSILON):
        return "cruise", deficit, eff_deficit
    return "idle", deficit, eff_deficit


def resolve_conflicts(demands, zones, local, topology, now, policy):
    """Choose winning zones only when incompatible opposite-mode demands actually collide."""
    if not demands:
        return set(), {}
    winners = set(demands)
    blocked = {}
    # Find incompatible opposite-direction pairs among demanding zones.
    conflicts = []
    for i, za in enumerate(demands):
        for zb in demands[i + 1:]:
            if zones[za]["direction"] == zones[zb]["direction"]:
                continue
            if not topology.get("opposite_operation", {}).get("enabled", False) or coupled(za, zb, topology):
                conflicts.append((za, zb))
    if not conflicts:
        return winners, blocked

    # Elect one winning direction for conflicting pairs with simple fairness hysteresis.
    prev_owner = local.get("owner")
    selected_at = local.get("selected_at", 0)
    contenders = {z for pair in conflicts for z in pair}
    outside_comfort = [z for z in demands if z in contenders and abs(zones[z]["error"]) > policy["comfort_band"] + TEMP_EPSILON]
    if (prev_owner in contenders and now - selected_at < policy["peer_fairness_wait_seconds"]
            and (not outside_comfort or prev_owner in outside_comfort)):
        lead = prev_owner
    else:
        lead = min(
            contenders,
            key=lambda z: (
                abs(zones[z]["error"]) <= policy["comfort_band"] + TEMP_EPSILON,
                -abs(zones[z]["error"]),
                demands.index(z),
            ),
        )
    lead_dir = zones[lead]["direction"]
    for z in list(winners):
        if zones[z]["direction"] != lead_dir and (
            not topology.get("opposite_operation", {}).get("enabled", False) or coupled(lead, z, topology)
        ):
            winners.discard(z)
            blocked[z] = "conflicting_priority"
    return winners, blocked


def coordinate(live, readings, ready, state, now, configurations, connected, topology, inputs, paused, trace,
               policy=POLICY, *, control_ready=None):
    """Coordinate independent room cascade loops with coupled safety constraints."""
    local = state.setdefault("closed_loop", {})
    units = topology["actuators"]
    fan_policy = topology.get("occupied_fan", False)
    occupancy = ({z: presence(z, topology, inputs, local.setdefault("presence", {}).setdefault(z, {}), now)
                  for z in topology["zones"]} if fan_policy else {})
    actions = [a for a in state["commands"] if a["status"] == "proxy_echo" and a["room"] in units]
    vacant_zones = ({key for key, value in occupancy.items() if value == "vacant"}
                    if "vacant_tracking_band_c" in topology else set())
    zones, environment = observe_zones(topology, live, inputs, local, actions, paused, now, policy, readings,
                                      vacant_zones=vacant_zones)
    try:
        learned = zone_model.influence(local.get("model"), topology, policy)
        model_summary = zone_model.summary(local.get("model"), zones, learned, policy, topology)
    except Exception as error:
        model_summary = {"active": zone_model.active(policy), "errors": {"summary": {"at": now, "error": type(error).__name__}}}

    intervals = learn_report_intervals(local, topology, zones)
    for key, zone in zones.items():
        zone["report_overdue"] = report_overdue(zone, intervals.get(key), now)

    modes = {room: live[room]["adapter"]["mode"] for room in connected}
    output = {room: mode in ACTIVE and room in readings and credible_output(now, live[room], readings[room])
              for room, mode in modes.items()}
    control_ready = ready if control_ready is None else control_ready
    interlock_modes = dict(modes)
    for room, old_mode in trace.get("unverified_thermal_modes", {}).items():
        if modes.get(room) in {"off", "fan_only"}:
            interlock_modes[room] = old_mode

    known_groups = {unit["lock_group"] for unit in units.values()}
    orphan_hold = any(key not in known_groups for key in state["holds"])
    uncertain = set() if trace.get("independent_relay") else {zone for a in state["commands"] if a["status"] == "unconfirmed" and a["room"] in units
                 and (orphan_hold or units[a["room"]]["lock_group"] in state["holds"])
                 for zone in units[a["room"]]["influences"]}

    # Each zone is served strictly by its own home actuator.
    home_unit = {unit["zone"]: room for room, unit in units.items() if room in connected}
    demands = sorted(
        (key for key, z in zones.items() if z["qualified"]),
        key=lambda k: (
            -int(abs(zones[k]["error"]) > policy["comfort_band"] + TEMP_EPSILON),
            -abs(zones[k]["error"]),
            k,
        ),
    )
    feasible = {}
    for key in demands:
        room = home_unit.get(key)
        if (room is not None and control_ready.get(room) and key not in uncertain
                and not zones[key]["paused"] and zones[key]["quality"] == "fresh"
                and zones[key]["direction"] in live[room]["adapter"]["modes"]):
            risks = coupled_peer_risk(room, zones[key]["direction"], zones, topology, policy)
            own_critical = abs(zones[key]["error"]) >= policy["comfort_band"] - TEMP_EPSILON
            if fan_policy or own_critical or not any(r["reason"] != "peer_near_boundary" for r in risks):
                feasible[key] = [room]
            else:
                feasible[key] = []
        else:
            feasible[key] = []

    electable = [key for key in demands if feasible[key] and not zones[key]["report_overdue"]]
    winners, blocked = resolve_conflicts(electable, zones, local, topology, now, policy)
    winning_order = [k for k in electable if k in winners]
    owner = winning_order[0] if winning_order else None
    co_owners = {k: feasible[k][0] for k in winning_order[1:]}
    contest = bool(blocked)
    if owner != local.get("owner"):
        local.update(owner=owner, selected_at=now)

    need = zones[owner]["direction"] if owner is not None else "hold" if all(z["quality"] == "fresh" for z in zones.values()) else "unknown"
    cascade_mem = local.setdefault("cascade", {})
    candidates, reasons, scopes, cascade_trace = [], {}, {}, {}

    trace.update(
        topology=topology["observation_version"], definition=topology["fingerprint"], zones=zones,
        environment=environment, season=local.get("season"), owner=owner, demand_order=demands,
        feasible=feasible, output_evidence=output, risks={}, equipment={}, observations_after={},
        action_scopes=scopes, energy_scores={}, recent_effects=[], uncertain_zones=sorted(uncertain),
        handoff=None, conflict=contest, yielding_blocks=blocked, elected=feasible[owner][0] if owner else None,
        zone_model=model_summary, home_response=[], setpoint_offsets=[], coast=[],
        report_intervals=[{"zone": k, "typical": e.get("typical"), "slow": e.get("slow"),
                           "samples": len(e["intervals"]), "at": e["last"]} for k, e in sorted(intervals.items())],
        co_owners=sorted(co_owners), assisting=[], cascade=cascade_trace,
    )

    for key in demands:
        if key not in winners:
            zones[key].update(
                intent="limited",
                reason="unconfirmed_influencing_equipment" if key in uncertain else
                       "report_overdue" if zones[key]["report_overdue"] else
                       blocked.get(key, "no_safe_equipment"),
            )

    cruise_max = setting(policy, "cruise_max_watts")
    boost_min = setting(policy, "boost_min_watts")
    modulate_wait = setting(policy, "cascade_modulate_wait_seconds")
    boost_wait = setting(policy, "cascade_boost_wait_seconds")
    gap_lock_s = setting(policy, "cascade_hysteresis_lock_seconds")
    idle_off_s = policy.get("ease_hold_idle_seconds", 3600)

    for room in sorted(connected):
        unit = units[room]
        home = unit["zone"]
        local_zone = zones[home]
        mode, setting_val = modes[room], numeric(live[room]["adapter"]["setpoint"])
        if not ready.get(room) or local_zone["paused"] or local_zone["quality"] != "fresh" or local_zone["target"] is None:
            trace["equipment"][room] = "equipment_not_controllable" if not ready.get(room) else "local_zone_unavailable_or_paused"
            continue

        row = readings[room]
        power = row.get("power_evidence") or {}
        scopes[room] = allocation_scope(room, home, zones, environment, topology)
        scopes[room]["mode"] = local_zone["direction"] if mode == "off" else mode
        scopes[room]["power_context"] = power.get("context")
        if home in vacant_zones:
            scopes[room]["vacant_tracking_band_c"] = topology["vacant_tracking_band_c"]
        trace["equipment"][room] = {
            "power_context": power.get("context"), "power_at": power.get("last_report"),
            "bands": power.get("bands"), "served_zone": home,
        }

        own = next((a for a in reversed(actions) if a["room"] == room and a["kind"] != "fan"), None)
        trace["observations_after"][room] = {
            "zone_report": local_zone["at"],
            "last_increase": own["proxy_at"] if own else None,
            "own_command": own["proxy_at"] if own else None,
        }
        active_mode = mode if mode in ACTIVE else (local_zone["direction"] if local_zone["qualified"] else None)
        risks = coupled_peer_risk(room, active_mode, zones, topology, policy) if active_mode in ACTIVE else []
        trace["risks"][room] = risks

        adapter = live[room]["adapter"]
        watts = numeric(adapter.get("power"))
        low_cut = row.get("reversal_low_cutoff")
        comp_min = compressor_threshold(configurations[room], row, policy)
        fresh_power = current_power_evidence(now, live[room], row)
        comp_running = bool(mode in ACTIVE and fresh_power and watts is not None and watts > comp_min)
        power_state = ("off" if (watts is not None and low_cut is not None and watts < low_cut) else
                       "compressor" if comp_running else "fan")

        mem = cascade_mem.setdefault(room, {})
        report_at = power.get("last_report") if fresh_power else None
        if report_at is None and fresh_power:
            report_at = adapter.get("power_report_at")
            if report_at is None and adapter.get("from_power_s") is not None:
                report_at = now - adapter["from_power_s"]
        fan_elapsed, high_elapsed = update_power_timers(
            mem, mode, report_at, adapter["last_mode_change"], watts, comp_min, cruise_max,
            row.get("live_power_reports"),
        )
        if comp_running and report_at is not None:
            mem["last_compressor_at"] = report_at
            mem["last_compressor_mode"] = mode

        # Detect 1-degree integer-step gap: weakening from >cruise_max directly into compressor-off.
        if (mode in ACTIVE and setting_val is not None and not comp_running and fresh_power
                and own is not None and own["kind"] == "temperature"
                and own.get("purpose") in {"cascade_modulate", "cascade_idle_ease"}
                and own["before"][0] == mode and own["value"] == setting_val
                and (own.get("before_watts") or 0) > cruise_max
                and 0 < now - own["proxy_at"] <= GAP_DETECT_SECONDS):
            existing = mem.get("gap_lock") or {}
            if existing.get("at") != own["proxy_at"]:
                mem["gap_lock"] = {
                    "mode": mode, "strong": own["before"][1], "weak": setting_val,
                    "at": own["proxy_at"], "until": now + gap_lock_s,
                }
        gap_lock = mem.get("gap_lock")
        if gap_lock and (now >= gap_lock.get("until", 0) or gap_lock.get("mode") != mode):
            mem.pop("gap_lock", None)
            gap_lock = None

        rank = (round(-abs(local_zone.get("error") or 0.0), 3), unit.get("priority", 0), room)

        if mode == "off" or (fan_policy and mode == "fan_only"):
            cascade_trace[room] = {"effort": "off", "power_state": power_state, "compressor_running": False}
            desired = local_zone["direction"] if home in winners else None
            incompatible_peers = [
                p for p, m in interlock_modes.items() if p != room and desired in ACTIVE
                and not compatible_opposite(room, desired, p, m, topology)
            ]
            waiting_exit = bool(desired in ACTIVE and cascade_exit_wait(room, desired, now, live, readings, state, topology, policy, configurations))
            if (desired in ACTIVE and room in state["parked"] and desired in adapter["modes"]
                    and home not in uncertain and not local_zone["report_overdue"]
                    and not incompatible_peers and not waiting_exit):
                parked = state["parked"][room]
                if mode == "fan_only" and parked.get("mode") != desired:
                    candidates.append((4, rank, room, "mode", "off", "fan_reversal_checkpoint"))
                    reasons[room] = "fan_reversal_checkpoint"
                else:
                    candidates.append((4, rank, room, "mode", desired, "energy_start"))
                    reasons[room] = "cascade_start"
            elif fan_policy and home not in uncertain and not local_zone["report_overdue"]:
                if mode == "off" and occupancy[home] == "occupied" and "fan_only" in adapter["modes"]:
                    parked = state["parked"].get(room, {})
                    if not parked.get("handoff"):
                        candidates.append((5, rank, room, "mode", "fan_only", "occupied_fan"))
                        reasons[room] = "occupied_fan"
                    elif not any(zones[w]["direction"] != parked["mode"] and
                                 not compatible_opposite(home_unit[w], zones[w]["direction"], room, parked["mode"], topology)
                                 and modes.get(home_unit[w]) != zones[w]["direction"] for w in winners):
                        if quiet_power(now, live[room], row, policy["lower_output_observe_seconds"], after=parked["off_at"]):
                            candidates.append((5, rank, room, "mode", "fan_only", "occupied_fan"))
                            reasons[room] = "occupied_fan"
                elif mode == "fan_only" and occupancy[home] == "vacant" and (low_cut is not None or trace.get("independent_relay")):
                    candidates.append((5, rank, room, "mode", "off", "vacant_fan_off"))
                    reasons[room] = "vacant_fan_off"
                elif mode == "fan_only" and occupancy[home] == "occupied" and room in state.get("fan_restore", {}):
                    if "低" in adapter.get("fan_modes", ()) and live[room]["signature"][2] != "低":
                        candidates.append((6, rank, room, "fan", "低", "occupied_fan_low"))
                        reasons[room] = "occupied_fan_low"
            else:
                reasons[room] = (
                    "unconfirmed_influencing_equipment" if home in uncertain else
                    "wait_overdue_report" if local_zone["report_overdue"] else
                    "wait_opposite_or_observation" if (incompatible_peers or waiting_exit) else
                    "no_admissible_start"
                )
            continue

        if mode not in ACTIVE or setting_val is None:
            continue
        bounds = setpoint_bounds(configurations[room]["soft_limits"][mode])
        if bounds is None:
            continue

        direction = DIRECTION[mode]
        weakest = bounds[1] if mode == "cool" else bounds[0]
        since_mode = now - adapter["last_mode_change"]
        since_own = now - own["proxy_at"] if own is not None else inf
        effort, deficit, eff_deficit = compute_effort(local_zone, mode, comp_running, policy)
        idle_since = max(
            adapter["last_mode_change"],
            mem.get("last_compressor_at", 0) if mem.get("last_compressor_mode") == mode else 0,
        )
        cascade_trace[room] = {
            "effort": effort,
            "effective_error": round(eff_deficit, 3),
            "power_state": power_state,
            "compressor_running": comp_running,
            "fan_seconds": round(fan_elapsed, 1),
            "high_seconds": round(high_elapsed, 1),
            "idle_since": round(idle_since, 1),
            "gap_lock": bool(gap_lock),
        }

        # Hard safety check 1: incompatible opposite-direction winner requires this unit to exit.
        blocks_needed = any(
            zones[w]["direction"] != mode
            and (not topology.get("opposite_operation", {}).get("enabled", False) or coupled(home, w, topology))
            for w in winners
        )
        # Hard safety check 2: coupled peer comfort risk (unless own zone itself exceeds comfort_band).
        own_critical = local_zone.get("error") is not None and direction * (local_zone["target"] - local_zone["measured"]) >= policy["comfort_band"] - TEMP_EPSILON
        red_risk = any(r["reason"] == "peer_comfort_risk" for r in risks) and not own_critical

        def stop_or_min_run_ease(stop_reason, *, off_purpose="energy_off"):
            if since_mode < policy["min_run_seconds"]:
                if setting_val != weakest and not increases_output(mode, setting_val, weakest):
                    candidates.append((0, rank, room, "temperature", weakest, "min_run_easing"))
                    reasons[room] = "ease_within_minimum_runtime"
                else:
                    reasons[room] = "ease_within_minimum_runtime"
            else:
                # Without an off reference, fan is the recoverable thermal exit.
                to_fan = (fan_policy and off_purpose == "energy_off"
                          and (occupancy[home] != "vacant" or low_cut is None and not trace.get("independent_relay"))
                          and "fan_only" in adapter["modes"] and home not in uncertain)
                candidates.append((0, rank, room, "mode", "fan_only" if to_fan else "off",
                                   "occupied_fan" if to_fan else off_purpose))
                reasons[room] = stop_reason

        if blocks_needed:
            stop_or_min_run_ease("exit_contrary_or_risky_output", off_purpose="cascade_handoff_off")
            continue

        if red_risk and not fan_policy:
            if output[room]:
                if since_own < policy["reduction_wait_seconds"]:
                    reasons[room] = "wait_new_local_feedback_after_reduction"
                elif setting_val != weakest and comp_running:
                    weaker = automatic_setpoint(setting_val, -direction, configurations[room]["soft_limits"][mode])
                    if weaker is not None:
                        candidates.append((1, rank, room, "temperature", weaker, "cascade_peer_ease"))
                        reasons[room] = "cascade_peer_ease"
                    else:
                        stop_or_min_run_ease("cascade_peer_veto_off")
                else:
                    stop_or_min_run_ease("cascade_peer_veto_off")
            else:
                reasons[room] = "wait_verified_output_or_off_proof"
            continue

        # Setback removes the need to maintain the center of the original
        # band. Do not change the thermostat setpoint or any reversal gates.
        setback_satisfied = (home in vacant_zones
                             and abs(local_zone["error"]) <= topology["vacant_tracking_band_c"] + TEMP_EPSILON)
        if setback_satisfied or effort == "off":
            if comp_running or output[room] or quiet_power(now, live[room], row, policy["lower_output_observe_seconds"]):
                stop_or_min_run_ease("vacant_setback_satisfied" if setback_satisfied else "cascade_overrun_off")
            else:
                reasons[room] = "wait_verified_output_or_off_proof"
            continue

        if (fan_policy and effort == "idle" and not comp_running and fresh_power
                and fan_elapsed >= policy["lower_output_observe_seconds"]
                and occupancy[home] != "vacant" and "fan_only" in adapter["modes"]
                and home not in uncertain and since_mode >= policy["min_run_seconds"]):
            candidates.append((2, rank, room, "mode", "fan_only", "occupied_fan"))
            reasons[room] = "occupied_fan"
            continue

        # Idle fan-only shutdown: stop cleanly once compressor has been inactive for ease_hold_idle_seconds
        # and the zone has no active deviation in this mode's direction.
        if (not comp_running and effort == "idle"
                and deficit <= policy["tracking_band"] + TEMP_EPSILON
                and not (local_zone["qualified"] and local_zone["direction"] == mode)
                and now - idle_since >= idle_off_s and since_mode >= policy["min_run_seconds"]
                and (not fan_policy or occupancy[home] == "vacant")):
            candidates.append((2, rank, room, "mode", "off", "energy_off"))
            reasons[room] = "cascade_idle_off"
            continue

        if effort == "idle":
            if comp_running and setting_val != weakest:
                if since_own < policy["reduction_wait_seconds"]:
                    reasons[room] = "wait_new_local_feedback_after_reduction"
                else:
                    # Gentle 1-degree wind-down; jump to weakest only if blasting high power past tracking band.
                    target_sp = (weakest if (deficit <= -policy["tracking_band"] and (watts or 0) > cruise_max)
                                 else automatic_setpoint(setting_val, -direction, configurations[room]["soft_limits"][mode]))
                    if target_sp is not None and target_sp != setting_val:
                        candidates.append((1, rank, room, "temperature", target_sp, "cascade_idle_ease"))
                        reasons[room] = "cascade_idle_ease"
                    else:
                        reasons[room] = "cascade_idle_hold"
            else:
                reasons[room] = "cascade_idle_hold"
            continue

        # Check incompatible opposite-mode peers, verified handoff exits, and unconfirmed commands before strengthening.
        opposite_running = [
            p for p, m in interlock_modes.items() if p != room
            and not compatible_opposite(room, mode, p, m, topology)
        ]
        waiting_exit = cascade_exit_wait(room, mode, now, live, readings, state, topology, policy, configurations)
        zone_uncertain = home in uncertain
        ignite_wait = setting(policy, "cascade_heat_ignite_wait_seconds" if mode == "heat" else "cascade_ignite_wait_seconds")

        if effort == "cruise":
            if comp_running and (watts or 0) > cruise_max and setting_val != weakest:
                if high_elapsed >= modulate_wait and since_own >= modulate_wait and since_mode >= 120:
                    weaker = automatic_setpoint(setting_val, -direction, configurations[room]["soft_limits"][mode])
                    if weaker is not None:
                        candidates.append((1, rank, room, "temperature", weaker, "cascade_modulate"))
                        reasons[room] = "cascade_modulate"
                        continue
                reasons[room] = "observe_local_response"
                continue
            if not comp_running:
                if zone_uncertain:
                    reasons[room] = "unconfirmed_influencing_equipment"
                elif opposite_running or waiting_exit:
                    reasons[room] = "wait_opposite_or_observation"
                elif local_zone["report_overdue"]:
                    reasons[room] = "wait_overdue_report"
                elif (gap_lock and setting_val == gap_lock["weak"]
                      and deficit < policy["ideal_band"] - TEMP_EPSILON):
                    reasons[room] = "cascade_gap_hold"
                elif (fan_elapsed >= ignite_wait and since_own >= ignite_wait
                      and since_mode >= ignite_wait and deficit > 0.15 - TEMP_EPSILON):
                    stronger = automatic_setpoint(setting_val, direction, configurations[room]["soft_limits"][mode])
                    if stronger is not None:
                        candidates.append((3, rank, room, "temperature", stronger, "cascade_ignite"))
                        reasons[room] = "cascade_ignite"
                    else:
                        reasons[room] = "cascade_cruise_hold"
                else:
                    reasons[room] = "wait_output_after_command"
                continue
            reasons[room] = "cascade_cruise_hold"
            continue

        # effort == "boost"
        if not comp_running:
            if zone_uncertain:
                reasons[room] = "unconfirmed_influencing_equipment"
            elif opposite_running or waiting_exit:
                reasons[room] = "wait_opposite_or_observation"
            elif local_zone["report_overdue"]:
                reasons[room] = "wait_overdue_report"
            elif fan_elapsed >= ignite_wait and since_own >= ignite_wait and since_mode >= ignite_wait:
                stronger = automatic_setpoint(setting_val, direction, configurations[room]["soft_limits"][mode])
                if stronger is not None:
                    candidates.append((3, rank, room, "temperature", stronger, "cascade_ignite"))
                    reasons[room] = "cascade_ignite"
                else:
                    reasons[room] = "cascade_boost_hold"
            else:
                reasons[room] = "wait_output_after_command"
            continue

        if (watts or 0) < boost_min:
            lag = feedback_lag(intervals, home)
            new_report = own is None or (local_zone["at"] is not None and local_zone["at"] > own["proxy_at"] + lag)
            slope = local_zone.get("recent_trend") or local_zone.get("trend")
            improving = slope is not None and direction * slope["delta"] >= policy["minimum_progress_c"]
            if zone_uncertain:
                reasons[room] = "unconfirmed_influencing_equipment"
            elif opposite_running or waiting_exit:
                reasons[room] = "wait_opposite_or_observation"
            elif local_zone["report_overdue"]:
                reasons[room] = "wait_overdue_report"
            elif not improving and new_report and since_own >= boost_wait:
                stronger = automatic_setpoint(setting_val, direction, configurations[room]["soft_limits"][mode])
                if stronger is not None:
                    candidates.append((3, rank, room, "temperature", stronger, "cascade_boost"))
                    reasons[room] = "cascade_boost"
                    continue
            reasons[room] = "observe_local_response"
            continue

        reasons[room] = "cascade_boost_hold"

    scheduled = {scopes[item[2]]["zone"] for item in candidates if item[-1] in {"energy_start", "cascade_ignite", "cascade_boost"}}
    trace["unmet"] = {key: zones[key]["reason"] for key in demands if key not in scheduled}
    trace["need"] = need
    trace["normal_need"] = need
    trace["gentle"] = {"state": "replaced_by_cascade_control"}
    state["house_lead"] = min(candidates)[2] if candidates else next((r for r in sorted(output) if output[r]), None)
    return need, reasons, candidates
