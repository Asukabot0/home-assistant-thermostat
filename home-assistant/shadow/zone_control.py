"""Estimate independent zones, track their targets and allocate safe equipment actions."""
from math import ceil, floor
from statistics import median

from fusion import fuse
from house_policy import ACTIVE, POLICY, TEMP_EPSILON
from model import automatic_setpoint, increases_output, numeric, setpoint_bounds
from pilot_gate import credible_output, current_power_evidence
from topology import fingerprint, sensor_reading, zone_target
from service import POWER_REPORT_GAP_SECONDS, metered_interval
import zone_model


DIRECTION = {"heat": 1, "cool": -1}
HOME_RESPONSE_MIN_SAMPLES = 3
HOME_RESPONSE_ALPHA = 0.2
REVERSAL_DEFAULTS = {"reversal_memory_seconds": 10800, "reversal_backoff_max_seconds": 3600}
OFFSET_SETTLE_SECONDS = 300
OFFSET_IDLE_FRACTION = 0.7
OFFSET_HALF_LIFE_SECONDS = 3*86400
OFFSET_MIN_EVIDENCE = 5
OFFSET_BOUND_EVIDENCE = 5
OFFSET_MAX_CONTRADICTION = 0.05
COAST_MIN_SAMPLES = 3
COAST_ALPHA = 0.2
COAST_EASED_SECONDS = 600
REPORT_INTERVAL_HISTORY = 48
REPORT_INTERVAL_MIN = 6
REPORT_INTERVAL_RANGE = (60, 3600)
REPORT_OVERDUE_INTERVALS = 2.5


def trend(points, after, now, policy, *, anchored=False):
    window = now-policy["sparse_trend_window_seconds"]
    recent = [p for p in points if p[0] > after and p[0] >= window]
    estimate = fit_trend(recent, now, policy) if recent else None
    if estimate is not None or not anchored or not recent:
        return estimate
    # Until reports after a strengthening command form a trend alone, the last
    # report before it anchors the response if most of the span follows it.
    anchor = next((p for p in reversed(points) if p[0] <= after), None)
    if anchor is None or anchor[0] < window or 2*(recent[-1][0]-after) < recent[-1][0]-anchor[0]:
        return None
    return fit_trend([anchor, *recent], now, policy)


def fit_trend(recent, now, policy):
    slopes = [(v2-v1)/(t2-t1) for i, (t1, v1) in enumerate(recent) for t2, v2 in recent[i+1:]
              if t2-t1 >= policy["minimum_trend_span_seconds"]]
    if not slopes or now-recent[-1][0] > policy["sparse_report_age_seconds"]:
        return None
    span = recent[-1][0]-recent[0][0]
    if len(recent) == 2 and span < policy["tracking_report_span_seconds"]:
        return None
    rate = median(slopes) * policy["forecast_seconds"]
    dispersion = (max(slopes)-min(slopes))*policy["forecast_seconds"]/2
    return {"delta": rate, "uncertainty": max(0.10*policy["forecast_seconds"]/span, dispersion),
            "from": recent[0][0], "to": recent[-1][0], "reports": len(recent)}


def recent_slope(points, now, policy):
    """The latest observed change over at least `rapid_report_span_seconds`, regardless of commands.

    Commands reset `trend`, but they do not reset the room: until reports after a
    command form a trend, the latest pair still shows where the zone is heading.
    The span admits sensors that report slightly faster than every five minutes.
    """
    if not points or now-points[-1][0] > policy["sparse_report_age_seconds"]:
        return None
    last = points[-1]
    earlier = next((p for p in reversed(points[:-1]) if last[0]-p[0] >= policy["rapid_report_span_seconds"]), None)
    if earlier is None or last[0]-earlier[0] > policy["sparse_trend_window_seconds"]:
        return None
    return {"delta": (last[1]-earlier[1])*policy["forecast_seconds"]/(last[0]-earlier[0]),
            "from": earlier[0], "to": last[0], "reports": 2}


def expected_excess(zone, direction):
    """Projected overshoot past the target in `direction` (heat 1, cool -1) after the forecast window.

    The anchored response is discounted by its uncertainty and the latest
    observed pair is taken as it is; the more adverse of the two is used, so a
    protective check keeps a trajectory between commands.
    """
    current = direction*(zone["measured"]-zone["target"])
    estimates = []
    if response := zone.get("response_trend"):
        estimates.append(current+direction*response["delta"]-response["uncertainty"])
    if recent := zone.get("recent_trend"):
        estimates.append(current+direction*recent["delta"])
    return max(estimates, default=current)


def add_points(row, observation, identity, now, policy):
    if row.get("identity") != identity:
        row.clear()
        row.update(identity=identity, changed_at=now, points=[])
    points = row["points"]
    at = observation["at"]
    endpoint = at if observation["quality"] == "fresh" and points and at > points[-1][0] else now
    if points and endpoint-points[-1][0] > policy["tracking_gap_seconds"]:
        points.clear()
        row.pop("recovery", None)
        row["changed_at"] = endpoint
    if observation["quality"] == "fresh" and (not points or at > points[-1][0]):
        points.append([at, observation["value"]])
    points[:] = [p for p in points if p[0] >= now-policy["tracking_history_seconds"]]
    return points


def track(row, observation, target, estimate, paused, now, policy):
    measured = observation["value"]
    episode = row.get("recovery") or {}
    result = {"measured": measured, "target": target, "at": observation["at"], "quality": observation["quality"],
              "trend": estimate, "paused": paused, "intent": "limited", "reason": "data_missing",
              "direction": episode.get("direction"), "duration": 0, "report_span": 0, "reports": 0,
              "qualified": False, "recovery_active": bool(episode), "settling_reports": 0, "settling_span": 0}
    if target is None or observation["quality"] != "fresh":
        return result
    error = target-measured

    def band_for(gap):
        return policy.get("tracking_bands", {}).get("heat" if gap > 0 else "cool", policy["tracking_band"])

    band = band_for(error)
    result["error"] = error
    if abs(error) <= band+TEMP_EPSILON:
        if episode:
            inside = []
            for at, value in reversed(row["points"]):
                if at <= episode["last_outside"] or abs(value-target) > band_for(target-value)+TEMP_EPSILON:
                    break
                inside.append(at)
            span = inside[0]-inside[-1] if inside else 0
            result.update(settling_reports=len(inside), settling_span=span, duration=now-episode["since"],
                          evidence_from=episode["since"], intent="observe" if not paused else "limited",
                          reason="verify_stable_recovery" if not paused else "zone_paused")
            projected = measured+(estimate["delta"] if estimate else 0)
            moving_out = (estimate is not None and abs(estimate["delta"])-estimate["uncertainty"] >= policy["minimum_progress_c"]
                          and abs(projected-target) > band_for(target-projected)+TEMP_EPSILON)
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
        if (at < row["changed_at"] or sign*(target-value) <= band+TEMP_EPSILON
                or outside and outside[-1]-at > policy["tracking_gap_seconds"]):
            break
        outside.append(at)
    span = outside[0]-outside[-1] if outside else 0
    duration = now-outside[-1] if outside else 0
    enough = (len(outside) >= 2 and duration >= policy["tracking_dwell_seconds"]
              and span >= policy["tracking_report_span_seconds"])
    if (not enough and estimate is not None and len(outside) >= 2 and span >= policy["tracking_report_span_seconds"]
            and duration >= policy.get("predictive_dwell_seconds", policy["tracking_dwell_seconds"])):
        # A zone moving away from its target faster than its trend is uncertain is confirmed before the full dwell.
        drift = -sign*estimate["delta"]
        enough = (drift >= max(policy["minimum_progress_c"], estimate["uncertainty"])
                  and abs(error)+drift >= policy["ideal_band"]-TEMP_EPSILON)
    if episode.get("direction") != mode:
        row.pop("recovery", None)
        episode = {}
    if enough and not episode and not paused:
        episode = {"direction":mode, "since":outside[-1], "report_span":span, "reports":len(outside),
                   "last_outside":outside[0]}
        row["recovery"] = episode
    if episode and outside:
        episode["last_outside"] = max(episode["last_outside"], outside[0])
    if episode:
        duration = now-episode["since"]
    returning = (estimate is not None and sign*estimate["delta"]-estimate["uncertainty"]
                 >= max(policy["minimum_progress_c"], (abs(error)-band)*policy["forecast_seconds"]/policy["recovery_horizon_seconds"]))
    result.update(direction=mode, duration=duration, report_span=span, reports=len(outside),
                  evidence_from=episode["since"] if episode else outside[-1] if outside else None,
                  recovery_active=bool(episode), recovery_evidence={k:episode[k] for k in ("report_span", "reports")} if episode else None,
                  qualified=bool(episode and outside and not returning and not paused),
                  intent="limited" if paused else "recover" if episode and not returning else "observe",
                  reason="zone_paused" if paused else "returning" if returning else "confirmed_bias" if episode else "waiting_reports_or_dwell")
    return result


def setting_effect(actions, now, observations, topology, state, policy, readings):
    """Bind observed outcomes to a serialized action, target and observation definition."""
    seen = state.setdefault("effects", {})
    cutoff = now-86400
    seen = state["effects"] = {k: v for k, v in seen.items() if v["ended_at"] >= cutoff}
    for i, action in enumerate(actions):
        scope = action.get("control")
        at = action["proxy_at"]
        age = now-at
        key = str(action["sent_at"])
        if (scope is None or key in seen or age < policy["effect_sample_wait_seconds"]
                or age > policy["effect_max_seconds"] or scope["definition"] != topology["action_versions"][action["room"]]
                or scope.get("learning_version") != topology["learning_versions"][action["room"]]):
            continue
        zone, mode = scope["zone"], scope["mode"]
        after = observations.get(zone)
        if (after is None or after["paused"] or after["quality"] != "fresh" or after["at"] <= at
                or after["target"] != scope["target"] or after["source_version"] != scope["source_version"]):
            continue
        if any(zone in topology["actuators"][other["room"]]["influences"] for other in actions[i+1:] if other["room"] in topology["actuators"]):
            continue  # Effects with interacting actions stay unassigned.
        direction = DIRECTION.get(mode)
        if direction:
            improvement = abs(scope["before_c"]-after["target"]) - abs(after["measured"]-after["target"])
            row = readings.get(action["room"], {})
            recording = row.get("power_evidence") or {}
            kwh, covered = metered_interval(row.get("live_power_reports", ()), at, after["at"]) if (
                recording.get("context") is not None and recording.get("context") == scope.get("power_context")) else (0, 0)
            seen[key] = {"unit": action["room"], "zone": zone, "mode": mode, "target": after["target"],
                         "ended_at": after["at"], "start_c": scope["before_c"], "end_c": after["measured"],
                         "useful": improvement >= policy["minimum_progress_c"], "improvement": improvement,
                         "thermal_delta": direction*(after["measured"]-scope["before_c"]),
                         "command_at": action["sent_at"], "proxy_at": at, "kind": action["kind"],
                         "watt_hours": 1000*kwh, "covered_seconds": covered, "interval_seconds": after["at"]-at,
                         "weather_c": scope.get("weather_c"), "source_version": after["source_version"],
                         "learning_version": topology["learning_versions"][action["room"]]}


SEASON_DEFAULTS = {"cooling_weather_enter_delta_c": 0, "cooling_weather_exit_delta_c": -2,
                   "heating_weather_enter_delta_c": -10, "heating_weather_exit_delta_c": -6,
                   "off_season_band_c": 0.8, "season_memory_seconds": 21600}


def outdoor_estimate(environment, policy=POLICY):
    """The coolest fresh environment reading, or their median with `season_environment_median` set.

    Sun and building heat push an environment reading up, never down, so the
    coolest fresh point is the least biased estimate of the outdoor temperature.
    """
    fresh = [row["value"] for row in environment.values() if row["quality"] == "fresh"]
    if not fresh:
        return None
    return median(fresh) if policy.get("season_environment_median", 0) else min(fresh)


def season(environment, targets, state, now, policy=POLICY):
    """Compare fresh environment points with the zone targets to classify cooling or heating weather."""
    limits = {key: policy.get(key, value) for key, value in SEASON_DEFAULTS.items()}
    memory = state.get("season") or {"mode": None}
    fresh = [row for row in environment.values() if row["quality"] == "fresh"]
    known = [target for target in targets if target is not None]
    if fresh and known:
        outdoor, reference = outdoor_estimate(environment, policy), median(known)
        gap = outdoor-reference
        mode = memory["mode"]
        if (mode == "cool" and gap < limits["cooling_weather_exit_delta_c"]
                or mode == "heat" and gap > limits["heating_weather_exit_delta_c"]):
            mode = None
        if mode is None:
            mode = ("cool" if gap >= limits["cooling_weather_enter_delta_c"] else
                    "heat" if gap <= limits["heating_weather_enter_delta_c"] else None)
        memory = {"mode": mode, "temperature_c": outdoor, "target": reference, "at": max(row["at"] for row in fresh)}
    elif memory["mode"] is None or now-memory["at"] > limits["season_memory_seconds"]:
        memory = {"mode": None}
    state["season"] = memory
    opposite = {"cool": "heat", "heat": "cool"}.get(memory["mode"])
    band = max(policy["tracking_band"], limits["off_season_band_c"])
    return memory, {opposite: band} if opposite else {}


def unit_conditions(topology, live):
    """Current mode, last mode change and fresh electric power (kW) of each configured unit."""
    units = {}
    for unit in topology["actuators"]:
        adapter = (live.get(unit) or {}).get("adapter") or {}
        watts, age = numeric(adapter.get("power")), numeric(adapter.get("from_power_s"))
        fresh = watts is not None and 0 <= watts <= 10000 and age is not None and 0 <= age <= POWER_REPORT_GAP_SECONDS
        units[unit] = {"mode": adapter.get("mode"), "changed_at": adapter.get("last_mode_change"),
                       "kw": watts/1000 if fresh else None}
    return units


def interval_power(shadow, start, end):
    """Mean kW from verified power reports that cover most of the interval."""
    reports = (shadow or {}).get("live_power_reports")
    if not reports or end <= start:
        return None
    kwh, covered = metered_interval(reports, start, end)
    return kwh*3600/covered if covered >= 0.8*(end-start) else None


def observations(topology, live, inputs, state, actions, paused, now, policy=POLICY, *, readings=None):
    by_sensor = {key: sensor_reading(s, live, inputs, now) for key, s in topology["sensors"].items()
                 if s.get("enabled", True) and s.get("role") != "occupancy"}
    environment = {k: v for k, v in by_sensor.items() if topology["sensors"][k]["role"] == "environment"}
    targets = [zone_target(zone, live, inputs) for zone in topology["zones"].values()]
    _, bands = season(environment, targets, state, now, policy)
    policy = dict(policy, tracking_bands=bands)
    previous = state.get("definition")
    state["definition"] = topology["fingerprint"]
    trackers = state.setdefault("trackers", {})
    for removed in trackers.keys()-topology["zones"].keys():
        del trackers[removed]
    fusion_memory = state.setdefault("fusion", {})
    for removed in fusion_memory.keys()-topology["zones"].keys():
        del fusion_memory[removed]
    try:
        learning = zone_model.begin(state, topology, policy)
    except Exception as error:  # A damaged learned state must not stop control.
        state.pop("model", None)
        learning = zone_model.begin(state, topology, policy)
        learning["state"]["errors"] = {"model": {"at": now, "error": type(error).__name__}}
    units_now = unit_conditions(topology, live)
    intervened = max((a["proxy_at"] for a in actions), default=0)
    readings = readings or {}

    def power(unit, start, end):
        return interval_power(readings.get(unit), start, end)

    out = {}
    for key, zone in topology["zones"].items():
        primary = by_sensor[zone["primary"]]
        try:
            ref, fusion = fuse(zone, topology, by_sensor, fusion_memory.setdefault(key, {}), now, policy)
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
        if memory and "zone_version" not in memory and previous == topology["fingerprint"]:
            legacy = fingerprint([previous, ref["source"], target, is_paused])
            if memory["identity"] == legacy:
                memory["identity"] = identity
                for room, modes in state.get("maintenance", {}).items():
                    if topology["actuators"].get(room, {}).get("zone") == key:
                        for entry in modes.values():
                            if entry["source_version"] == legacy:
                                entry.update(source_version=identity, learning_version=topology["learning_versions"][room])
                for entry in state.get("effects", {}).values():
                    if entry["zone"] == key and entry["source_version"] == legacy and entry["unit"] in topology["actuators"]:
                        entry.update(source_version=identity, learning_version=topology["learning_versions"][entry["unit"]])
        points = add_points(memory, ref, identity, now, policy)
        memory["zone_version"] = definition
        influencing = sorted((a for a in actions if key in topology["actuators"][a["room"]]["influences"]),
                             key=lambda a: a["proxy_at"])
        changed = influencing[-1]["proxy_at"] if influencing else 0
        after = max(changed, memory["changed_at"])
        forecast = trend(points, after, now, policy) if ref["quality"] == "fresh" else None
        # Arbitration, peer risk and recovery keep the unanchored trend; only the
        # local overshoot checks of running equipment use the anchored response.
        response = (trend(points, after, now, policy, anchored=True)
                    if forecast is None and ref["quality"] == "fresh" and changed > memory["changed_at"]
                    and strengthened_last(influencing) else forecast)
        try:
            modeled = zone_model.observe_zone(learning, key, ref, forecast, environment, units_now, power, now, intervened)
        except Exception as error:
            learning["state"]["zones"].pop(key, None)
            learning["state"].setdefault("errors", {})[key] = {"at": now, "error": type(error).__name__}
            modeled = {"forecast": None, "ready": False, "hold": "model_error", "use": False}
        if modeled["use"]:
            # Like the anchored response, the model only serves the local overshoot
            # checks of running equipment; arbitration, peer risk and recovery keep
            # the trend re-established after each command.
            response = modeled["forecast"]
        result = track(memory, ref, target, forecast, is_paused, now, policy)
        result.update(source_version=identity, observation_definition=definition, source=ref["source"], primary=zone["primary"],
                      primary_reading=primary, inputs=sensors,
                      constraints={k: s for k, s in sensors.items() if topology["sensors"][k]["role"] == "constraint"},
                      fusion=fusion, model_trend=modeled["forecast"], model_hold=modeled["hold"])
        result["response_trend"] = response
        result["recent_trend"] = recent_slope(points, now, policy) if ref["quality"] == "fresh" else None
        out[key] = result
    for room, modes in list(state.get("maintenance", {}).items()):
        home = topology["actuators"].get(room, {}).get("zone")
        state["maintenance"][room] = {mode:entry for mode,entry in modes.items() if home in out
            and entry.get("learning_version") == topology["learning_versions"][room]
            and entry["source_version"] == out[home]["source_version"]}
    if "effects" in state:
        state["effects"] = {key: entry for key,entry in state["effects"].items() if entry["zone"] in out
            and entry["source_version"] == out[entry["zone"]]["source_version"]
            and entry.get("learning_version") == topology["learning_versions"].get(entry["unit"])}
    setting_effect(actions, now, out, topology, state, policy, readings or {})
    return out, environment


def offset_estimate(entry, mode):
    """Estimate the offset from binned running and idle reports, and how far running evidence alone bounds it.

    In cooling a unit runs while setting minus zone reading is below its offset,
    in heating while it is above. Nothing is used when the best cut misplaces
    more than OFFSET_MAX_CONTRADICTION of all reports or, with
    OFFSET_MIN_EVIDENCE idle reports, of either side, so plentiful running
    reports cannot outweigh the idle ones. With enough idle reports, the cut
    misplacing the smallest share of either side lies between the closest
    disagreeing bins, which bound the offset taken there. The bin beyond which
    at least OFFSET_BOUND_EVIDENCE running reports were still seen bounds the
    offset from one side.
    """
    run, idle = binned(entry["run"]), binned(entry["idle"])
    running, idling = sum(run.values()), sum(idle.values())
    result = {"offset": None, "low": None, "high": None, "bound": None,
              "evidence": [round(running, 2), round(idling, 2)], "contradiction": None}
    if running < OFFSET_MIN_EVIDENCE:
        return result
    values = sorted(run.keys() | idle.keys())
    cuts = [values[0]-0.05, *((a+b)/2 for a, b in zip(values, values[1:])), values[-1]+0.05]

    def wrong(cut):
        if mode == "cool":
            return sum(w for x, w in run.items() if x >= cut), sum(w for x, w in idle.items() if x < cut)
        return sum(w for x, w in run.items() if x <= cut), sum(w for x, w in idle.items() if x > cut)

    misplaced = [(wrong(cut), cut) for cut in cuts]
    overall = min(r+i for (r, i), _ in misplaced)/(running+idling)
    sides = ([(max(r/running, i/idling), cut) for (r, i), cut in misplaced]
             if idling >= OFFSET_MIN_EVIDENCE else [])
    least = min((share for share, _ in sides), default=0.0)
    result["contradiction"] = round(max(overall, least), 3)
    if result["contradiction"] > OFFSET_MAX_CONTRADICTION:
        return result
    if sides:
        best = [cut for share, cut in sides if share <= least+1e-9]
        cut = best[len(best)//2]
        if values[0] < cut < values[-1]:
            result.update(offset=round(cut, 2), low=max(x for x in values if x < cut),
                          high=min(x for x in values if x > cut))
    seen = 0
    for x in sorted(run, reverse=mode == "cool"):
        seen += run[x]
        if seen >= OFFSET_BOUND_EVIDENCE:
            result["bound"] = x
            break
    return result


def binned(side):
    """Weight per bin of setting minus zone reading; "-0.0" and "0.0" are one bin."""
    weights = {}
    for key, weight in side.items():
        x = float(key)+0.0
        weights[x] = weights.get(x, 0)+weight
    return weights


def learn_setpoint_offset(local, topology, zones, live, readings, now):
    """Learn the offset between each unit's own thermostat and its zone reading.

    A unit holding a setting runs while its own sensor is past the setting and
    idles once satisfied. Settled power reports above the running threshold, or
    clearly below it while still drawing more than the verified off level, bound
    that offset from either side. Reports are binned by setting minus zone
    reading, one per power report, and fade with a three-day half-life; every
    estimate is refreshed each cycle, so old evidence also fades while no report
    qualifies. Entries of units no longer configured or of another zone
    definition are dropped.
    """
    memory = local.setdefault("setpoint_offset", {})
    for room in list(memory):
        unit = topology["actuators"].get(room)
        if unit is None:
            del memory[room]
            continue
        definition = topology["zone_versions"][unit["zone"]]
        modes = memory[room].setdefault("modes", {})
        for mode in [m for m, entry in modes.items() if entry.get("definition") != definition]:
            del modes[mode]
    for room, unit in topology["actuators"].items():
        if room not in live:
            continue
        adapter, shadow, zone = live[room]["adapter"], readings.get(room) or {}, zones.get(unit["zone"])
        mode, setting = adapter.get("mode"), numeric(adapter.get("setpoint"))
        track = memory.setdefault(room, {"modes": {}})
        if track.get("setting") is None or track["setting"][:2] != [mode, setting]:
            track["setting"] = [mode, setting, now]
        report = adapter.get("power_report_at")
        if (mode not in ACTIVE or setting is None or zone is None or zone["quality"] != "fresh"
                or report is None or report == track.get("power_at")
                or report-max(track["setting"][2], adapter["last_mode_change"]) < OFFSET_SETTLE_SECONDS
                or not current_power_evidence(now, live[room], shadow)):
            continue
        track["power_at"] = report
        watts, off = numeric(adapter["power"]), shadow.get("reversal_low_cutoff")
        high = ((shadow.get("power_evidence") or {}).get("bands", {}).get("high") or {}).get("threshold")
        if watts is None or off is None or high is None:
            continue
        side = "run" if watts > high else "idle" if off < watts <= OFFSET_IDLE_FRACTION*high else None
        if side is None:
            continue
        entry = track["modes"].setdefault(mode, {"definition": topology["zone_versions"][unit["zone"]],
                                                 "run": {}, "idle": {}, "at": now})
        for kind, weights in faded(entry, now).items():
            entry[kind] = {key: round(weight, 4) for key, weight in weights.items() if weight >= 0.01}
        key = f"{round(setting-zone['measured'], 1)+0.0:.1f}"
        entry[side][key] = round(entry[side].get(key, 0)+1, 4)
        entry["at"] = now
    for track in memory.values():
        for mode, entry in track["modes"].items():
            entry.update(offset_estimate(faded(entry, now), mode))
    return memory


def faded(entry, now):
    """The binned reports of an entry as they weigh at `now`."""
    fade = 0.5**(max(0.0, now-entry["at"])/OFFSET_HALF_LIFE_SECONDS)
    return {kind: {key: weight*fade for key, weight in entry[kind].items()} for kind in ("run", "idle")}


def public_setpoint_offsets(memory):
    return [{"unit": room, "mode": mode, "offset": entry.get("offset"), "low": entry.get("low"), "high": entry.get("high"),
             "bound": entry.get("bound"), "samples": entry.get("evidence"), "error": entry.get("contradiction")}
            for room, track in sorted(memory.items()) for mode, entry in sorted(track.get("modes", {}).items())]


def resting_setting(room, mode, zone, local):
    """The setting at which the unit's own thermostat rests with its zone at target, or None until learned.

    With agreeing running and idle evidence this is the target plus the learned
    offset. With running evidence alone it is the first whole setting beyond
    the one at which the unit was still seen running, so it is at least that
    weak; that only says something when it is weaker than the target.
    """
    entry = ((local.get("setpoint_offset") or {}).get(room) or {}).get("modes", {}).get(mode)
    if not entry or zone["target"] is None:
        return None
    if entry.get("offset") is not None:
        return zone["target"]+entry["offset"]
    if entry.get("bound") is not None:
        edge = zone["target"]+entry["bound"]
        setting = floor(edge)+1 if mode == "cool" else ceil(edge)-1
        return setting if DIRECTION[mode]*(zone["target"]-setting) > 0 else None
    return None


def learned_initial(room, mode, zone, state, limits, policy=POLICY):
    bounds = setpoint_bounds(limits)
    if bounds is None or zone["target"] is None:
        return None
    learned = state.get("maintenance", {}).get(room, {}).get(mode)
    resting = resting_setting(room, mode, zone, state)
    chosen = round(zone["target"] if resting is None else resting)
    if resting is None and fast_unit(state, room, mode, policy):
        # Started at the target, a unit that moves its zone fast runs at full output into an overshoot.
        chosen -= DIRECTION[mode]*policy.get("fast_unit_initial_offset_c", 0)
    if learned and learned["source_version"] == zone["source_version"] and learned["target"] == zone["target"]:
        chosen = max(chosen-policy["ordinary_step"], min(chosen+policy["ordinary_step"], learned["setpoint"]))
    return max(bounds[0], min(bounds[1], chosen))


def fast_unit(local, room, mode, policy=POLICY):
    """Whether the learned home response of a unit reaches `fast_unit_rate_c` over the forecast window."""
    entry = ((local.get("home_response") or {}).get(room) or {}).get(mode)
    return bool(entry and entry["samples"] >= HOME_RESPONSE_MIN_SAMPLES
                and entry["rate"] >= policy.get("fast_unit_rate_c", float("inf")))


def assistance_initial(mode, home_zone, limits, policy=POLICY, resting=None):
    """Start cross-zone help weaker than the home zone's resting setting so it is not driven past its target."""
    bounds = setpoint_bounds(limits)
    if bounds is None or home_zone["target"] is None:
        return None
    base = home_zone["target"] if resting is None else resting
    chosen = round(round(base) - DIRECTION[mode]*policy.get("assistance_initial_offset", 1))
    return max(bounds[0], min(bounds[1], chosen))


def allows_assistance(home_zone, mode):
    return (home_zone["quality"] == "fresh" and not home_zone["paused"]
            and home_zone["qualified"] and home_zone["direction"] == mode)


def home_headroom(home_zone, mode, running, learned, policy=POLICY, coast=0.0):
    """Whether helping another zone keeps the unit's own zone from being driven past its target.

    A unit already in `mode` is judged on its zone's projected trajectory over
    the forecast window. A start commits to the minimum run time, so a stopped
    unit is judged on the response learned from its own earlier runs, and may
    not start to help while that response is still unknown. Either way the zone
    keeps moving by the unit's learned `coast` once it stops.
    """
    direction = DIRECTION[mode]
    if running:
        return expected_excess(home_zone, direction)+coast <= TEMP_EPSILON
    entry = (learned or {}).get(mode)
    if not entry or entry["samples"] < HOME_RESPONSE_MIN_SAMPLES:
        return False
    impact = max(0.0, entry["rate"])*policy["min_run_seconds"]/policy["forecast_seconds"]
    return direction*(home_zone["measured"]-home_zone["target"])+impact+coast <= TEMP_EPSILON


def learn_home_response(local, topology, zones, modes, output, readings, live):
    """Learn how fast each unit moves its own zone from report pairs taken while its compressor ran.

    Both reports must follow the unit's last mode change and the start of its
    current stretch above the running power threshold, so fan-only idling does
    not count. Samples of a unit no longer configured, or taken under another
    definition of its zone, are discarded at once, also while the unit is stopped.
    """
    memory = local.setdefault("home_response", {})
    for room in list(memory):
        unit = topology["actuators"].get(room)
        kept = {mode: entry for mode, entry in memory[room].items()
                if unit is not None and entry.get("definition") == topology["zone_versions"][unit["zone"]]}
        if kept:
            memory[room] = kept
        else:
            del memory[room]
    for room, unit in topology["actuators"].items():
        mode, zone = modes.get(room), zones.get(unit["zone"])
        if mode not in ACTIVE or not output.get(room) or zone is None or zone["quality"] != "fresh":
            continue
        recent = zone.get("recent_trend")
        since = (((readings.get(room) or {}).get("power_evidence") or {}).get("bands", {})
                 .get("high", {}).get("since"))
        if (recent is None or recent["from"] < live[room]["adapter"]["last_mode_change"]
                or since is None or since > recent["from"]):
            continue
        entry = memory.setdefault(room, {}).get(mode)
        if entry is None:
            entry = memory[room][mode] = {"definition": topology["zone_versions"][unit["zone"]], "rate": 0.0,
                                          "samples": 0, "at": None}
        if entry["at"] is not None and recent["to"] <= entry["at"]:
            continue
        entry["samples"] += 1
        alpha = max(1/entry["samples"], HOME_RESPONSE_ALPHA)
        entry["rate"] = round(entry["rate"]+alpha*(DIRECTION[mode]*recent["delta"]-entry["rate"]), 4)
        entry["at"] = recent["to"]
    return memory


def public_home_response(memory):
    return [{"unit": room, "mode": mode, "rate": entry["rate"], "samples": entry["samples"], "at": entry["at"]}
            for room, modes in sorted(memory.items()) for mode, entry in sorted(modes.items())]


def learn_coast(local, topology, live, readings, parked, actions, now, policy=POLICY):
    """Learn how far each unit's own zone keeps moving after the unit's compressor stops.

    A stop counts from the unit's last running power report in that mode: when
    the unit is switched off at most COAST_EASED_SECONDS after that report, and
    when a unit eased by its last command keeps its mode but stops drawing
    running power. Its coast is how far past the last zone report before the
    compressor stopped the zone moves until it turns back by `minimum_progress_c`
    or `sparse_report_age_seconds` pass. The window ends early when the unit
    runs again or another unit influencing the zone starts or strengthens, and
    the stop is skipped when such a unit drew running power during it. A stop
    stays pending until its window ends, also once the unit is no longer
    parked, and is dropped with a new zone definition. Each run counts once.
    The mean, and from the second stop the absolute deviation from it, are
    averaged with weight COAST_ALPHA after the first samples. Entries of units
    no longer configured, or of another zone definition, are dropped.
    """
    memory = local.setdefault("coast", {})
    for room in list(memory):
        unit = topology["actuators"].get(room)
        if unit is None:
            del memory[room]
            continue
        definition = topology["zone_versions"][unit["zone"]]
        modes = memory[room].setdefault("modes", {})
        for mode in [m for m, entry in modes.items() if entry.get("definition") != definition]:
            del modes[mode]
        pending = memory[room].get("pending")
        if pending is not None and pending.get("definition") != definition:
            memory[room]["off_at"] = pending["off_at"]
            memory[room]["counted"] = pending.get("from", pending["off_at"])
            del memory[room]["pending"]
    for room, unit in topology["actuators"].items():
        if room not in live:
            continue
        adapter, shadow, track = live[room]["adapter"], readings.get(room) or {}, memory.setdefault(room, {"modes": {}})
        stop, run, pending = parked.get(room), track.get("run"), track.get("pending") or {}
        definition = topology["zone_versions"][unit["zone"]]
        counted = (track.get("counted"), pending.get("from"))
        if (stop is not None and stop["mode"] in ACTIVE
                and stop["off_at"] not in (track.get("off_at"), pending.get("off_at"))):
            ended = run[2] if run is not None and run[0] == stop["mode"] else None
            lag = stop["off_at"]-ended if ended is not None else None
            # After an easing the compressor stopped before the unit was switched off.
            start = ended if lag is not None and lag > POWER_REPORT_GAP_SECONDS else stop["off_at"]
            if start not in counted or start == stop["off_at"]:
                track["pending"] = {"off_at": stop["off_at"], "from": start, "mode": stop["mode"], "definition": definition,
                                    "running": lag is not None and -POWER_REPORT_GAP_SECONDS <= lag <= COAST_EASED_SECONDS}
            elif pending:
                pending["off_at"] = stop["off_at"]
            else:
                # The run was already counted while the unit kept its mode.
                track["off_at"] = stop["off_at"]
        elif run is not None and adapter.get("mode") == run[0] and not pending and run[2] not in counted:
            last = (shadow.get("power_evidence") or {}).get("last_report")
            watts = numeric(adapter.get("power"))
            high = ((shadow.get("power_evidence") or {}).get("bands", {}).get("high") or {}).get("threshold")
            own = next((a for a in reversed(actions) if a["room"] == room), None)
            if (last is not None and last > run[2] and watts is not None and high is not None and watts <= high
                    and own is not None and own["kind"] == "temperature" and not is_strengthening(own)
                    and own["proxy_at"] <= run[2]+POWER_REPORT_GAP_SECONDS):
                track["pending"] = {"off_at": run[2], "from": run[2], "mode": run[0], "definition": definition,
                                    "running": True, "held": True}
        pending = track.get("pending")
        if pending is not None and "resumed" not in pending and not pending.get("held") and adapter.get("mode") in ACTIVE:
            changed = adapter.get("last_mode_change")
            pending["resumed"] = min(now, changed) if changed is not None and changed > pending["off_at"] else now
    for room in topology["actuators"]:
        if room not in live:
            continue
        adapter, shadow, track = live[room]["adapter"], readings.get(room) or {}, memory[room]
        watts = numeric(adapter.get("power"))
        high = ((shadow.get("power_evidence") or {}).get("bands", {}).get("high") or {}).get("threshold")
        if not (adapter.get("mode") in ACTIVE and watts is not None and high is not None and watts > high
                and current_power_evidence(now, live[room], shadow)):
            continue
        report, run = shadow["power_evidence"]["last_report"], track.get("run")
        if run is None or run[0] != adapter["mode"] or report-run[2] > POWER_REPORT_GAP_SECONDS:
            track["run"] = [adapter["mode"], report, report]
        else:
            run[2] = max(run[2], report)
        own = track.get("pending")
        if own is not None and own.get("held") and report > own["from"]:
            own.setdefault("resumed", report)
        # A later run would replace this one, so the stops it disturbs note it now.
        for peer, other in memory.items():
            pending = other.get("pending")
            if (peer != room and pending is not None and report > pending.get("from", pending["off_at"])
                    and topology["actuators"][peer]["zone"] in topology["actuators"][room]["influences"]):
                pending["disturbed_at"] = min(pending.get("disturbed_at", report), report)
    window = policy["sparse_report_age_seconds"]
    for room, unit in topology["actuators"].items():
        track = memory.get(room) or {}
        pending = track.get("pending")
        if pending is None:
            continue
        off, mode, key = pending["off_at"], pending["mode"], unit["zone"]
        start = pending.get("from", off)
        direction = DIRECTION[mode]
        points = local.get("trackers", {}).get(key, {}).get("points", [])
        reference = next((p for p in reversed(points) if p[0] <= start), None)
        cut = min([a["proxy_at"] for a in actions if a["proxy_at"] > start and (
                   a["kind"] == "mode" and a["value"] in ACTIVE if a["room"] == room
                   else key in topology["actuators"][a["room"]]["influences"] and is_strengthening(a))], default=start+window)
        end = min(start+window, cut, pending.get("resumed", cut))
        after = [value for at, value in points if start < at <= end] if reference else []
        extreme, turned = reference[1] if reference else None, False
        for value in after:
            if direction*(value-extreme) > 0:
                extreme = value
            elif direction*(extreme-value) >= policy["minimum_progress_c"]-TEMP_EPSILON:
                turned = True
                break
        if not turned and now < end:
            continue
        track["off_at"], track["counted"] = off, start
        del track["pending"]
        disturbed = pending.get("disturbed_at", end+1) <= end or any(
            other.get("run") and other["run"][2] >= start and other["run"][1] <= end
            for peer, other in memory.items() if peer != room and key in topology["actuators"][peer]["influences"])
        if not pending["running"] or not after or start-reference[0] > window or disturbed:
            continue
        sample = max(0.0, direction*(extreme-reference[1]))
        entry = track["modes"].setdefault(mode, {"definition": topology["zone_versions"][key],
                                                 "coast": 0.0, "spread": 0.0, "samples": 0, "at": None})
        if entry["samples"]:
            weight = max(1/entry["samples"], COAST_ALPHA)
            entry["spread"] = round(entry["spread"]+weight*(abs(sample-entry["coast"])-entry["spread"]), 3)
        entry["samples"] += 1
        weight = max(1/entry["samples"], COAST_ALPHA)
        entry["coast"] = round(entry["coast"]+weight*(sample-entry["coast"]), 3)
        entry["at"] = off
    return memory


def coast_margin(local, room, mode):
    """The learned coast plus its spread once COAST_MIN_SAMPLES stops are known, otherwise none."""
    entry = ((local.get("coast") or {}).get(room) or {}).get("modes", {}).get(mode)
    if not entry or entry["samples"] < COAST_MIN_SAMPLES:
        return 0.0
    return entry["coast"]+entry["spread"]


def running_coast(local, room, mode, now):
    """The coast margin of a unit whose latest running power report in `mode` is current, otherwise none.

    The coast is learned from stops out of running power; a unit already idling
    at low power has little left to coast.
    """
    run = ((local.get("coast") or {}).get(room) or {}).get("run")
    if not run or run[0] != mode or now-run[2] > POWER_REPORT_GAP_SECONDS:
        return 0.0
    return coast_margin(local, room, mode)


def last_running_report(local, room, mode):
    """When the unit last reported running power in `mode`, from the run its coast tracking follows."""
    run = ((local.get("coast") or {}).get(room) or {}).get("run")
    return run[2] if run and run[0] == mode else None


def public_coast(memory):
    return [{"unit": room, "mode": mode, "coast": entry["coast"], "spread": entry["spread"], "samples": entry["samples"],
             "at": entry["at"]} for room, track in sorted(memory.items()) for mode, entry in sorted(track.get("modes", {}).items())]


def learn_report_intervals(local, topology, zones):
    """Learn how often each zone's reading is reported, from the report times of its fresh readings.

    Gaps outside REPORT_INTERVAL_RANGE are repeated reports or outages and do not
    count. The typical interval is the median of the last REPORT_INTERVAL_HISTORY
    gaps and the slow one their 90th percentile, both known once
    REPORT_INTERVAL_MIN gaps are. Another zone definition starts over.
    """
    memory = local.setdefault("report_interval", {})
    for key in list(memory):
        if key not in topology["zones"] or memory[key].get("definition") != topology["zone_versions"][key]:
            del memory[key]
    for key, zone in zones.items():
        at = zone["at"]
        if zone["quality"] != "fresh" or at is None:
            continue
        entry = memory.setdefault(key, {"definition": topology["zone_versions"][key], "last": None, "intervals": []})
        if entry["last"] is not None and at <= entry["last"]:
            continue
        if entry["last"] is not None and REPORT_INTERVAL_RANGE[0] <= at-entry["last"] <= REPORT_INTERVAL_RANGE[1]:
            entry["intervals"] = [*entry["intervals"], round(at-entry["last"], 1)][-REPORT_INTERVAL_HISTORY:]
        entry["last"] = at
        known = sorted(entry["intervals"])
        enough = len(known) >= REPORT_INTERVAL_MIN
        entry.update(typical=median(known) if enough else None,
                     slow=known[min(len(known)-1, int(0.9*len(known)))] if enough else None)
    return memory


def feedback_lag(intervals, key):
    """How long after a command a zone report must be taken to show its effect: half a typical interval.

    With sensors that report about as often as the feedback wait, the first
    report after a command can come seconds after it, before the room responds.
    """
    typical = (intervals.get(key) or {}).get("typical")
    return typical/2 if typical else 0


def report_overdue(zone, learned, now):
    """Whether a fresh zone has gone REPORT_OVERDUE_INTERVALS typical intervals without a report."""
    typical = (learned or {}).get("typical")
    return bool(typical and zone["quality"] == "fresh" and zone["at"] is not None
                and now-zone["at"] > REPORT_OVERDUE_INTERVALS*typical)


def public_report_intervals(memory):
    return [{"zone": key, "typical": entry.get("typical"), "slow": entry.get("slow"), "samples": len(entry["intervals"]),
             "at": entry["last"]} for key, entry in sorted(memory.items())]


def reversals(commands, room, since):
    """Acknowledged starts of a unit in the mode opposite to its previous start, after `since`."""
    count, last = 0, None
    for action in commands:
        if (action["room"] != room or action["status"] != "proxy_echo" or action["kind"] != "mode"
                or action["value"] not in ACTIVE):
            continue
        if last is not None and action["value"] != last and action["proxy_at"] >= since:
            count += 1
        last = action["value"]
    return count


def reversal_wait(room, mode, target, parked, now, state, trace, topology, policy=POLICY):
    """Why a stopped unit may not start in the opposite mode yet, or None.

    The minimum off time and low-power proof protect the compressor. Against
    hunting, the opposite need must hold in the unit's own zone and in the zone
    it would serve for `tracking_dwell_seconds` counted from the stop, so the
    coast of the unit's last run is observed first. Each reversal of the unit in
    the last `reversal_memory_seconds` doubles that time, up to
    `reversal_backoff_max_seconds`, unless the unit's own thermostat target,
    the source of `target_at_send`, is known to have changed since its last
    start: that reversal is asked for, not hunting. Each zone must also have
    reported since the stop.
    """
    limits = {key: policy.get(key, value) for key, value in REVERSAL_DEFAULTS.items()}
    last = next((a for a in reversed(state["commands"]) if a["room"] == room and a["status"] == "proxy_echo"
                 and a["kind"] == "mode" and a["value"] in ACTIVE), None)
    sent = last.get("target_at_send") if last is not None else None
    retargeted = sent is not None and target is not None and sent != target
    count = 0 if retargeted else reversals(state["commands"], room, now-limits["reversal_memory_seconds"])
    required = min(policy["tracking_dwell_seconds"]*2**count, limits["reversal_backoff_max_seconds"])
    keys = {topology["actuators"][room]["zone"], (trace["action_scopes"].get(room) or {}).get("zone")} - {None}
    for key in sorted(keys):
        zone = trace["zones"].get(key)
        if (zone is None or not zone["qualified"] or zone["direction"] != mode
                or zone["at"] is None or zone["at"] <= parked["off_at"]
                or now-max(zone["evidence_from"] or now, parked["off_at"]) < required):
            return f"近期已换向 {count} 次，延长停机后的反向需求确认" if count else "等待停机后重新确认的反向需求"
    return None


def peer_risk(room, zone_key, mode, zones, topology, policy, learned=None):
    direction = DIRECTION[mode]
    limits = []
    for peer, influence in zone_model.risk_influences(room, mode, topology, learned or {}).items():
        zone = zones[peer]
        checks = []
        if peer != zone_key:
            checks.append((peer, zone["measured"], zone["quality"], zone["trend"]))
        checks.extend((key, sensor["value"], sensor["quality"], None) for key, sensor in zone["constraints"].items())
        for key, measured, quality, predicted in checks:
            if quality != "fresh" or zone["target"] is None:
                limits.append({"point": key, "reason": "peer_observation_missing", "influence": influence})
                continue
            side = direction*(measured-zone["target"])
            projected = side + max(0, direction*predicted["delta"]+predicted["uncertainty"]) if predicted else side
            reason = ("peer_comfort_risk" if max(side, projected) > policy["comfort_band"]+TEMP_EPSILON else
                      "peer_near_boundary" if max(side, projected) >= policy["ideal_band"]-policy["peer_ideal_guard_c"] else None)
            if reason:
                limits.append({"point": key, "reason": reason, "influence": influence,
                               "deviation": side, "projected_adverse": projected})
    return limits


def separated(zone_key, rooms, other_zone, other_rooms, topology):
    """Whether two zones and the units serving them stay within `max_cross_influence` of each other."""
    units = topology["actuators"]
    ceiling = topology.get("opposite_operation", {}).get("max_cross_influence", 0.1)
    return (zone_key != other_zone and topology["links"].get(tuple(sorted((zone_key, other_zone))), 0) <= ceiling
            and all(units[r]["influences"].get(other_zone, 0) <= ceiling for r in rooms)
            and all(units[r]["influences"].get(zone_key, 0) <= ceiling for r in other_rooms))


def opposing_allowed(room, zone_key, peer, modes, zones, topology, assisting=()):
    """Whether `peer` may keep its opposite mode while `room` serves `zone_key`.

    With opposite operation enabled, a peer serving its own zone may run or idle
    in the opposite mode when the two zones and units are separated, as long as
    its zone does not ask for the opposite of its mode. A peer helping another
    zone always yields.
    """
    if not topology.get("opposite_operation", {}).get("enabled", False) or peer in assisting:
        return False
    peer_zone = topology["actuators"][peer]["zone"]
    zone = zones[peer_zone]
    return (zone["quality"] == "fresh" and not zone["paused"] and zone["direction"] in {None, modes[peer]}
            and separated(zone_key, [room], peer_zone, [peer], topology))


def response_ready(now, zone, action, wait, lag=0):
    return action is None or (now-action["proxy_at"] >= wait and zone["at"] is not None and zone["at"] > action["proxy_at"]+lag)


def is_strengthening(action):
    return (action["value"] in ACTIVE if action["kind"] == "mode" else
            increases_output(action["before"][0], action["before"][1], action["value"]))


def last_request(actions, room):
    """When the unit was last asked for more output, unless a reduction followed; initial settings do not count."""
    for action in reversed(actions):
        if action["room"] == room and action["purpose"] not in {"reversal_initial", "initial_safety_easing"}:
            return action["proxy_at"] if is_strengthening(action) else None
    return None


def strengthened_last(actions):
    """Whether the latest action, or the start that an initial setting follows, strengthened output."""
    for action in reversed(actions):
        if action["purpose"] not in {"reversal_initial", "initial_safety_easing"}:
            return is_strengthening(action)
    return False


def assistance_run(room, home, mode, setting, actions):
    """Return the zone the unit's current run still helps and whether that run began as help."""
    run = []
    for action in reversed(actions):
        if action["room"] == room:
            run.append(action)
            if action["kind"] == "mode":
                break
    helped = baseline = None
    for action in reversed(run):
        if not is_strengthening(action):
            continue
        zone = (action.get("control") or {}).get("zone", home)
        if zone == home:
            helped = baseline = None
            continue
        if helped is None:
            baseline = None if action["kind"] == "mode" else action["before"][1]
        helped = zone
    if helped is not None and baseline is not None and not increases_output(mode, baseline, setting):
        return None, False
    return helped, helped is not None and baseline is None


def allocation_scope(room, zone, zones, environment, topology):
    return {"unit": room, "zone": zone, "target": zones[zone]["target"], "source_version": zones[zone]["source_version"],
            "definition": topology["action_versions"][room], "learning_version": topology["learning_versions"][room],
            "at": zones[zone]["at"], "before_c": zones[zone]["measured"], "weather_c": outdoor_estimate(environment)}


def maintain_setting(now, room, mode, setting, zone, local, readings, other_output, policy, learning_version):
    if other_output or zone["intent"] != "maintain" or zone["trend"] is None:
        return
    points = local["trackers"][zone["key"]]["points"]
    proof = readings.get("power_evidence") or {}
    last = proof.get("last_report")
    under_load = proof.get("bands", {}).get("above_low", {}).get("seconds", 0)
    start = max(readings.get("operation_since", 0), now-policy["maintain_confirmation_seconds"]-600)
    recent = [(t, v) for t, v in points if t > start and t >= now-policy["maintain_confirmation_seconds"]-600]
    if (len(recent) >= 2 and recent[-1][0]-recent[0][0] >= policy["maintain_confirmation_seconds"]
            and under_load >= policy["maintain_confirmation_seconds"] and last is not None
            and all(abs(v-zone["target"]) <= policy["tracking_band"]+TEMP_EPSILON for _, v in recent)
            and abs(zone["trend"]["delta"]) <= policy["minimum_progress_c"]):
        local.setdefault("maintenance", {}).setdefault(room, {})[mode] = {
            "setpoint": setting, "target": zone["target"], "source_version": zone["source_version"],
            "at": recent[-1][0], "observed_seconds": recent[-1][0]-recent[0][0], "learning_version":learning_version}


def comparison_rank(options, zone, mode, environment, local, policy):
    outdoor = outdoor_estimate(environment, policy)
    scores = {}
    for room in options:
        samples = [e for e in local.get("effects", {}).values() if e["unit"] == room and e["mode"] == mode and e["useful"]
                   and e["source_version"] == zone["source_version"] and e["target"] == zone["target"]
                   and abs(e["start_c"]-zone["measured"]) <= 0.4 and outdoor is not None
                   and e["weather_c"] is not None and abs(e["weather_c"]-outdoor) <= 3
                   and e["covered_seconds"] >= 0.8*e["interval_seconds"] and e["covered_seconds"] > 0]
        if len(samples) >= policy["effect_samples_min"]:
            scores[room] = median(e["watt_hours"]/e["improvement"] for e in samples)
    return scores if len(scores) >= 2 else {}


def quiet_power(now, live, shadow, duration, *, after=None):
    proof = shadow.get("power_evidence") or {}
    low = proof.get("bands", {}).get("low", {})
    watts = numeric(live["adapter"]["power"])
    cutoff = shadow.get("reversal_low_cutoff")
    if (not current_power_evidence(now, live, shadow) or watts is None or cutoff is None or watts >= cutoff
            or (since := low.get("since")) is None):
        return False
    return proof["last_report"]-max(since, after or since) >= duration


def unpowered(now, peer, need, zone, live, readings, actions, policy):
    """A unit that stayed at off-level power since it was last asked to run does not hold a zone assignment."""
    shadow = readings.get(peer) or {}
    setting = numeric(live[peer]["adapter"]["setpoint"])
    asked = max([live[peer]["adapter"]["last_mode_change"],
                 *(a["proxy_at"] for a in actions if a["room"] == peer and is_strengthening(a))])
    grace = policy.get("assignment_power_grace_seconds", 240)
    since = (shadow.get("power_evidence") or {}).get("bands", {}).get("low", {}).get("since")
    # Another unit can start only after the feedback wait that follows this request,
    # so the window runs one more wait past it. Later, a quiet unit is strengthened
    # first, which opens a new window.
    end = max(grace, policy["feedback_wait_seconds"]) + policy["feedback_wait_seconds"]
    return (setting is not None and zone["measured"] is not None
            and DIRECTION[need]*(setting-zone["measured"]) > policy["tracking_band"]+TEMP_EPSILON
            and grace <= now-asked <= end
            and since is not None and since <= asked
            and quiet_power(now, live[peer], shadow, grace, after=asked))


def exit_wait(room, direction, now, live, readings, state, policy):
    """An opposite stop echo alone does not free the next mode to strengthen."""
    return any(peer != room and peer in live and live[peer]["adapter"]["mode"] == "off"
               and parked.get("handoff") and parked["mode"] != direction
               and ((live[room].get("temperature_report_at") or 0) <= parked["off_at"]
                    or (live[peer].get("temperature_report_at") or 0) <= parked["off_at"]
                    or not quiet_power(now,live[peer],readings.get(peer,{}),policy["lower_output_observe_seconds"],
                                       after=parked["off_at"]))
               for peer, parked in state["parked"].items())


def yielding_safe(zone, direction, policy):
    # Consider deterioration in the direction the yielding unit is currently
    # counteracting. A genuine opposite demand may wait only inside comfort.
    if zone["paused"] or zone["quality"] != "fresh" or zone["target"] is None:
        return False
    deficit = DIRECTION[direction]*(zone["target"]-zone["measured"])
    forecast = zone["trend"]
    risk = max(0, -DIRECTION[direction]*forecast["delta"]+forecast["uncertainty"]) if forecast else 0
    return deficit+risk < policy["comfort_band"]-TEMP_EPSILON


def conflict_options(demands, modes, live, readings, feasible, zones, control_ready, topology, configurations, parked, now, policy,
                     assisting=()):
    options, blocked = {}, {}
    units = topology["actuators"]
    for zone in demands:
        direction = zones[zone]["direction"]
        blocked[zone] = "opposing_output_cannot_yield"
        for room in sorted(feasible[zone], key=lambda r:(units[r]["zone"] != zone, modes[r] != direction,
                                                        units[r].get("priority",0), r)):
            mode, setting = modes[room], numeric(live[room]["adapter"]["setpoint"])
            if not (mode == direction and setting is not None and automatic_setpoint(setting, DIRECTION[mode],
                        configurations[room]["soft_limits"][mode]) is not None or
                    mode == "off" and room in parked):
                continue
            blockers = [r for r, m in modes.items() if r != room and m not in {direction, "off", "fan_only"}
                        and not opposing_allowed(room, zone, r, modes, zones, topology, assisting)]
            if any(modes[r] not in ACTIVE or not control_ready.get(r) or r not in readings or
                   readings[r].get("reversal_low_cutoff") is None or
                   not current_power_evidence(now,live[r],readings[r]) or
                   not yielding_safe(zones[units[r]["zone"]],modes[r],policy) for r in blockers):
                continue
            options[zone] = (room, sorted(blockers))
            blocked.pop(zone)
            break
        if not feasible[zone]:
            blocked[zone] = "no_comfort_safe_assignment"
    return options, blocked


def contest_owner(demands, options, local, actions, zones, now, policy):
    served = {key: max((a["proxy_at"] for a in actions if a.get("control",{}).get("zone") == key
                        and is_strengthening(a) and a["proxy_at"] >= (zones[key]["evidence_from"] or 0)), default=0)
              for key in options}
    owner = local.get("owner")
    plan = local.get("handoff")
    if owner in options:
        elected_at = local.get("selected_at",0)
        turn = min((a["proxy_at"] for a in actions if a.get("control",{}).get("zone") == owner and
                    is_strengthening(a) and a["proxy_at"] >= elected_at),default=elected_at)
        if (plan and plan["owner"] == owner) or now-turn < policy["peer_fairness_wait_seconds"]:
            return owner
    if owner in options and len(options) > 1 and not served.get(owner):
        # The selected area already had a feasible opportunity. Yield the
        # next arbitration slot if it produced no successful increase.
        return next(key for key in demands if key in options and key != owner)
    return min(options, key=lambda k: (abs(zones[k]["error"]) <= policy["comfort_band"]+TEMP_EPSILON,
                                       max(zones[k]["evidence_from"] or 0, served[k]), demands.index(k)), default=None)


def handoff_step(owner, choice, zones, modes, live, readings, actions, ready, topology, local, now, policy):
    plan = local.get("handoff")
    room = choice[0] if choice else None
    blockers = choice[1] if choice else []
    direction = zones[owner]["direction"] if owner is not None else None
    # A plan keys off the actual observation and equipment dependencies.
    binding = topology["action_versions"][room] if room is not None else None
    if plan and (plan["owner"] != owner or plan["receiver"] != room or plan["direction"] != direction or
                 plan["definition"] != binding or plan["source_version"] != zones[owner]["source_version"] or
                 plan["blocker"] not in modes or plan["blocker_definition"] != topology["action_versions"][plan["blocker"]] or
                 plan["blocker_version"] != zones[topology["actuators"][plan["blocker"]]["zone"]]["source_version"]):
        plan = None
        local.pop("handoff",None)
    if plan is None and blockers:
        blocker = blockers[0]
        plan = {"owner":owner,"receiver":room,"blocker":blocker,"direction":direction,"selected_at":now,
                "definition":binding,"source_version":zones[owner]["source_version"],
                "blocker_definition":topology["action_versions"][blocker],
                "blocker_version":zones[topology["actuators"][blocker]["zone"]]["source_version"]}
        local["handoff"] = plan
    if plan is None:
        return None
    blocker = plan["blocker"]
    off = next((a for a in reversed(actions) if a["room"] == blocker and a["purpose"] == "handoff_off" and
                a.get("control",{}).get("handoff_at") == plan["selected_at"]),None)
    reduce = next((a for a in reversed(actions) if a["room"] == blocker and a["purpose"] == "handoff_reduce" and
                   a.get("control",{}).get("handoff_at") == plan["selected_at"]),None)
    peer_zone = zones[topology["actuators"][blocker]["zone"]]
    if off:
        if (not quiet_power(now,live[blocker],readings.get(blocker,{}),policy["lower_output_observe_seconds"],after=off["proxy_at"]) or
                modes[blocker]!="off" or not all(response_ready(now,z,off,policy["reduction_wait_seconds"])
                                                 for z in (zones[owner],peer_zone))):
            return dict(plan,phase="verify_exit",reason="observe_both_sensors_and_low_power_after_off")
        local.pop("handoff",None)
        if blockers:
            return handoff_step(owner,choice,zones,modes,live,readings,actions,ready,topology,local,now,policy)
        return dict(plan,phase="serve",reason="exit_verified")
    if blocker not in blockers:
        local.pop("handoff",None)
        return None
    if not ready.get(blocker):
        return dict(plan,phase="limited",reason="yielding_equipment_locked")
    if reduce and not all(response_ready(now,z,reduce,policy["reduction_wait_seconds"]) for z in (zones[owner],peer_zone)):
        return dict(plan,phase="verify_reduction",reason="observe_both_sensors_after_reduction")
    if reduce or quiet_power(now,live[blocker],readings.get(blocker,{}),policy["lower_output_observe_seconds"]):
        return dict(plan,phase="exit",reason="reduced_or_proven_dormant_opposition")
    return dict(plan,phase="reduce",reason="yield_one_bounded_step")


def coordinate(live, readings, ready, state, now, configurations, connected, topology, inputs, paused, trace,
               policy=POLICY, *, control_ready=None):
    local = state.setdefault("closed_loop", {})
    units = topology["actuators"]
    actions = [a for a in state["commands"] if a["status"] == "proxy_echo" and a["room"] in units]
    zones, environment = observations(topology, live, inputs, local, actions, paused, now, policy, readings=readings)
    for key, zone in zones.items():
        zone["key"] = key
    try:
        learned = zone_model.influence(local.get("model"), topology, policy)
        # Learned influence is always recorded, but changes allocation only when
        # enabled and when both zones involved have ready models.
        gated = zone_model.trusted(learned, local["model"], topology) if zone_model.active(policy) else {}
        model_summary = zone_model.summary(local.get("model"), zones, learned, policy, topology)
    except Exception as error:
        learned = gated = {}
        model_summary = {"active": zone_model.active(policy), "errors": {"summary": {"at": now, "error": type(error).__name__}}}
    modes = {room: live[room]["adapter"]["mode"] for room in connected}
    output = {room: mode in ACTIVE and room in readings and credible_output(now, live[room], readings[room])
              for room, mode in modes.items()}
    assisting = {room for room, mode in modes.items()
                 if mode in ACTIVE and numeric(live[room]["adapter"]["setpoint"]) is not None and assistance_run(
                     room, units[room]["zone"], mode, numeric(live[room]["adapter"]["setpoint"]), actions)[0] is not None}
    duration = policy["peer_fairness_wait_seconds"]
    candidates, reasons, scopes = [], {}, {}
    demands = sorted((key for key, z in zones.items() if z["qualified"]), key=lambda key: (
        -int(abs(zones[key]["error"]) > policy["comfort_band"]+TEMP_EPSILON),
        -(abs(zones[key]["error"]) + min(zones[key]["duration"]/duration, 4)*0.2), key))
    # Check controllability independently from zone temperature. Foreign-zone
    # equipment can act only when its physical area is observed and protected.
    known_groups = {unit["lock_group"] for unit in units.values()}
    orphan_hold = any(key not in known_groups for key in state["holds"])
    uncertain_window = policy.get("command_uncertain_seconds", 180)
    cmd_failures = state.get("command_failures", {})
    uncertain = {
        zone for a in state["commands"] if a["status"] == "unconfirmed" and a["room"] in units
        and (
            orphan_hold
            or units[a["room"]]["lock_group"] in state["holds"]
            or (
                (cf := cmd_failures.get(a["room"])) is not None
                and cf.get("command_at") == a["sent_at"]
                and now < cf.get("until", 0)
                and now - cf.get("at", a["sent_at"]) <= uncertain_window
            )
        )
        for zone in units[a["room"]]["influences"]
    }
    control_ready = ready if control_ready is None else control_ready
    response = learn_home_response(local, topology, zones, modes, output, readings, live)
    offsets = learn_setpoint_offset(local, topology, zones, live, readings, now)
    coasts = learn_coast(local, topology, live, readings, state["parked"], actions, now, policy)
    intervals = learn_report_intervals(local, topology, zones)
    for key, zone in zones.items():
        zone["report_overdue"] = report_overdue(zone, intervals.get(key), now)
    feasible = {key: [r for r in sorted(connected) if control_ready.get(r) and key in units[r]["influences"] and key not in uncertain
                       and zones[units[r]["zone"]]["quality"] == "fresh" and not zones[units[r]["zone"]]["paused"]
                       and (units[r]["zone"] == key or allows_assistance(
                           zones[units[r]["zone"]], zones[key]["direction"])
                           and home_headroom(zones[units[r]["zone"]], zones[key]["direction"],
                                             modes[r] == zones[key]["direction"], response.get(r), policy,
                                             coast_margin(local, r, zones[key]["direction"]))
                           and not zone_model.negligible(gated, r, zones[key]["direction"], key))
                       and zones[key]["direction"] in live[r]["adapter"]["modes"]
                       and not any(x["reason"] != "peer_near_boundary"
                                   for x in peer_risk(r, key, zones[key]["direction"], zones, topology, policy, gated))]
                for key in demands}
    # Equipment cannot strengthen on an overdue reading, so such a zone neither
    # takes the allocation from zones that can act nor starts a handoff.
    actionable = {key: [r for r in rooms if not (zones[key]["report_overdue"] or zones[units[r]["zone"]]["report_overdue"])]
                  for key, rooms in feasible.items()}
    stale = {key for key in demands if zones[key]["report_overdue"] or feasible[key] and not actionable[key]}
    electable = [key for key in demands if key not in stale]
    contest = len({zones[key]["direction"] for key in electable}) > 1
    blocked = {}
    contender = local.get("owner")
    co_owners = {}
    if contest:
        options, blocked = conflict_options(electable,modes,live,readings,actionable,zones,control_ready,topology,
                                            configurations,state["parked"],now,policy,assisting)
        owner = contest_owner(electable,options,local,actions,zones,now,policy)
        handoff = handoff_step(owner,options.get(owner),zones,modes,live,readings,actions,ready,topology,local,now,policy)
        elected = options[owner][0] if owner is not None else None
        if owner is not None and topology.get("opposite_operation", {}).get("enabled", False):
            # An opposite demand of a separated zone is served by its own unit at the same time.
            for key in electable:
                choice = options.get(key)
                if (choice is not None and not choice[1] and zones[key]["direction"] != zones[owner]["direction"]
                        and units[choice[0]]["zone"] == key and separated(owner, feasible[owner], key, [choice[0]], topology)):
                    co_owners[key] = choice[0]
    else:
        owner = next((key for key in electable if feasible[key]),None)
        # Once an off is in the journal its low-power gate remains in force,
        # even when the two-sided intent no longer qualifies for this plan.
        local.pop("handoff",None)
        handoff = elected = None
    need = zones[owner]["direction"] if owner is not None else "hold" if all(z["quality"] == "fresh" for z in zones.values()) else "unknown"
    energy_scores = comparison_rank(feasible[owner], zones[owner], need, environment, local, policy) if owner else {}
    if owner != contender:
        local.update(owner=owner, selected_at=now)
    trace.update(topology=topology["observation_version"], definition=topology["fingerprint"], zones=zones,
                 environment=environment, season=local.get("season"), owner=owner, demand_order=demands, feasible=feasible, output_evidence=output,
                 risks={}, equipment={}, observations_after={}, action_scopes=scopes, energy_scores=energy_scores,
                 recent_effects=list(local.get("effects", {}).values())[-8:], uncertain_zones=sorted(uncertain),
                 handoff=handoff, conflict=contest, yielding_blocks=blocked, elected=elected, zone_model=model_summary,
                 home_response=public_home_response(response), setpoint_offsets=public_setpoint_offsets(offsets),
                 coast=public_coast(coasts), report_intervals=public_report_intervals(intervals),
                 co_owners=sorted(co_owners), assisting=sorted(assisting))
    for key in demands:
        if key != owner and key not in co_owners:
            zones[key].update(intent="limited", reason="unconfirmed_influencing_equipment" if key in uncertain else
                              "report_overdue" if key in stale else
                              blocked.get(key, "conflicting_priority" if feasible[key] else "no_safe_equipment"))
    for room in sorted(connected):
        unit = units[room]
        home = unit["zone"]
        serve = (owner if owner in unit["influences"] and not zone_model.negligible(gated, room, need, owner)
                 else home)
        room_need = zones[serve]["direction"] if serve in co_owners else need
        served = owner == serve or co_owners.get(serve) == room
        local_zone, zone = zones[home], zones[serve]
        mode, setting = modes[room], numeric(live[room]["adapter"]["setpoint"])
        if not ready.get(room) or local_zone["paused"] or local_zone["quality"] != "fresh" or local_zone["target"] is None:
            trace["equipment"][room] = "equipment_not_controllable" if not ready.get(room) else "local_zone_unavailable_or_paused"
            continue
        row = readings[room]
        scopes[room] = allocation_scope(room, serve, zones, environment, topology)
        scopes[room]["mode"] = room_need if mode == "off" else mode
        power = row.get("power_evidence") or {}
        scopes[room]["power_context"] = power.get("context")
        trace["equipment"][room] = {"power_context": power.get("context"), "power_at": power.get("last_report"),
                                    "bands": power.get("bands"), "served_zone": serve}
        own = next((a for a in reversed(actions) if a["room"] == room), None)
        last_up = next((a for a in reversed(actions) if serve in units[a["room"]]["influences"] and
                        ((a.get("control") or {}).get("zone", units[a["room"]]["zone"]) == serve or a["room"] == room)
                        and is_strengthening(a)), None)
        trace["observations_after"][room] = {"zone_report": zone["at"], "last_increase": last_up["proxy_at"] if last_up else None,
                                              "own_command": own["proxy_at"] if own else None}
        risks = (peer_risk(room, serve, room_need if room_need in ACTIVE else mode, zones, topology, policy, gated)
                 if mode in ACTIVE or room_need in ACTIVE else [])
        trace["risks"][room] = risks
        active_risk = peer_risk(room, home, mode, zones, topology, policy, gated) if mode in ACTIVE else []
        own_critical_need = (mode in ACTIVE and local_zone.get("error") is not None and
                             DIRECTION[mode]*local_zone["error"] >= policy["comfort_band"]-TEMP_EPSILON)
        red_risk = any(r["reason"] == "peer_comfort_risk" for r in active_risk) and not own_critical_need
        opposite = {peer for peer, m in modes.items() if peer != room and m not in {"off", "fan_only", room_need}
                    and not opposing_allowed(room, serve, peer, modes, zones, topology, assisting)}
        own_wait = response_ready(now, local_zone, own, policy["feedback_wait_seconds"], feedback_lag(intervals, home))
        up_wait = response_ready(now, zone, last_up, policy["feedback_wait_seconds"], feedback_lag(intervals, serve))
        handoff_wait = (handoff is not None and handoff["phase"] != "serve"
                        or room_need in ACTIVE and exit_wait(room,room_need,now,live,readings,state,policy))
        # Stale readings may still justify less output, never more.
        overdue = local_zone["report_overdue"] or zone["report_overdue"]
        can_strengthen = (served and room in feasible.get(serve, ()) and not opposite and own_wait and up_wait
                          and not overdue and not handoff_wait
                          and (elected is None or room == elected or co_owners.get(serve) == room))
        if last_up is not None and not up_wait and served:
            zone["intent"] = "observe"
        priority = unit.get("priority", 0)
        rank = (int(home != serve), round(energy_scores.get(room, float("inf")), 4),
                priority, -unit["influences"][serve])
        if handoff and room == handoff["blocker"] and handoff["phase"] != "serve":
            reasons[room] = handoff["reason"]
            # Bind each candidate to the local observation of the yielding
            # equipment as well as the elected plan kept in the trace.
            scopes[room] = allocation_scope(room,home,zones,environment,topology)
            scopes[room].update(mode=mode,power_context=power.get("context"),handoff_at=handoff["selected_at"],
                                handoff_phase=handoff["phase"])
            if handoff["phase"] == "exit":
                candidates.append((0,rank,room,"mode","off","handoff_off"))
            elif handoff["phase"] == "reduce" and mode in ACTIVE and setting is not None and output.get(room):
                if response_ready(now,local_zone,own,policy["reduction_wait_seconds"]):
                    step = automatic_setpoint(setting,-DIRECTION[mode]*policy["ordinary_step"],configurations[room]["soft_limits"][mode])
                    if step is None:
                        handoff.update(phase="exit",reason="yield_at_safe_boundary")
                        scopes[room]["handoff_phase"] = "exit"
                        candidates.append((0,rank,room,"mode","off","handoff_off"))
                    else:
                        candidates.append((1,rank,room,"temperature",step,"handoff_reduce"))
                else:
                    reasons[room]="verify_previous_yielding_action"
            continue
        if mode == "off":
            # A zone's own unit does not wait for a weaker unit that only reaches it partly.
            live_same = [r for r in feasible.get(serve, ()) if modes[r] == room_need and r != room
                         and (not policy.get("own_unit_first", 0)
                              or units[r]["influences"].get(serve, 0) >= unit["influences"].get(serve, 0))]
            idle = {peer for peer in live_same if unpowered(now, peer, room_need, zone, live, readings, actions, policy)}
            if live_same:
                # A local primary that is responding gets a full measured window.
                # A saturated, inactive, or ineffective unit need not hold allocation forever.
                def capable(peer):
                    setting = numeric(live[peer]["adapter"]["setpoint"])
                    if setting is None:
                        return False
                    space = automatic_setpoint(setting, DIRECTION[room_need], configurations[peer]["soft_limits"][room_need])
                    last_effect = next((v for v in reversed(list(local.get("effects", {}).values()))
                                        if v["unit"] == peer and v["zone"] == serve and v["target"] == zone["target"]), None)
                    return (space is not None and (last_effect is None or last_effect["useful"])
                            and peer not in idle)
                if any(capable(peer) for peer in live_same):
                    reasons[room] = "maintain_existing_zone_assignment"
                    continue
            if can_strengthen and room in state["parked"] and room_need in live[room]["adapter"]["modes"]:
                candidates.append((3, rank, room, "mode", room_need, "energy_start"))
                reasons[room] = "start_beside_unpowered_unit" if idle else "start_for_confirmed_zone_error"
            else:
                reasons[room] = ("wait_overdue_report" if overdue else
                                 "wait_opposite_or_observation" if opposite or handoff_wait or not own_wait or not up_wait
                                 else "no_admissible_start")
            continue
        if mode not in ACTIVE or setting is None:
            continue
        bounds = setpoint_bounds(configurations[room]["soft_limits"][mode])
        if bounds is None:
            continue
        direction = DIRECTION[mode]
        current_excess = direction*(local_zone["measured"]-local_zone["target"])
        quiet = quiet_power(now, live[room], row, policy["lower_output_observe_seconds"])
        eased = own is not None and own["kind"] == "temperature" and not is_strengthening(own)
        weakest = bounds[1] if mode == "cool" else bounds[0]

        holding = bool(policy.get("ease_hold", 0)) and home == serve

        def stop_or_ease(reason, *, hold=False):
            # While the minimum run time blocks a stop, the weakest soft-limit
            # setting is the only way to end active output immediately. A held
            # run eases the same way and then rests on the unit's own thermostat,
            # which resumes at low output, until the zone passes the ideal band.
            within = now-live[room]["adapter"]["last_mode_change"] < policy["min_run_seconds"]
            if (within or hold) and setting != weakest and not increases_output(mode, setting, weakest):
                candidates.append((0, rank, room, "temperature", weakest, "min_run_easing" if within else "hold_easing"))
                reasons[room] = "ease_within_minimum_runtime" if within else "ease_and_hold"
            elif hold and current_excess <= policy["ideal_band"]+TEMP_EPSILON:
                reasons[room] = "hold_at_weakest_setting"
            else:
                candidates.append((0, rank, room, "mode", "off", "energy_off"))
                reasons[room] = reason

        if (current_excess > policy["comfort_band"] + TEMP_EPSILON
                and local_zone["at"] > live[room]["adapter"]["last_mode_change"]):
            if output[room]:
                stop_or_ease("exit_local_comfort_overrun")
                continue
            if quiet and (eased or setting == weakest):
                candidates.append((0, rank, room, "mode", "off", "energy_off"))
                reasons[room] = "exit_eased_dormant_overrun"
                continue
        idle_since = max(live[room]["adapter"]["last_mode_change"], last_running_report(local, room, mode) or 0)
        if (holding and setting == weakest and not output[room] and not (local_zone["qualified"] and local_zone["direction"] == mode)
                and now-idle_since >= policy.get("ease_hold_idle_seconds", 3600)):
            candidates.append((0, rank, room, "mode", "off", "energy_off"))
            reasons[room] = "exit_idle_hold"
            continue
        local_prediction = local_zone["response_trend"]
        # The zone keeps moving after this unit stops, so a stop is judged on where it would come to rest.
        expected = expected_excess(local_zone, direction)+running_coast(local, room, mode, now)
        overrun = expected > policy["ideal_band"]+TEMP_EPSILON
        high_band = power.get("bands", {}).get("high", {})
        direct = (output[room] and high_band.get("seconds", 0) >= configurations[room].get("overshoot_high_power_seconds", 180)
                  and current_excess >= policy["ideal_band"]-TEMP_EPSILON
                  and (local_prediction is None or direction*local_prediction["delta"] > -policy["minimum_progress_c"]))
        # A separated unit serving its own zone may keep an opposite mode beside the owner's units.
        others = [r for r in feasible.get(owner, ()) if r != room]
        tolerated = bool(others) and all(opposing_allowed(r, owner, room, modes, zones, topology, assisting) for r in others)
        blocks_needed = owner is not None and room_need != mode and not tolerated and not any(
            z["qualified"] and z["direction"] == mode and name in unit["influences"] for name,z in zones.items())
        redundant = (owner is None and priority > 0 and local_zone["intent"] == "maintain" and local_prediction
                     and abs(local_prediction["delta"])+local_prediction["uncertainty"] <= policy["minimum_progress_c"]
                     and any(output[p] and p != room and modes[p] == mode and units[p]["zone"] == home for p in output))
        helped, help_started = assistance_run(room, home, mode, setting, actions)
        home_needs = local_zone["qualified"] and local_zone["direction"] == mode
        # Help added to a home run is withdrawn as soon as this unit may no longer
        # help, whoever owns the allocation. A run started to help ends then unless
        # the home zone needs this mode, and while it does the home zone governs it.
        lost = helped is not None and room not in feasible.get(helped, ())
        lost_help = lost and not help_started
        assistance_limited = helped is not None and current_excess >= policy["tracking_band"] - TEMP_EPSILON
        assistance_orphaned = helped is not None and (owner != helped or lost) and not home_needs
        reducing = (direct or red_risk or assistance_limited or assistance_orphaned or lost_help
                    or expected > policy["tracking_band"]+TEMP_EPSILON or blocks_needed or redundant)
        low = power.get("bands", {}).get("low", {})
        return_after = response_ready(now, local_zone, own, policy["reduction_wait_seconds"])
        if own and quiet and low["since"] > own["proxy_at"]:
            return_after = return_after or now-own["proxy_at"] >= policy["reduction_wait_seconds"]
        if own and own["purpose"] == "min_run_easing" and overrun:
            # That easing only bridged the minimum run; a projected overrun stops output once it has passed.
            return_after = return_after or now-live[room]["adapter"]["last_mode_change"] >= policy["min_run_seconds"]
        if reducing:
            if local_zone["intent"] == "maintain":
                local_zone["intent"] = "weaken"
            if not return_after:
                reasons[room] = "wait_new_local_feedback_after_reduction"
                continue
            proposed = (bounds[1] if mode == "heat" and setting > bounds[1] else bounds[0]
                        if mode == "cool" and setting < bounds[0] else
                        automatic_setpoint(setting, -direction*policy["ordinary_step"], configurations[room]["soft_limits"][mode]))
            # Help withdrawn while the home zone still needs this mode steps back to
            # the setting before the help, not to where the unit would rest.
            withdrawing = lost_help and home_needs and not (
                direct or red_risk or assistance_limited or blocks_needed or redundant
                or expected > policy["tracking_band"]+TEMP_EPSILON)
            resting = None if withdrawing else resting_setting(room, mode, local_zone, local)
            if proposed is not None and resting is not None:
                # A reduction goes at least to where the unit's own thermostat rests with its zone at target.
                resting = max(bounds[0], min(bounds[1], round(resting)))
                if increases_output(mode, resting, proposed):
                    proposed = resting
            stop = (blocks_needed or red_risk or redundant or current_excess > policy["ideal_band"]
                    or assistance_orphaned and help_started)
            if blocks_needed and quiet:
                candidates.append((0, rank, room, "mode", "off", "energy_off"))
                reasons[room] = "exit_dormant_opposition"
            elif output[room] and ((eased or proposed is None) and stop or overrun):
                # One setpoint step at a time cannot stop a projected overrun past the ideal band.
                stop_or_ease("exit_after_assistance_ended" if assistance_orphaned else
                             "exit_contrary_or_risky_output" if stop else "exit_projected_overrun",
                             hold=holding and helped is None and not (blocks_needed or red_risk or redundant))
            elif output[room] and proposed is not None:
                candidates.append((1, rank, room, "temperature", proposed, "zone_reduce"))
                reasons[room] = ("high_power_overrun" if direct else
                                 "reduce_at_assistance_limit" if assistance_limited or lost_help and not assistance_orphaned
                                 else "reduce_after_assistance_ended" if assistance_orphaned
                                 else "reduce_projected_or_neighbor_overrun")
            else:
                reasons[room] = "wait_verified_output_or_off_proof"
            continue
        asked, ran = last_request(actions, room), last_running_report(local, room, mode)
        # A unit asked for more output that has not drawn running power since gets time to start before more is asked.
        awaiting = (asked is not None and (ran is None or ran < asked)
                    and now-asked < policy.get("output_wait_seconds", 0))
        if mode == room_need and can_strengthen and not awaiting:
            magnitude = policy["ordinary_step"]
            pred = zone["trend"]
            if (not risks and home == serve and abs(zone["error"]) >= policy["large_deviation"] and pred
                    and direction*pred["delta"] <= 0):
                magnitude = policy["large_step"]
            proposed = automatic_setpoint(setting, direction*magnitude, configurations[room]["soft_limits"][mode])
            if proposed is not None and bounds[0] <= setting <= bounds[1]:
                candidates.append((4, rank, room, "temperature", proposed, "zone_strengthen"))
                reasons[room] = "bounded_zone_correction"
                continue
        reasons[room] = ("wait_output_after_command" if mode == room_need and can_strengthen and awaiting else
                         blocked.get(home,"unmet_conflicting_demand") if contest and owner is None and local_zone["recovery_active"] else
                         "wait_coordinated_exit" if (handoff_wait or opposite) and zone["recovery_active"] else
                         "unmet_conflicting_demand" if contest and any(zones[k]["direction"] == mode for k in demands) else
                         "wait_overdue_report" if overdue else
                         "observe_local_response" if not own_wait or not up_wait else "hold_effective_setting")
        row = dict(row, operation_since=max(live[room]["adapter"]["last_mode_change"], own["proxy_at"] if own else 0))
        maintain_setting(now, room, mode, setting, local_zone, local, row,
                         any(output[other] and other != room and home in units[other]["influences"] for other in output), policy,
                         topology["learning_versions"][room])
    scheduled = {scopes[item[2]]["zone"] for item in candidates if item[-1] in {"zone_strengthen","energy_start"}}
    trace["unmet"] = {key: ("handoff_pending" if handoff and key == owner else zones[key]["reason"])
                      for key in demands if key not in scheduled}
    trace["need"] = need
    trace["normal_need"] = need
    trace["gentle"] = {"state": "replaced_by_zone_tracking"}
    state["house_lead"] = min(candidates)[2] if candidates else next((r for r in sorted(output) if output[r]), None)
    return need, reasons, candidates
