"""Fuse a zone's primary and auxiliary temperature sensors with learned offsets.

Readings arrive already calibrated by each sensor's `offset_c`.
"""
from math import inf


FUSED = {"weighted", "estimated"}
FUSION_DEFAULTS = {"fusion_offset_min_pairs": 6, "fusion_hold_seconds": 7200, "fusion_failover_seconds": 3600,
                   "fusion_local_hold_seconds": 1800}
OFFSET_ALPHA = 0.1
OFFSET_STEP_LIMIT_C = 1.0
PAIR_SECONDS = 900
MAX_LOCAL_OFFSET_C = 3.0


def setting(policy, key):
    return policy.get(key, FUSION_DEFAULTS[key])


def auxiliaries(zone, topology, by_sensor):
    return sorted(key for key in zone.get("sensors", ())
                  if key in by_sensor and topology["sensors"][key]["role"] == "auxiliary")


def learn_offsets(zone, topology, by_sensor, memory):
    """Track each auxiliary sensor's offset from the primary using reports taken close together.

    A pair needs a newer report on both sides than the previous pair, so each
    report is paired at most once. Offsets are learned in every fusion mode so
    they are already established when an operator switches a zone to fusion.
    """
    sensors = topology["sensors"]
    primary = by_sensor[zone["primary"]]
    for key in auxiliaries(zone, topology, by_sensor):
        reading = by_sensor[key]
        definition = [topology["sources"][key], sensors[key].get("offset_c", 0),
                      topology["sources"][zone["primary"]], sensors[zone["primary"]].get("offset_c", 0)]
        row = memory.get(key)
        if row is None or row.get("definition") != definition:
            row = memory[key] = {"definition": definition, "pairs": 0}
        if primary["quality"] != "fresh" or reading["quality"] != "fresh":
            continue
        difference = reading["value"]-primary["value"]
        # Track the most recent fresh difference so a short stale gap continues smoothly
        # even when diurnal drift moves the sensor away from the slower EMA offset.
        prev_anchor = row.get("anchor")
        if prev_anchor is not None:
            prev_diff = prev_anchor["aux"]-prev_anchor["primary"]
            bounded = prev_diff+max(-OFFSET_STEP_LIMIT_C, min(OFFSET_STEP_LIMIT_C, difference-prev_diff))
            local_diff = max(-MAX_LOCAL_OFFSET_C, min(MAX_LOCAL_OFFSET_C, bounded))
        else:
            local_diff = max(-MAX_LOCAL_OFFSET_C, min(MAX_LOCAL_OFFSET_C, difference))
        row["anchor"] = {"aux": round(primary["value"]+local_diff, 4), "primary": primary["value"],
                         "at": max(reading["at"], primary["at"])}
        stamps = [reading["at"], primary["at"]]
        previous = row.get("paired") or [-inf, -inf]
        if abs(stamps[0]-stamps[1]) > PAIR_SECONDS or stamps[0] <= previous[0] or stamps[1] <= previous[1]:
            continue
        if row["pairs"]:
            alpha = max(OFFSET_ALPHA, 1/(row["pairs"]+1))
            step = max(-OFFSET_STEP_LIMIT_C, min(OFFSET_STEP_LIMIT_C, difference-row["offset"]))
            row["offset"] = round(row["offset"]+alpha*step, 4)
        else:
            row["offset"] = round(difference, 4)
        row.update(pairs=row["pairs"]+1, paired=stamps, at=max(stamps))


def effective_offset(row, now, policy):
    """Hold the latest fresh difference during short stale gaps, blending toward EMA over longer outages."""
    ema = row["offset"]
    anchor = row.get("anchor")
    if anchor is None:
        return ema
    local_diff = max(-MAX_LOCAL_OFFSET_C, min(MAX_LOCAL_OFFSET_C, anchor["aux"]-anchor["primary"]))
    local_hold = setting(policy, "fusion_local_hold_seconds")
    total_hold = setting(policy, "fusion_hold_seconds")
    stale_age = max(0.0, now-anchor["at"])
    if stale_age <= local_hold or total_hold <= local_hold:
        return local_diff
    blend = min(1.0, (stale_age-local_hold)/(total_hold-local_hold))
    return local_diff+blend*(ema-local_diff)


def fuse(zone, topology, by_sensor, memory, now, policy):
    """Return the zone reading used for control and the per-sensor detail kept in the trace.

    `primary` keeps the primary reading and identity unchanged. `weighted` and
    `estimated` average the primary with auxiliary sensors. A stale auxiliary
    with an established offset is held at primary + offset, so a dropout neither
    moves the value nor changes the zone identity. `estimated` additionally
    dates the zone by the latest contributing report and, for a bounded time
    after the primary's last valid temperature, replaces it with calibrated
    auxiliaries.
    """
    fusion = zone.get("fusion", "primary")
    sensors = topology["sensors"]
    primary = by_sensor[zone["primary"]]
    if primary["value"] is not None and primary["quality"] != "unavailable" and primary["at"] is not None:
        # An unavailable report still carries a time; failover counts from the last real temperature.
        memory["primary_valid_at"] = primary["at"]
    learn_offsets(zone, topology, by_sensor, memory)
    keys = auxiliaries(zone, topology, by_sensor)
    detail = {"mode": fusion, "failover": False,
              "sensors": {key: {"offset": memory[key].get("offset"), "pairs": memory[key]["pairs"],
                                "at": memory[key].get("at")} for key in keys}} if keys else None
    if fusion not in FUSED:
        return primary, detail
    if primary["source"] is not None:
        memory["primary_source"] = primary["source"]
    ref = dict(primary, source=[memory.get("primary_source", primary["source"]), keys])
    if detail is None:
        return ref, detail
    minimum, hold = setting(policy, "fusion_offset_min_pairs"), setting(policy, "fusion_hold_seconds")

    def learned(key):
        row = memory[key]
        return row["pairs"] >= minimum and now-row.get("at", -inf) <= hold

    fresh = {key: by_sensor[key] for key in keys if by_sensor[key]["quality"] == "fresh"}
    if primary["quality"] == "fresh":
        anchor = primary["value"]
    else:
        usable = {key: reading for key, reading in fresh.items() if learned(key)}
        valid_at = memory.get("primary_valid_at")
        if (fusion != "estimated" or not usable or valid_at is None
                or now-valid_at > setting(policy, "fusion_failover_seconds")):
            return ref, detail
        weights = {key: sensors[key].get("weight", 1) for key in usable}
        anchor = sum(weights[key]*(usable[key]["value"]-memory[key]["offset"]) for key in usable)/sum(weights.values())
        ref.update(quality="fresh", at=max(reading["at"] for reading in usable.values()))
        detail["failover"] = True
    parts = [(anchor, 1.0)]
    for key in keys:
        weight = sensors[key].get("weight", 1)
        if key in fresh:
            parts.append((fresh[key]["value"], weight))
            detail["sensors"][key]["estimated"] = False
        elif learned(key):
            parts.append((anchor+effective_offset(memory[key], now, policy), weight))
            detail["sensors"][key]["estimated"] = True
    ref["value"] = sum(value*weight for value, weight in parts)/sum(weight for _, weight in parts)
    if fusion == "estimated" and primary["quality"] == "fresh" and fresh:
        ref["at"] = max([primary["at"], *(reading["at"] for reading in fresh.values())])
    return ref, detail
