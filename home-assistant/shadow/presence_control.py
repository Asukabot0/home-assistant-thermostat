"""Local occupancy admission and independent fan-mode power evidence."""
from math import isfinite

from model import numeric
from pilot_gate import current_power_evidence
from service import POWER_REPORT_GAP_SECONDS, compressor_cutoff
from topology import report_time

VACANT_SECONDS = 1800
MAX_POLL_GAP = 120
MAX_MOTION_REPORT_AGE = 7200


def presence(zone, topology, inputs, memory, now):
    readings = []
    for key in topology["zones"][zone].get("occupancy", ()):
        sensor = topology["sensors"][key]
        if not sensor.get("enabled", True):
            continue
        row = inputs.get(sensor["entity"], {})
        state = row.get("state")
        reliable = sensor.get("kind") in {"mmwave", "combined"}
        if not reliable:
            # A motion event is evidence of recent presence, not a latched state.
            try:
                reported = report_time(row, row.get("last_updated"))
            except (ValueError, TypeError, OverflowError):
                reported = None
            if reported is None or not isfinite(reported) or not 0 <= now-reported <= MAX_MOTION_REPORT_AGE:
                state = None
        # A successful HA read of a stateful detector stays valid until an
        # explicit transition or unavailability, even without repeated reports.
        readings.append((state, row.get("last_changed"), reliable))
    # Motion alone can establish presence, but cannot establish vacancy.
    capable = any(reliable for _, _, reliable in readings)
    if any(state == "on" for state, _, _ in readings):
        memory.clear()
        return "occupied"
    if not capable or not all(state == "off" and changed for state, changed, _ in readings):
        memory.clear()
        return "unknown"
    signature = [changed for _, changed, _ in readings]
    if (memory.get("signature") != signature or memory.get("seen") is None
            or not 0 <= now-memory["seen"] <= MAX_POLL_GAP):
        memory.update(signature=signature, since=now)
    memory["seen"] = now
    return "vacant" if now-memory["since"] >= VACANT_SECONDS else "unknown"


def fan_quiet(now, feedback, shadow, config, policy, duration, *, after):
    """Verify contiguous, independent fan-mode reports below the compressor threshold."""
    if not current_power_evidence(now, feedback, shadow):
        return False
    last = shadow["power_evidence"]["last_report"]
    watts = numeric(feedback["adapter"]["power"])
    limit = compressor_cutoff(config, policy)
    if watts is None or not 0 <= watts <= limit:
        return False
    end = last
    points = sorted(shadow.get("live_power_reports") or shadow.get("ledger_reports") or (), reverse=True)
    if not points or points[0][0] != last:
        return False
    for stamp, value in points:
        if stamp < after or end-stamp > POWER_REPORT_GAP_SECONDS or value is None or not 0 <= value <= limit:
            break
        if last-stamp >= duration:
            return True
        end = stamp
    return False
