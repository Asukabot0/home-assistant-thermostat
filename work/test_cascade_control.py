"""Tests for the first-principles single-room cascade controller and safety kernel."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import test_p0_p1_dispatch as fixture
import cascade_control
from house_dispatch import final_gate
from topology import configure


pilot = fixture.pilot
THREE_ZONE_EXAMPLE = Path(pilot.__file__).with_name("topology.three-zone.example.json")


class CascadeControlTests(unittest.TestCase):
    def setUp(self):
        self.h = fixture.DispatchTests()
        self.addCleanup(self.h.doCleanups)
        self.h.setUp()
        self.rooms = {room: dict(cfg) for room, cfg in pilot.ROOMS.items()}
        self.rooms["study"]["temperature"] = "sensor.example_office_temperature"
        self.raw_topology = json.loads(THREE_ZONE_EXAMPLE.read_bytes())
        self.topology = configure(self.raw_topology, self.rooms)
        self.enterContext(patch.object(pilot, "ROOMS", self.rooms))
        self.enterContext(patch.object(pilot, "TOPOLOGY", self.topology))
        self.enterContext(patch.dict(pilot.POLICY, cascade_control=1))
        self.audit = self.enterContext(patch.object(pilot, "audit"))

    def set_opposite(self, enabled):
        raw = deepcopy(self.raw_topology)
        raw["opposite_operation"]["enabled"] = enabled
        self.topology = configure(raw, self.rooms)
        self.enterContext(patch.object(pilot, "TOPOLOGY", self.topology))

    def scene(self, bed=("off", 25, 24.0, 1), lounge=("off", 25, 24.0, 1), study=("off", 25, 24.0, 1)):
        self.h.whole_scene(bed, lounge, study)
        self.h.live["study"]["temperature_source"] = ["sensor.example_office_temperature", "test-epoch"]
        permit = json.loads(self.h.permit.read_bytes())
        for r, s in permit["rooms"].items():
            if s[0] == "off":
                permit["rooms"][r] = ["cool", 25, "auto"]
        self.h.permit.write_text(json.dumps(permit))
        self.h.park(*(r for r, state in self.h.live.items() if state["signature"][0] == "off"), previous="cool", ago=4000)

    def run_cycle(self, seconds=0, bed=None, lounge=None, study=None, *, powers=None, cache=(), low_s=600):
        self.h.now += seconds
        for room, degrees in (("bedroom", bed), ("living", lounge), ("study", study)):
            if degrees is not None:
                self.h.live[room]["temperature"] = degrees
            if powers and room in powers:
                self.h.live[room]["adapter"]["power"] = powers[room]
            self.h.observe(room, new_report=room not in cache)
            with self.h.db:
                self.h.db.execute(
                    "UPDATE decisions SET value=json_set(value,'$.power_evidence.bands.low.seconds',?) WHERE room=?",
                    (low_s, room),
                )
        return self.h.snapshot()

    def trace(self):
        return next(
            x.kwargs["assessment"]
            for x in reversed(self.audit.call_args_list)
            if x.args == ("cycle",) and "assessment" in x.kwargs
        )

    def status(self, room):
        return next(
            x.kwargs for x in reversed(self.audit.call_args_list)
            if x.args == ("cycle",) and "rooms" in x.kwargs
        )["rooms"][room]["status"]

    def commands(self, state):
        return [(a["room"], a["purpose"], a["value"]) for a in state["commands"]]

    def test_lounge_and_study_run_independently_without_mutual_off(self):
        self.scene(bed=("off", 25, 24.0, 1), lounge=("off", 25, 24.5, 1), study=("cool", 25, 24.0, 140))
        self.run_cycle(bed=24.0, lounge=24.5, study=24.0, powers={"study": 140})
        self.run_cycle(360, bed=24.0, lounge=24.5, study=24.0, powers={"study": 140})
        self.run_cycle(360, bed=24.0, lounge=24.5, study=24.0, powers={"study": 140})
        state = self.run_cycle(300, bed=24.0, lounge=24.6, study=24.0, powers={"study": 140})
        # Lounge starts cooling with gentle 25C initial; study keeps cruising and is never shut off!
        self.assertEqual(self.commands(state), [("living", "energy_start", "cool"), ("living", "reversal_initial", 25)])
        self.assertEqual(self.status("study"), "cascade_cruise_hold")
        self.assertEqual(self.trace()["equipment"]["study"]["served_zone"], "office")

    def test_fast_ignition_when_fan_only_replaces_15m_wait(self):
        self.scene(bed=("off", 25, 24.0, 1), lounge=("off", 25, 24.0, 1), study=("cool", 26, 24.6, 19))
        self.run_cycle(bed=24.0, lounge=24.0, study=24.6, powers={"study": 19})
        self.run_cycle(360, bed=24.0, lounge=24.0, study=24.7, powers={"study": 19})
        # Never turns off via idle_off while room is already warm (+0.7 C), even if fan-only > 3600 s.
        self.assertEqual(self.h.calls, [])
        # Second post-init report at >= 0.5 C spanning >= 300 s qualifies -> immediately steps 26 -> 25!
        state = self.run_cycle(360, bed=24.0, lounge=24.0, study=24.8, powers={"study": 19})
        self.assertEqual(self.commands(state), [("study", "cascade_ignite", 25)])
        # Still 19W fan-only after 250s -> steps 25 -> 24 without waiting 900s!
        state = self.run_cycle(250, bed=24.0, lounge=24.0, study=24.8, powers={"study": 19}, cache=("bedroom", "living", "study"))
        self.assertEqual(self.commands(state)[-1], ("study", "cascade_ignite", 24))
        # Compressor spins up to 150W and cools into cruise band -> smooth cruise hold with zero further commands.
        state = self.run_cycle(360, bed=24.0, lounge=24.0, study=24.5, powers={"study": 150})
        state = self.run_cycle(360, bed=24.0, lounge=24.0, study=24.35, powers={"study": 150})
        self.assertEqual(len(state["commands"]), 2)
        self.assertEqual(self.status("study"), "cascade_cruise_hold")

    def test_high_power_modulates_into_cruise_within_three_minutes(self):
        self.scene(bed=("off", 25, 24.0, 1), lounge=("cool", 25, 24.4, 780), study=("off", 25, 24.0, 1))
        # First reading at 780 W starts the high-power persistence timer and does not modulate immediately.
        state = self.run_cycle(bed=24.0, lounge=24.4, study=24.0, powers={"living": 780})
        self.assertEqual(state["commands"], [])
        self.assertEqual(self.status("living"), "observe_local_response")
        # Sustained > 260 W for >= 180 s -> steps 25 -> 26 promptly.
        state = self.run_cycle(200, bed=24.0, lounge=24.4, study=24.0, powers={"living": 780})
        self.assertEqual(self.commands(state), [("living", "cascade_modulate", 26)])
        # Once settled to 97 W low-frequency cruise, holds steady.
        state = self.run_cycle(200, bed=24.0, lounge=24.2, study=24.0, powers={"living": 97})
        self.assertEqual(len(state["commands"]), 1)
        self.assertEqual(self.status("living"), "cascade_cruise_hold")

    def test_mid_run_brief_high_power_spike_does_not_modulate(self):
        self.scene(bed=("off", 25, 24.0, 1), lounge=("cool", 25, 24.4, 140), study=("off", 25, 24.0, 1))
        self.h.live["living"]["adapter"]["last_mode_change"] = self.h.now - 3600
        # Steady cruise at 140 W.
        self.run_cycle(bed=24.0, lounge=24.4, study=24.0, powers={"living": 140})
        # Power jumps 140 W -> 780 W: first reading must NOT modulate immediately!
        state = self.run_cycle(60, bed=24.0, lounge=24.4, study=24.0, powers={"living": 780})
        self.assertEqual(state["commands"], [])
        self.assertEqual(self.status("living"), "observe_local_response")
        # Still 780 W at +120 s (< 180 s) -> still waits.
        state = self.run_cycle(120, bed=24.0, lounge=24.4, study=24.0, powers={"living": 780})
        self.assertEqual(state["commands"], [])
        # Brief spike ends back at 140 W -> timer resets, zero modulation.
        state = self.run_cycle(60, bed=24.0, lounge=24.4, study=24.0, powers={"living": 140})
        self.assertEqual(state["commands"], [])
        self.assertEqual(self.status("living"), "cascade_cruise_hold")
        # Sustained 780 W starting fresh at next cycle -> waits full 180 s before modulating.
        self.run_cycle(60, bed=24.0, lounge=24.4, study=24.0, powers={"living": 780})
        state = self.run_cycle(120, bed=24.0, lounge=24.4, study=24.0, powers={"living": 780})
        self.assertEqual(state["commands"], [])
        state = self.run_cycle(60, bed=24.0, lounge=24.4, study=24.0, powers={"living": 780})
        self.assertEqual(self.commands(state), [("living", "cascade_modulate", 26)])

    def test_mid_run_heating_defrost_power_dip_does_not_ignite(self):
        self.scene(bed=("heat", 22, 23.4, 250), lounge=("off", 25, 24.0, 1), study=("off", 25, 24.0, 1))
        self.h.live["bedroom"]["adapter"]["last_mode_change"] = self.h.now - 3600
        # Establish qualified heat demand while running steadily at 250 W (> boost_min 240 W).
        self.run_cycle(bed=23.4, lounge=24.0, study=24.0, powers={"bedroom": 250})
        self.run_cycle(60, bed=23.4, lounge=24.0, study=24.0, powers={"bedroom": 250})
        self.run_cycle(360, bed=23.4, lounge=24.0, study=24.0, powers={"bedroom": 250})
        self.assertEqual(self.h.calls, [])
        # Defrost dip: power drops 250 W -> 30 W. First low-power reading MUST NOT ignite!
        state = self.run_cycle(60, bed=23.4, lounge=24.0, study=24.0, powers={"bedroom": 30})
        self.assertEqual(state["commands"], [])
        self.assertEqual(self.status("bedroom"), "wait_output_after_command")
        # Still 30 W after 360 s (< 480 s heat ignite wait) -> still waits!
        state = self.run_cycle(360, bed=23.4, lounge=24.0, study=24.0, powers={"bedroom": 30})
        self.assertEqual(state["commands"], [])
        # Defrost finishes, power returns to 250 W -> fan timer clears, zero ignite sent!
        state = self.run_cycle(60, bed=23.4, lounge=24.0, study=24.0, powers={"bedroom": 250})
        self.assertEqual(state["commands"], [])
        # A genuine sustained drop to 30 W for >= 480 s triggers cascade_ignite 22 -> 23.
        self.run_cycle(60, bed=23.4, lounge=24.0, study=24.0, powers={"bedroom": 30})
        state = self.run_cycle(420, bed=23.4, lounge=24.0, study=24.0, powers={"bedroom": 30})
        self.assertEqual(state["commands"], [])
        state = self.run_cycle(60, bed=23.4, lounge=24.0, study=24.0, powers={"bedroom": 30})
        self.assertEqual(self.commands(state), [("bedroom", "cascade_ignite", 23)])

    def test_integer_gap_lock_prevents_setpoint_oscillation(self):
        self.scene(bed=("off", 25, 24.0, 1), lounge=("cool", 25, 24.35, 520), study=("off", 25, 24.0, 1))
        # Modulate 25 -> 26 from 520 W.
        self.run_cycle(bed=24.0, lounge=24.35, study=24.0, powers={"living": 520})
        state = self.run_cycle(200, bed=24.0, lounge=24.35, study=24.0, powers={"living": 520})
        self.assertEqual(self.commands(state), [("living", "cascade_modulate", 26)])
        # Power drops directly into 18 W fan-only within 60 s -> gap_lock activates.
        self.run_cycle(60, bed=24.0, lounge=24.35, study=24.0, powers={"living": 18})
        # Qualify mild warm excursion (+0.35 C < ideal_band 0.5 C) while still inside 900 s gap lock -> holds!
        self.run_cycle(360, bed=24.0, lounge=24.35, study=24.0, powers={"living": 18})
        state = self.run_cycle(300, bed=24.0, lounge=24.35, study=24.0, powers={"living": 18})
        self.assertEqual(len(state["commands"]), 1)
        self.assertEqual(self.status("living"), "cascade_gap_hold")
        # If room rises to >= ideal_band (24.6 C), lock yields and ignites 26 -> 25.
        state = self.run_cycle(100, bed=24.0, lounge=24.6, study=24.0, powers={"living": 18})
        self.assertEqual(self.commands(state)[-1], ("living", "cascade_ignite", 25))

    def test_gentle_idle_ease_and_fan_only_idle_shutdown(self):
        self.scene(bed=("off", 25, 24.0, 1), lounge=("off", 25, 24.0, 1), study=("cool", 24, 23.65, 130))
        # Study crossed past -0.3 C at 24 C -> gentle 1-degree ease to 25 C (not slamming straight to 26 C).
        state = self.run_cycle(200, bed=24.0, lounge=24.0, study=23.65, powers={"study": 130})
        self.assertEqual(self.commands(state), [("study", "cascade_idle_ease", 25)])
        # Compressor drops to 19 W fan-only (> reversal_low_cutoff 15 W) and stays idle for > 3600 s.
        self.run_cycle(60, bed=24.0, lounge=24.0, study=23.9, powers={"study": 19})
        self.run_cycle(1800, bed=24.0, lounge=24.0, study=24.0, powers={"study": 19})
        state = self.run_cycle(1900, bed=24.0, lounge=24.0, study=24.0, powers={"study": 19})
        self.assertEqual(self.commands(state)[-1], ("study", "energy_off", "off"))
        self.assertEqual(self.status("study"), "cascade_idle_off")

    def test_hard_overshoot_eases_within_min_run_then_stops(self):
        self.scene(bed=("off", 25, 24.0, 1), lounge=("cool", 24, 23.4, 420), study=("off", 25, 24.0, 1))
        self.h.live["living"]["adapter"]["last_mode_change"] = self.h.now - 300
        # Within min_run_seconds (900 s) -> eases to weakest (26 C).
        state = self.run_cycle(60, bed=24.0, lounge=23.4, study=24.0, powers={"living": 420})
        self.assertEqual(self.commands(state), [("living", "min_run_easing", 26)])
        # Once min_run passes and still past ideal_band -> stops.
        state = self.run_cycle(650, bed=24.0, lounge=23.4, study=24.0, powers={"living": 80})
        self.assertEqual(self.commands(state)[-1], ("living", "energy_off", "off"))
        self.assertEqual(self.status("living"), "cascade_overrun_off")

    def test_heat_mode_uses_longer_ignite_wait_against_defrost_dips(self):
        self.scene(bed=("heat", 22, 23.4, 30), lounge=("off", 25, 24.0, 1), study=("off", 25, 24.0, 1))
        self.h.live["bedroom"]["adapter"]["last_mode_change"] = self.h.now
        self.run_cycle(bed=23.4, lounge=24.0, study=24.0, powers={"bedroom": 30})
        self.run_cycle(60, bed=23.4, lounge=24.0, study=24.0, powers={"bedroom": 30})
        # At 400 s: qualified (>=0.5 C with 2 post-init reports spanning 340 s), > 240 s cool wait, < 480 s heat wait -> still waits!
        state = self.run_cycle(340, bed=23.4, lounge=24.0, study=24.0, powers={"bedroom": 30})
        self.assertEqual(state["commands"], [])
        self.assertEqual(self.status("bedroom"), "wait_output_after_command")
        # Past 480 s of continuous low power after last_mode_change -> ignites 22 -> 23.
        state = self.run_cycle(180, bed=23.4, lounge=24.0, study=24.0, powers={"bedroom": 30})
        self.assertEqual(self.commands(state), [("bedroom", "cascade_ignite", 23)])

    def test_boost_strengthens_low_power_only_after_new_temperature_report(self):
        self.scene(bed=("off", 25, 24.0, 1), lounge=("off", 25, 24.0, 1), study=("cool", 24, 24.8, 130))
        self.run_cycle(bed=24.0, lounge=24.0, study=24.8, powers={"study": 130})
        self.run_cycle(60, bed=24.0, lounge=24.0, study=24.8, powers={"study": 130})
        # Qualifies at >= 0.5 C with 2 post-init reports spanning >= 300 s, power 130 W < 240 W boost_min -> sends cascade_boost.
        state = self.run_cycle(450, bed=24.0, lounge=24.0, study=24.8, powers={"study": 130})
        self.assertEqual(self.commands(state), [("study", "cascade_boost", 23)])
        # Wait 500 s WITHOUT a new study report -> does NOT stack another boost.
        state = self.run_cycle(500, bed=24.0, lounge=24.0, study=24.8, powers={"study": 130}, cache=("study",))
        self.assertEqual(len(state["commands"]), 1)
        # New report shows study IS improving (-0.3 C) -> holds without stacking!
        state = self.run_cycle(100, bed=24.0, lounge=24.0, study=24.5, powers={"study": 130})
        self.assertEqual(len(state["commands"]), 1)

    def test_opposite_mode_respects_coupling_and_opposite_operation_flag(self):
        # 1) opposite_operation=False -> bedroom heat forces uncoupled study cool to exit via cascade_handoff_off first,
        # and bedroom must wait for verified low-power shutdown + post-stop temperature reports before starting.
        self.set_opposite(False)
        self.scene(bed=("off", 24, 23.1, 1), lounge=("off", 25, 24.0, 1), study=("cool", 25, 24.0, 140))
        self.h.park("bedroom", previous="heat", ago=4000)
        self.run_cycle(bed=23.1, lounge=24.0, study=24.0, powers={"study": 140})
        self.run_cycle(60, bed=23.1, lounge=24.0, study=24.0, powers={"study": 140})
        state = self.run_cycle(360, bed=23.1, lounge=24.0, study=24.0, powers={"study": 140})
        self.assertEqual(self.commands(state), [("study", "cascade_handoff_off", "off")])
        # The off echo is not proof: the compressor is still drawing 140 W.
        state = self.run_cycle(20, bed=23.1, lounge=24.0, study=24.0, powers={"study": 140}, low_s=0)
        self.assertNotIn("study", state["parked"])
        self.assertEqual(state["commands"][0]["status"], "accepted")
        self.assertEqual(len(state["commands"]), 1)
        # Once study drops to low power for lower_output_observe_seconds (180 s) AND both report post-stop -> bedroom starts!
        self.run_cycle(100, bed=23.1, lounge=24.0, study=24.0, powers={"study": 1}, low_s=100)
        state = self.run_cycle(120, bed=23.1, lounge=24.0, study=24.0, powers={"study": 1}, low_s=220)
        self.assertEqual(self.commands(state)[-1], ("bedroom", "energy_start", "heat"))

        # 2) opposite_operation=True -> uncoupled bedroom heat starts while study keeps cooling!
        self.h.journal.unlink(missing_ok=True)
        self.h.calls.clear()
        self.h.now = fixture.NOW
        self.set_opposite(True)
        self.scene(bed=("off", 24, 23.1, 1), lounge=("off", 25, 24.0, 1), study=("cool", 25, 24.0, 140))
        self.h.park("bedroom", previous="heat", ago=4000)
        self.run_cycle(bed=23.1, lounge=24.0, study=24.0, powers={"study": 140})
        self.run_cycle(60, bed=23.1, lounge=24.0, study=24.0, powers={"study": 140})
        state = self.run_cycle(360, bed=23.1, lounge=24.0, study=24.0, powers={"study": 140})
        self.assertEqual(self.commands(state), [("bedroom", "energy_start", "heat")])
        self.assertEqual(self.status("study"), "cascade_cruise_hold")

    def test_coupled_peer_comfort_risk_vetoes_lounge_but_not_uncoupled_study(self):
        self.scene(bed=("off", 24, 23.2, 1), lounge=("cool", 24, 24.0, 140), study=("cool", 25, 24.0, 140))
        # Bedroom at 23.2 (-0.8 C) creates peer_comfort_risk for coupled lounge, NOT uncoupled study!
        state = self.run_cycle(200, bed=23.2, lounge=24.0, study=24.0, powers={"living": 140, "study": 140})
        self.assertEqual(self.commands(state), [("living", "cascade_peer_ease", 25)])
        self.assertEqual(self.status("study"), "cascade_cruise_hold")

    def test_start_failures_clear_on_delayed_compressor_power_and_expire_after_24h(self):
        self.scene(bed=("off", 25, 24.0, 1), lounge=("cool", 25, 24.5, 8), study=("off", 25, 24.0, 1))
        t_fail = self.h.now - 2000
        self.h.live["living"]["adapter"]["last_mode_change"] = t_fail + 900
        self.h.update_state(start_failures={
            "living": {"count": 2, "at": t_fail, "mode": "cool", "command_at": t_fail - 300,
                       "peak_watts": 1.0, "retry_at": t_fail + 900},
        })
        # Power rises 8 W -> 35 W (above old 30 W floor, still <= 45 W compressor threshold -> fan):
        # MUST NOT clear start_failures!
        state = self.run_cycle(60, bed=24.0, lounge=24.5, study=24.0, powers={"living": 35})
        self.assertIn("living", state["start_failures"])
        self.assertEqual(self.trace()["cascade"]["living"]["power_state"], "fan")
        # Power reaches 46 W (> 45 W compressor threshold) -> settle() clears start_failures.
        state = self.run_cycle(60, bed=24.0, lounge=24.5, study=24.0, powers={"living": 46})
        self.assertNotIn("living", state["start_failures"])

        # Per-room compressor_min_watts override (60 W) governs both delayed clearing and cascade power state.
        self.rooms["living"]["compressor_min_watts"] = 60
        t_fail2 = self.h.now - 2000
        self.h.live["living"]["adapter"]["last_mode_change"] = t_fail2 + 900
        self.h.update_state(start_failures={
            "living": {"count": 1, "at": t_fail2, "mode": "cool", "command_at": t_fail2 - 300,
                       "peak_watts": 1.0, "retry_at": t_fail2 + 900},
        })
        state = self.run_cycle(60, bed=24.0, lounge=24.5, study=24.0, powers={"living": 55})
        self.assertIn("living", state["start_failures"])
        self.assertEqual(self.trace()["cascade"]["living"]["power_state"], "fan")
        state = self.run_cycle(60, bed=24.0, lounge=24.5, study=24.0, powers={"living": 65})
        self.assertNotIn("living", state["start_failures"])

        # Initial start verification & failed-start detection also share the 60 W per-room compressor threshold:
        # reverting to off after a peak of 55 W (<= 60 W) is classified as start_unverified, not external_override.
        self.h.now += 60
        sent = self.h.now - 360
        self.h.update_state(
            baselines={**state["baselines"], "living": ["cool", 25, "auto"]},
            commands=[{
                "room": "living", "kind": "mode", "value": "cool", "before": ["off", 25, "auto"],
                "sent_at": sent, "proxy_at": sent, "status": "proxy_echo", "purpose": "energy_start",
                "expected": ["cool"], "peak_watts": 55.0, "followup": {}, "physical_verified": False,
            }],
        )
        self.h.live["living"]["signature"] = ("off", None, "auto", "auto", 24, "标准", False)
        self.h.live["living"]["adapter"].update(mode="off", setpoint=None, power=1, last_mode_change=self.h.now - 10)
        state = self.run_cycle(20, bed=24.0, lounge=24.0, study=24.0, powers={"living": 1})
        self.assertEqual(state["start_failures"]["living"]["count"], 1)
        self.assertNotIn("living", state.get("external_overrides", {}))

        # Expired entry older than 24 h is proactively removed in yielded().
        self.h.update_state(start_failures={
            "study": {"count": 1, "at": self.h.now - 90000, "mode": "cool", "command_at": self.h.now - 90300,
                      "peak_watts": 1.0, "retry_at": self.h.now - 89100},
        })
        state = self.run_cycle(60, bed=24.0, lounge=24.0, study=24.0, powers={"living": 120})
        self.assertNotIn("study", state["start_failures"])

    def test_final_gate_rejects_cascade_strengthening_into_overshoot_side(self):
        self.scene(bed=("off", 25, 24.0, 1), lounge=("cool", 25, 23.7, 19), study=("off", 25, 24.0, 1))
        self.run_cycle(bed=24.0, lounge=23.7, study=24.0, powers={"living": 19})
        trace = self.trace()
        # Even if a buggy caller tried to propose strengthening cool when measured (23.7) < target (24.0), final_gate blocks it.
        readings = {r: pilot.room_advice(r, self.h.live[r]["signature"][0], offsets=self.h.live[r]["offsets"],
                                         feedback=self.h.live[r], house_since=0) for r in self.rooms}
        state = json.loads(self.h.journal.read_text())
        blocked = final_gate(
            ("living", "temperature", 24, "cascade_ignite"), self.h.now, self.h.live, readings,
            set(self.rooms), state, self.rooms, policy=pilot.POLICY, topology=self.topology, trace=trace,
        )
        self.assertIsNotNone(blocked)

    def test_failed_command_from_study_does_not_block_living(self):
        self.scene(lounge=("cool", 25, 24.8, 19))
        self.h.update_state(
            holds={"study": "伴侣回报超时或与指令不一致，已暂停复发",
                   "obsolete": "发令结果未写入，已暂停复发"},
            commands=[{
                "room": "study", "kind": "mode", "value": "cool", "before": ["off", 25, "auto"],
                "sent_at": self.h.now - 100, "status": "unconfirmed", "purpose": "energy_start",
                "expected": ["cool"], "followup": {}, "physical_verified": False,
            }],
        )
        self.run_cycle(lounge=24.8)
        self.run_cycle(60, lounge=24.8)
        state = self.run_cycle(360, lounge=24.8)
        self.assertNotIn("lounge", self.trace()["uncertain_zones"])
        self.assertFalse(state["holds"])
        self.assertTrue(any(a["room"] == "living" for a in state["commands"]))

    def test_thermal_exit_retries_after_power_evidence_and_keeps_limit(self):
        self.scene(study=("cool", 25, 22.9, 100))
        self.run_cycle(study=22.9)
        self.h.auto_echo = False
        # First stop is accepted by HA but does not physically stop.
        state = self.run_cycle(30, study=22.9)
        self.assertEqual(self.commands(state), [("study", "energy_off", "off")])
        state = self.run_cycle(181, study=22.9)
        self.assertEqual(state["commands"][-1]["status"], "unconfirmed")
        self.assertFalse(state["holds"])
        self.assertEqual(len(state["commands"]), 1)
        state = self.run_cycle(60, study=22.9)
        self.assertEqual(self.commands(state)[-1], ("study", "relay_thermal_exit", "off"))
        self.assertEqual(state["commands"][-1]["relay_attempt"], 2)
        self.run_cycle(181, study=22.9)
        state = self.run_cycle(120, study=22.9)
        self.assertEqual(state["commands"][-1]["relay_attempt"], 3)
        self.run_cycle(181, study=22.9)
        state = self.run_cycle(480, study=22.9)
        self.assertEqual(len(state["commands"]), 3)
        self.assertEqual(self.status("study"), "本机重试已用尽，待核查设备")
        self.audit.assert_any_call("relay_retry_exhausted", room="study", thermal_exit=True)

    def test_pending_command_only_blocks_its_own_room(self):
        self.scene(lounge=("cool", 25, 24.8, 19), study=("cool", 25, 24.0, 100))
        self.run_cycle(lounge=24.8)
        self.run_cycle(60, lounge=24.8)
        self.h.update_state(commands=[{
            "room": "study", "kind": "temperature", "value": 24, "before": ["cool", 25, "auto"],
            "sent_at": self.h.now+350, "status": "accepted", "purpose": "cascade_ignite",
            "expected": ["cool", 24, "auto"], "followup": {}, "physical_verified": False,
        }])
        state = self.run_cycle(360, lounge=24.8)
        self.assertEqual(self.trace()["pending_rooms"], ["study"])
        self.assertTrue(any(a["room"] == "living" for a in state["commands"]))

    def test_optimistic_off_echo_keeps_retry_and_late_power_finishes(self):
        self.scene(study=("cool", 25, 22.9, 100))
        state = self.run_cycle(study=22.9)
        self.assertEqual(self.commands(state), [("study", "energy_off", "off")])
        state = self.run_cycle(20, study=22.9, powers={"study": 100})
        self.assertEqual(state["commands"][-1]["status"], "accepted")
        self.assertNotIn("study", state["parked"])
        state = self.run_cycle(161, study=22.9, powers={"study": 100})
        self.assertEqual(state["commands"][-1]["status"], "unconfirmed")
        state = self.run_cycle(60, study=22.9, powers={"study": 100})
        self.assertEqual(self.commands(state)[-1], ("study", "relay_thermal_exit", "off"))
        state = self.run_cycle(60, study=22.9, powers={"study": 1})
        self.assertEqual(state["commands"][-1]["status"], "proxy_echo")
        self.assertTrue(state["commands"][-1]["physical_verified"])
        self.assertEqual(state["parked"]["study"]["mode"], "cool")
        self.assertNotIn("study", state["relay_faults"])

    def test_migration_does_not_start_manually_stopped_room(self):
        self.scene(study=("off", 25, 25.2, 1))
        self.h.update_state(manual_off={"study": True},
                            holds={"study": "伴侣回报超时或与指令不一致，已暂停复发"})
        self.run_cycle(study=25.2)
        self.run_cycle(60, study=25.2)
        state = self.run_cycle(360, study=25.2)
        self.assertEqual([a for a in state["commands"] if a["room"] == "study"], [])
        self.assertTrue(state["manual_off"]["study"])

    def test_quantized_zero_uses_only_meter_specific_stop_reference(self):
        from service import reversal_low_cutoff
        room = {"power": "meter", "verified_off_power": {"entity": "meter", "ceiling_w": 8}}
        self.assertEqual(reversal_low_cutoff(room, 0), 8)
        self.assertIsNone(reversal_low_cutoff(room, None))
        self.assertIsNone(reversal_low_cutoff(dict(room, power="other"), 0))


if __name__ == "__main__":
    unittest.main()
