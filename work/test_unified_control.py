"""Exercise the configured controller and real journal with sparse HA feedback."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import test_p0_p1_dispatch as fixture
from live_evidence import attach
from service import power_evidence
from steady_learning import record_episode
from topology import configure, extra_inputs
from zone_control import observations, offset_estimate, strengthened_last, trend


pilot=fixture.pilot
EXAMPLE=Path(pilot.__file__).with_name("topology.example.json")


def learned_offset(topology, room, mode, run, idle):
    zone=topology["actuators"][room]["zone"]
    entry={"definition":topology["zone_versions"][zone],"run":{f"{x:.1f}":w for x,w in run.items()},
           "idle":{f"{x:.1f}":w for x,w in idle.items()},"at":fixture.NOW}
    entry.update(offset_estimate(entry,mode))
    return {room:{"modes":{mode:entry}}}


class UnifiedCycleTests(unittest.TestCase):
    def setUp(self):
        self.h=fixture.DispatchTests()
        self.addCleanup(self.h.doCleanups)
        self.h.setUp()
        self.topology=configure(json.loads(EXAMPLE.read_bytes()),pilot.ROOMS)
        self.enterContext(patch.object(pilot,"TOPOLOGY",self.topology))
        self.enterContext(patch.dict(pilot.POLICY,cascade_control=0))
        self.audit=self.enterContext(patch.object(pilot,"audit"))

    def scene(self, bed=("heat",22,23.4,8), lounge=("off",25,24.0,8), study=("off",25,24.0,8)):
        self.h.whole_scene(bed,lounge,study)
        permit=json.loads(self.h.permit.read_bytes())
        for r,s in permit["rooms"].items():
            if s[0]=="off":
                permit["rooms"][r]=["cool",25,"auto"]
        self.h.permit.write_text(json.dumps(permit))
        self.h.park(*(r for r, state in self.h.live.items() if state["signature"][0]=="off"),ago=800)

    def run_cycle(self, seconds=0, bed=None, lounge=None, *, cache=()):
        self.h.now+=seconds
        for room, degrees in (("bedroom",bed),("living",lounge),("study",lounge)):
            if degrees is not None:
                self.h.live[room]["temperature"]=degrees
            self.h.observe(room,new_report=room not in cache)
            with self.h.db:
                self.h.db.execute("""UPDATE decisions SET value=json_set(value,'$.power_evidence.bands.low.seconds',600)
                                 WHERE room=?""",(room,))
        return self.h.snapshot()

    def qualify(self, bed=None, lounge=None):
        self.run_cycle(bed=bed,lounge=lounge)
        self.run_cycle(600,bed=bed,lounge=lounge)
        self.run_cycle(600,bed=bed,lounge=lounge)
        return self.run_cycle(600,bed=bed,lounge=lounge)

    def trace(self):
        return next(x.kwargs["assessment"] for x in reversed(self.audit.call_args_list)
                    if x.args==("cycle",) and "assessment" in x.kwargs)

    def learned_response(self, room, mode, rate, samples=3):
        zone = self.topology["actuators"][room]["zone"]
        return {room: {mode: {"definition": self.topology["zone_versions"][zone], "rate": rate,
                              "samples": samples, "at": 0}}}

    def full_dwell(self):
        # These cases time feedback after a start, so the zone qualifies after the full dwell.
        self.enterContext(patch.dict(pilot.POLICY, predictive_dwell_seconds=pilot.POLICY["tracking_dwell_seconds"]))

    def test_one_sided_recovery_keeps_previously_effective_setting_near_target(self):
        self.full_dwell()
        self.scene()
        self.run_cycle(bed=23.4)
        self.run_cycle(600,bed=23.4)
        self.run_cycle(600,bed=23.1)
        state=self.run_cycle(600,bed=23.25,cache=("living","study"))
        self.assertEqual(len(self.h.calls),1)
        self.assertEqual(state["commands"][-1]["value"],23)
        self.run_cycle(20,cache=("bedroom","living","study"))
        self.run_cycle(620,cache=("bedroom",))  # Timers alone may not stack adjustments.
        self.assertEqual(len(self.h.calls),1)
        self.run_cycle(600,bed=23.9)
        self.run_cycle(600,bed=23.9)
        self.assertEqual(len(self.h.calls),1)
        self.assertEqual(self.trace()["zones"]["sleep"]["intent"],"maintain")

    def learned_intervals(self, zone, typical):
        return {"report_interval": {zone: {"definition": self.topology["zone_versions"][zone], "last": None,
                                           "intervals": [typical]*6, "typical": typical, "slow": typical}}}

    def restart(self, typical=None):
        self.h.journal.unlink(missing_ok=True)
        self.h.calls.clear()
        self.h.now = fixture.NOW
        self.scene()
        if typical:
            self.h.update_state(closed_loop=self.learned_intervals("sleep", typical))

    def test_strengthening_waits_for_a_report_half_an_interval_after_the_last_command(self):
        self.full_dwell()
        for typical, stacked in ((None, 2), (600, 1)):
            with self.subTest(typical=typical):
                self.restart(typical)
                self.run_cycle(bed=23.4)
                self.run_cycle(600, bed=23.4)
                self.run_cycle(600, bed=23.1)
                self.assertEqual(self.run_cycle(600, bed=23.25, cache=("living", "study"))["commands"][-1]["value"], 23)
                self.h.live["bedroom"]["adapter"]["power"] = 400
                self.run_cycle(50, bed=23.2)

                self.run_cycle(600, cache=("bedroom",))

                # A sleep report 50 s after the command cannot show its effect.
                self.assertEqual(len(self.h.calls), stacked)
                if typical:
                    self.assertEqual(self.status(), "observe_local_response")
                    self.run_cycle(300, bed=23.2)
                    self.assertEqual(len(self.h.calls), 2)

    def test_overdue_zone_report_holds_strengthening(self):
        self.full_dwell()
        for typical, purposes in ((None, ["zone_strengthen"]), (200, [])):
            with self.subTest(typical=typical):
                self.restart(typical)
                self.run_cycle(bed=23.4)
                self.run_cycle(600, bed=23.4)
                self.run_cycle(600, bed=23.1)

                held = self.run_cycle(600, cache=("bedroom", "living", "study"))

                self.assertEqual([c["purpose"] for c in held["commands"]], purposes)
                self.assertEqual(self.trace()["zones"]["sleep"]["report_overdue"], bool(typical))
                if typical:
                    self.assertEqual(self.status(), "wait_overdue_report")

    def status(self, room="bedroom"):
        return next(x.kwargs for x in reversed(self.audit.call_args_list)
                    if x.args == ("cycle",) and "rooms" in x.kwargs)["rooms"][room]["status"]

    def test_confirmed_return_aborts_increase_and_light_to_heavy_keeps_duration(self):
        self.scene(bed=("heat",22,22.4,8))
        self.run_cycle(bed=22.4)
        self.run_cycle(600,bed=22.6)
        self.run_cycle(600,bed=22.9)
        self.run_cycle(600,bed=23.4)
        self.assertEqual(self.h.calls,[])
        outcome=self.trace()["zones"]["sleep"]
        self.assertEqual(outcome["reason"],"returning")
        self.assertGreaterEqual(outcome["duration"],1200)

    def test_dormant_cooling_exits_before_heating(self):
        self.scene(lounge=("cool",25,24,8),study=("off",25,24,8))
        stopped=self.qualify()
        self.assertEqual([(a[1].get("hvac_mode")) for a in self.h.calls],["off"])
        self.assertEqual(stopped["commands"][-1]["room"],"living")
        self.run_cycle(20)
        self.assertEqual(self.h.calls[-1][1].get("temperature"),23)

    def test_running_unit_without_power_does_not_hold_the_zone_assignment(self):
        for case, asked_ago, low_since in (("never_ran", 700, -60), ("never_ran", 1000, -60), ("ran_then_idle", 700, 200),
                                           ("just_started", 120, -60), ("within_feedback_wait", 400, -60),
                                           ("asked_long_ago", 1300, -60), ("asked_long_ago", 2000, -60),
                                           ("no_off_reference", 700, -60)):
            with self.subTest(case=case, asked_ago=asked_ago):
                self.h.journal.unlink(missing_ok=True)
                self.h.calls.clear()
                self.scene(bed=("off", 25, 24.0, 8), lounge=("cool", 24, 24.9, 8), study=("off", 24, 24.9, 8))
                living = self.h.live["living"]
                living["adapter"]["last_mode_change"] = self.h.now - 3000
                for seconds in (0, 600, 600):
                    self.run_cycle(seconds)
                self.assertEqual(self.h.calls, [])
                asked = self.h.now + 600 - asked_ago
                living["adapter"]["last_mode_change"] = asked
                self.h.update_state(commands=[{
                    "room": "living", "kind": "mode", "value": "cool", "before": ["off", None, "auto"],
                    "sent_at": asked, "proxy_at": asked, "purpose": "energy_start", "status": "proxy_echo",
                    "followup": {}, "control": {"zone": "lounge", "definition": "fixture"}}])
                if case == "ran_then_idle":
                    journal = json.loads(self.h.journal.read_text())
                    journal["closed_loop"].setdefault("coast", {})["living"] = {
                        "modes": {}, "run": ["cool", asked + 60, asked + low_since - 60]}
                    self.h.journal.write_text(json.dumps(journal))
                self.h.now += 600
                for room in self.h.live:
                    self.h.observe(room)
                with self.h.db:
                    self.h.db.execute("""UPDATE decisions SET value=json_set(value,'$.power_evidence.bands.low.since',?)
                                         WHERE room='living'""", (asked + low_since,))
                    if case == "no_off_reference":
                        self.h.db.execute("""UPDATE decisions SET value=json_set(value,'$.reversal_low_cutoff',json('null'))
                                             WHERE room='living'""")
                updated = self.h.snapshot()
                commands = [(a["room"], a["purpose"], a["value"]) for a in updated["commands"][1:]]
                last = next(x.kwargs for x in reversed(self.audit.call_args_list) if x.args == ("cycle",) and "rooms" in x.kwargs)
                if case == "never_ran":
                    self.assertEqual(commands, [("study", "energy_start", "cool")])
                    self.assertEqual(last["rooms"]["study"]["status"], "start_beside_unpowered_unit")
                elif case == "just_started":
                    self.assertEqual(commands, [])
                    self.assertEqual(last["rooms"]["study"]["status"], "maintain_existing_zone_assignment")
                elif case == "within_feedback_wait":
                    self.assertEqual(commands, [])
                    self.assertEqual(last["rooms"]["study"]["status"], "wait_opposite_or_observation")
                elif case == "no_off_reference":
                    # The unit itself never drew running power, so it gets output_wait_seconds before more is asked.
                    self.assertEqual(commands, [])
                    self.assertEqual(last["rooms"]["living"]["status"], "wait_output_after_command")
                else:
                    self.assertEqual(commands, [("living", "zone_strengthen", 23)])

    def test_paused_unit_keeps_peer_constraint_and_blocks_auxiliary_strengthening(self):
        self.scene(bed=("heat",25,23.4,10),lounge=("heat",22,24.9,8),study=("heat",22,24.9,8))
        self.h.update_state(manual_holds={"living":"fixture"})
        self.qualify()
        trace=self.trace()
        self.assertEqual(trace["zones"]["lounge"]["measured"],24.9)
        self.assertNotIn("study",trace["feasible"].get("sleep",[]))
        self.assertFalse(any(a[1].get("temperature",0)>22 for a in self.h.calls))
        self.assertEqual(trace["zones"]["sleep"]["intent"],"limited")

    def test_auxiliary_strengthening_preserves_home_tracking_boundary(self):
        for mode, bedroom_temperature, living_temperature in (
            ("cool", 22.7, 24.4), ("heat", 23.3, 23.6)
        ):
            with self.subTest(mode=mode):
                self.h.journal.unlink(missing_ok=True)
                self.h.calls.clear()
                self.scene(bed=(mode, 23, bedroom_temperature, 402),
                           lounge=("off", 24, living_temperature, 8),
                           study=("off", 24, living_temperature, 8))
                bedroom = self.h.live["bedroom"]
                signature = bedroom["signature"]
                bedroom["signature"] = (*signature[:4], 23, *signature[5:])
                self.h.update_state(manual_holds={"living": "fixture", "study": "fixture"})

                self.qualify()

                trace = self.trace()
                self.assertTrue(trace["zones"]["lounge"]["qualified"])
                self.assertEqual(trace["zones"]["lounge"]["direction"], mode)
                self.assertNotIn("bedroom", trace["feasible"]["lounge"])
                self.assertEqual(self.h.calls, [])

    def test_auxiliary_start_requires_home_recovery(self):
        self.scene(bed=("off", 25, 24.0, 8), lounge=("off", 24, 24.6, 8), study=("off", 24, 24.6, 8))
        self.h.update_state(manual_holds={"living": "fixture", "study": "fixture"})

        self.qualify()

        trace = self.trace()
        self.assertEqual(trace["zones"]["sleep"]["intent"], "maintain")
        self.assertTrue(trace["zones"]["lounge"]["qualified"])
        self.assertNotIn("bedroom", trace["feasible"]["lounge"])
        self.assertEqual(self.h.calls, [])

    def test_legacy_external_holds_release_local_units_for_their_own_zone(self):
        self.scene(bed=("off", 25, 24.0, 8), lounge=("off", 24, 24.6, 8), study=("off", 24, 24.6, 8))
        self.h.update_state(manual_holds={"living": pilot.LEGACY_EXTERNAL_HOLD, "study": pilot.LEGACY_EXTERNAL_HOLD})

        started = self.qualify()

        self.assertEqual(started["manual_holds"], {})
        self.assertEqual(len(self.h.calls), 1)
        command = started["commands"][-1]
        self.assertIn(command["room"], {"living", "study"})
        self.assertEqual((command["purpose"], command["value"], command["control"]["zone"]),
                         ("energy_start", "cool", "lounge"))

    def test_auxiliary_initial_uses_home_target_and_requires_continuing_recovery(self):
        for measured, initial in ((23.4, 24), (22.7, None)):
            with self.subTest(measured=measured):
                self.h.journal.unlink(missing_ok=True)
                self.h.calls.clear()
                self.scene(bed=("off", 25, 23.4, 8), lounge=("off", 24, 24.6, 8),
                           study=("off", 24, 24.6, 8))
                bedroom = self.h.live["bedroom"]
                signature = bedroom["signature"]
                bedroom["signature"] = (*signature[:4], 23, *signature[5:])
                self.h.update_state(manual_holds={"living": "fixture", "study": "fixture"},
                                    closed_loop={"home_response": self.learned_response("bedroom", "cool", 0.1)})

                started = self.qualify()
                self.assertEqual([(a["room"], a["value"], a["purpose"]) for a in started["commands"]],
                                 [("bedroom", "cool", "energy_start")])
                self.assertEqual(started["commands"][0]["control"]["zone"], "lounge")

                guarded = self.run_cycle(60, bed=measured)

                self.assertEqual(guarded["commands"][0]["status"], "proxy_echo")
                if initial is None:
                    self.assertEqual(self.trace()["invalidated_initial"], ["bedroom"])
                    self.assertNotIn("bedroom", guarded["transitions"])
                    self.assertEqual(len(self.h.calls), 1)
                else:
                    self.assertEqual((guarded["commands"][-1]["purpose"], guarded["commands"][-1]["value"]),
                                     ("reversal_initial", initial))

    def test_auxiliary_initial_is_weaker_than_the_learned_resting_setting(self):
        self.scene(bed=("off", 25, 23.4, 8), lounge=("off", 24, 24.6, 8), study=("off", 24, 24.6, 8))
        bedroom = self.h.live["bedroom"]
        signature = bedroom["signature"]
        bedroom["signature"] = (*signature[:4], 23, *signature[5:])
        self.h.update_state(manual_holds={"living": "fixture", "study": "fixture"}, closed_loop={
            "home_response": self.learned_response("bedroom", "cool", 0.1),
            "setpoint_offset": learned_offset(self.topology, "bedroom", "cool", {0.5: 10}, {1.5: 10})})

        started = self.qualify()
        self.assertEqual([(a["room"], a["value"], a["purpose"]) for a in started["commands"]],
                         [("bedroom", "cool", "energy_start")])
        initialized = self.run_cycle(60, bed=23.4)

        # Resting at 23 + 1.0℃, then one step weaker.
        self.assertEqual((initialized["commands"][-1]["purpose"], initialized["commands"][-1]["value"]),
                         ("reversal_initial", 25))

    def test_reduction_goes_to_the_learned_resting_setting(self):
        self.scene(bed=("cool", 23, 24.6, 538))
        self.h.update_state(closed_loop={"setpoint_offset": learned_offset(self.topology, "bedroom", "cool", {1.5: 10}, {2.5: 10})})
        self.run_cycle()
        self.h.update_state(commands=[{
            "room": "bedroom", "kind": "temperature", "value": 23, "before": ["cool", 24, "auto"],
            "sent_at": self.h.now+30, "proxy_at": self.h.now+30, "purpose": "zone_strengthen",
            "status": "proxy_echo", "followup": {}, "control": {"zone": "sleep", "definition": "fixture"}}])

        eased = self.run_cycle(630, bed=24.1)

        # Without the learned offset this is one step, to 24.
        self.assertEqual((eased["commands"][-1]["purpose"], eased["commands"][-1]["value"]), ("zone_reduce", 26))

    def test_auxiliary_strengthening_waits_for_own_temperature_report(self):
        self.scene(bed=("cool", 24, 24.4, 402), lounge=("off", 24, 24.6, 8), study=("off", 24, 24.6, 8))
        self.h.update_state(manual_holds={"living": "fixture", "study": "fixture"})
        first = self.qualify()
        self.assertEqual(len(self.h.calls), 1)
        self.assertEqual((first["commands"][-1]["purpose"], first["commands"][-1]["control"]["zone"]),
                         ("zone_strengthen", "lounge"))

        self.run_cycle(620, cache=("bedroom",))

        self.assertTrue(self.trace()["zones"]["sleep"]["qualified"])
        self.assertEqual(len(self.h.calls), 1)

        updated = self.run_cycle(60)
        self.assertEqual(len(self.h.calls), 2)
        self.assertEqual((updated["commands"][-1]["purpose"], updated["commands"][-1]["value"]),
                         ("zone_strengthen", 22))

    def test_comfort_overrun_stops_with_fresh_pre_easing_report(self):
        for mode, setting, previous, measured in (("cool", 23, 22, 22.0), ("heat", 24, 25, 25.0)):
            with self.subTest(mode=mode):
                self.h.journal.unlink(missing_ok=True)
                self.h.calls.clear()
                self.scene(bed=(mode, setting, measured, 538))
                bedroom = self.h.live["bedroom"]
                target = 23 if mode == "cool" else 24
                signature = bedroom["signature"]
                bedroom["signature"] = (*signature[:4], target, *signature[5:])
                self.h.recent_adjustment("bedroom", previous, ago=5)
                report_at = bedroom["temperature_report_at"]

                sent = self.run_cycle(cache=("bedroom",))

                self.assertEqual(report_at, self.trace()["zones"]["sleep"]["at"])
                self.assertLess(report_at, sent["commands"][0]["proxy_at"])
                self.assertEqual(self.h.calls, [("services/climate/set_hvac_mode", {
                    "entity_id": pilot.ROOMS["bedroom"]["adapter"], "hvac_mode": "off"
                })])
                self.assertEqual((sent["commands"][-1]["purpose"], sent["commands"][-1]["status"]),
                                 ("energy_off", "accepted"))
                settled = self.run_cycle(20, cache=("bedroom",))
                self.assertEqual(settled["commands"][-1]["status"], "proxy_echo")
                self.assertEqual(len(self.h.calls), 1)

    def test_comfort_overrun_within_minimum_runtime_eases_then_stops_when_dormant(self):
        self.scene(bed=("cool", 24, 23.0, 538))
        bedroom = self.h.live["bedroom"]
        self.h.recent_adjustment("bedroom", 23, ago=5)
        bedroom["adapter"]["last_mode_change"] = self.h.now - 100
        self.h.observe("bedroom", new_report=False)

        eased = self.h.snapshot()

        self.assertEqual(self.h.calls, [("services/climate/set_temperature", {
            "entity_id": pilot.ROOMS["bedroom"]["adapter"], "temperature": 26})])
        self.assertEqual(eased["commands"][-1]["purpose"], "min_run_easing")
        self.assertEqual(self.trace()["rejections"], [])
        echoed = self.run_cycle(20, cache=("bedroom", "living", "study"))
        self.assertEqual(echoed["commands"][-1]["status"], "proxy_echo")
        self.assertEqual(len(self.h.calls), 1)

        bedroom["adapter"]["power"] = 8
        stopped = self.run_cycle(900, bed=23.2)

        self.assertEqual(self.h.calls[-1], ("services/climate/set_hvac_mode", {
            "entity_id": pilot.ROOMS["bedroom"]["adapter"], "hvac_mode": "off"}))
        self.assertEqual(stopped["commands"][-1]["purpose"], "energy_off")

    def test_assistance_without_owner_eases_instead_of_running_on(self):
        self.scene(bed=("cool", 23, 24.0, 402), lounge=("off", 24, 24.9, 8), study=("off", 24, 24.9, 8))
        self.h.update_state(manual_holds={"living": "fixture", "study": "fixture"}, commands=[{
            "room": "bedroom", "kind": "temperature", "value": 23, "before": ["cool", 24, "auto"],
            "sent_at": self.h.now-2500, "proxy_at": self.h.now-2500, "purpose": "zone_strengthen",
            "status": "proxy_echo", "followup": {}, "control": {"zone": "lounge"}}])

        eased = self.run_cycle()

        self.assertIsNone(self.trace()["owner"])
        self.assertEqual((eased["commands"][-1]["purpose"], eased["commands"][-1]["value"]), ("zone_reduce", 24))
        for _ in range(3):
            held = self.run_cycle(600)
        self.assertEqual(len(held["commands"]), 2)
        self.assertEqual(self.h.live["bedroom"]["adapter"]["mode"], "cool")

    def test_assistance_run_without_owner_stops_after_easing(self):
        self.scene(bed=("cool", 25, 24.0, 402), lounge=("off", 24, 24.9, 8), study=("off", 24, 24.9, 8))
        self.h.live["bedroom"]["adapter"]["last_mode_change"] = self.h.now-2500
        started = {"room": "bedroom", "kind": "mode", "value": "cool", "before": ["off", None, "auto"],
                   "sent_at": self.h.now-2500, "proxy_at": self.h.now-2500, "purpose": "energy_start",
                   "status": "proxy_echo", "followup": {}, "control": {"zone": "lounge"}}
        initial = dict(started, kind="temperature", value=25, before=["cool", 24, "auto"], purpose="reversal_initial",
                       sent_at=self.h.now-2480, proxy_at=self.h.now-2480)
        self.h.update_state(manual_holds={"living": "fixture", "study": "fixture"}, commands=[started, initial])

        stopped = self.run_cycle()

        self.assertIsNone(self.trace()["owner"])
        self.assertEqual((stopped["commands"][-1]["purpose"], stopped["commands"][-1]["value"]), ("energy_off", "off"))
        last = next(x.kwargs for x in reversed(self.audit.call_args_list) if x.args == ("cycle",) and "rooms" in x.kwargs)
        self.assertEqual(last["rooms"]["bedroom"]["status"], "exit_after_assistance_ended")

    def test_trend_after_strengthening_is_anchored_on_last_prior_report(self):
        points = [[0, 24.4], [600, 24.4], [1300, 23.9]]
        self.assertIsNone(trend(points, 700, 1310, pilot.POLICY))
        anchored = trend(points, 700, 1310, pilot.POLICY, anchored=True)
        self.assertEqual((anchored["from"], anchored["reports"]), (600, 2))
        self.assertLess(anchored["delta"], -0.4)

    def test_trend_anchor_yields_to_post_command_reports_and_needs_their_span(self):
        reports = [[0, 24.4], [600, 24.6], [900, 24.3], [1200, 23.7]]
        alone = trend(reports, 500, 1210, pilot.POLICY)
        self.assertEqual(trend(reports, 500, 1210, pilot.POLICY, anchored=True), alone)
        self.assertAlmostEqual(alone["delta"], -0.9)
        self.assertIsNone(trend([[0, 24.4], [600, 24.4], [760, 24.3]], 700, 770, pilot.POLICY, anchored=True))

    def test_start_followed_by_its_initial_setting_counts_as_strengthening(self):
        start = {"kind": "mode", "value": "cool", "purpose": "energy_start"}
        initial = {"kind": "temperature", "value": 25, "before": ["cool", 24, "auto"], "purpose": "reversal_initial"}
        reduce = {"kind": "temperature", "value": 25, "before": ["cool", 24, "auto"], "purpose": "zone_reduce"}
        self.assertTrue(strengthened_last([start, initial]))
        self.assertFalse(strengthened_last([start, reduce]))
        self.assertFalse(strengthened_last([initial]))

    def test_first_sparse_report_after_strengthening_can_ease_a_projected_overshoot(self):
        # Without the latest pair the first case would hold: the anchored response alone projects 0.3℃.
        for measured, response, expected, status in (
                (24.1, -0.5, ("zone_reduce", 24), "reduce_projected_or_neighbor_overrun"),
                (24.0, -0.6, ("hold_easing", 26), "ease_and_hold")):
            with self.subTest(measured=measured):
                self.h.journal.unlink(missing_ok=True)
                self.h.calls.clear()
                self.h.now = fixture.NOW
                self.scene(bed=("cool", 23, 24.6, 538))
                self.run_cycle()
                self.assertEqual(self.h.calls, [])
                self.h.update_state(commands=[{
                    "room": "bedroom", "kind": "temperature", "value": 23, "before": ["cool", 24, "auto"],
                    "sent_at": self.h.now+30, "proxy_at": self.h.now+30, "purpose": "zone_strengthen",
                    "status": "proxy_echo", "followup": {}, "control": {"zone": "sleep", "definition": "fixture"}}])

                eased = self.run_cycle(630, bed=measured)

                sleep = self.trace()["zones"]["sleep"]
                self.assertIsNone(sleep["trend"])
                self.assertAlmostEqual(sleep["response_trend"]["delta"], response, places=2)
                self.assertEqual((eased["commands"][-1]["purpose"], eased["commands"][-1]["value"]), expected)
                last = next(x.kwargs for x in reversed(self.audit.call_args_list) if x.args == ("cycle",) and "rooms" in x.kwargs)
                self.assertEqual(last["rooms"]["bedroom"]["status"], status)

    def test_projected_overrun_stops_output_with_ease_hold_switched_off(self):
        with patch.dict(pilot.POLICY, ease_hold=0):
            self.scene(bed=("cool", 23, 24.6, 538))
            self.run_cycle()
            self.h.update_state(commands=[{
                "room": "bedroom", "kind": "temperature", "value": 23, "before": ["cool", 24, "auto"],
                "sent_at": self.h.now+30, "proxy_at": self.h.now+30, "purpose": "zone_strengthen",
                "status": "proxy_echo", "followup": {}, "control": {"zone": "sleep", "definition": "fixture"}}])
            stopped = self.run_cycle(630, bed=24.0)
        self.assertEqual((stopped["commands"][-1]["purpose"], stopped["commands"][-1]["value"]), ("energy_off", "off"))
        self.assertEqual(self.status(), "exit_projected_overrun")

    def test_learned_coast_turns_a_projected_reduction_into_an_exit(self):
        # The 24.1℃ case above projects 0.38℃ past the target; a 0.2℃ coast takes it past the ideal band,
        # but only while the compressor runs. The run then eases to the weakest setting and holds.
        for coast, watts, expected, status in (
                (None, 538, ("zone_reduce", 24), "reduce_projected_or_neighbor_overrun"),
                (0.1, 538, ("hold_easing", 26), "ease_and_hold"),
                (0.1, 60, ("zone_reduce", 24), "reduce_projected_or_neighbor_overrun")):
            with self.subTest(coast=coast, watts=watts):
                self.h.journal.unlink(missing_ok=True)
                self.h.calls.clear()
                self.h.now = fixture.NOW
                self.scene(bed=("cool", 23, 24.6, watts))
                if coast:
                    self.h.update_state(closed_loop={"coast": {"bedroom": {"modes": {"cool": {
                        "definition": self.topology["zone_versions"]["sleep"], "coast": coast, "spread": coast,
                        "samples": 3, "at": 0}}}}})
                self.run_cycle()
                self.h.update_state(commands=[{
                    "room": "bedroom", "kind": "temperature", "value": 23, "before": ["cool", 24, "auto"],
                    "sent_at": self.h.now+30, "proxy_at": self.h.now+30, "purpose": "zone_strengthen",
                    "status": "proxy_echo", "followup": {}, "control": {"zone": "sleep", "definition": "fixture"}}])

                eased = self.run_cycle(630, bed=24.1)

                self.assertEqual((eased["commands"][-1]["purpose"], eased["commands"][-1]["value"]), expected)
                last = next(x.kwargs for x in reversed(self.audit.call_args_list) if x.args == ("cycle",) and "rooms" in x.kwargs)
                self.assertEqual(last["rooms"]["bedroom"]["status"], status)
                self.assertEqual(self.trace()["coast"], [] if coast is None else [
                    {"unit": "bedroom", "mode": "cool", "coast": coast, "spread": coast, "samples": 3, "at": 0}])

    def test_comfort_overrun_at_weakest_setting_still_respects_minimum_runtime(self):
        self.scene(bed=("cool", 26, 23.0, 538))
        self.h.recent_adjustment("bedroom", 25, ago=5)
        self.h.live["bedroom"]["adapter"]["last_mode_change"] = self.h.now - 100
        self.h.observe("bedroom", new_report=False)

        self.h.snapshot()

        self.assertEqual(self.h.calls, [])
        self.assertIn([["bedroom", "mode", "off", "energy_off"], "等待本机最短运行时间"], self.trace()["rejections"])

    def test_comfort_overrun_respects_current_observations(self):
        for case in ("stale_temperature", "before_mode_change", "stale_power"):
            with self.subTest(case=case):
                self.h.journal.unlink(missing_ok=True)
                self.h.calls.clear()
                self.scene(bed=("cool", 24, 23.0, 538))
                bedroom = self.h.live["bedroom"]
                self.h.recent_adjustment("bedroom", 23, ago=5)
                if case == "stale_temperature":
                    bedroom["temperature_report_at"] = self.h.now - 1201
                elif case == "before_mode_change":
                    bedroom["adapter"]["last_mode_change"] = self.h.now - 930
                    bedroom["temperature_report_at"] = self.h.now - 950
                self.h.observe("bedroom", new_report=False)
                if case == "stale_power":
                    bedroom["adapter"]["from_power_s"] = 121

                self.h.snapshot()

                self.assertEqual(self.h.calls, [])

    def test_start_inherited_setting_is_safe_and_target_change_keeps_confirmed_mode(self):
        self.scene(bed=("off",22,23.4,8))
        launched=self.qualify()
        self.assertEqual(launched["commands"][-1]["value"],"heat")
        self.h.live["bedroom"]["signature"]=("heat",27,"auto","auto",23,"标准",False)
        state=self.run_cycle(20)
        self.assertEqual(state["commands"][0]["status"],"proxy_echo")
        self.assertEqual(state["commands"][-1]["purpose"],"initial_safety_easing")
        self.assertEqual(state["commands"][-1]["value"],23)
        self.assertEqual(len(self.h.calls),2)
        settled=self.run_cycle(20)
        self.assertEqual(settled["baselines"]["bedroom"][:2],["heat",23])

    def test_http500_and_restarted_prepared_cannot_replay(self):
        self.scene()
        self.run_cycle()
        self.run_cycle(600)
        self.run_cycle(600)
        self.h.now+=600
        self.h.observe("bedroom")
        def fail(*_):
            raise HTTPError("http://fixture",500,"simulated",None,None)
        pilot.cycle(fail)
        state=json.loads(self.h.journal.read_bytes())
        self.assertEqual(state["commands"][-1]["status"],"unconfirmed")
        self.assertEqual(state["holds"],{})
        self.assertEqual(state["command_failures"]["bedroom"]["count"],1)
        state["commands"][-1]["status"]="prepared"
        self.h.journal.write_text(json.dumps(state))
        self.run_cycle(60)
        self.assertEqual(self.h.calls,[])
        recovered=json.loads(self.h.journal.read_bytes())
        self.assertEqual(recovered["commands"][-1]["status"],"unconfirmed")
        self.assertIn("bedroom",recovered["holds"])

    def test_new_zone_and_outdoor_inputs_with_renamed_equipment(self):
        rooms={"a_"+key:value for key,value in pilot.ROOMS.items()}
        example=json.loads(EXAMPLE.read_bytes())
        for info in example["sensors"].values():
            if "from_actuator" in info:
                info["from_actuator"]="a_"+info["from_actuator"]
        example["zones"]={"alpha":example["zones"]["sleep"],"beta":example["zones"]["lounge"],
                          "gamma":{"primary":"office_primary","target":{"celsius":24}}}
        example["connections"]=[{"from":"alpha","to":"beta","coupling":0.35}]
        example["zones"]["beta"]["fusion"]="weighted"
        for item in example["zones"].values():
            if "actuator" in item["target"]:
                item["target"]["actuator"]="a_"+item["target"]["actuator"]
        example["actuators"]={"a_bedroom":{"zone":"alpha","influences":{"alpha":1,"beta":.2},"lock_group":"solo"},
                         "a_living":{"zone":"beta","influences":{"beta":1},"lock_group":"shared"},
                         "a_study":{"zone":"gamma","influences":{"gamma":1,"beta":.25},"lock_group":"shared"}}
        example["sensors"].pop("outdoor_reference")
        for key in ("lounge_auxiliary","office_primary","balcony"):
            example["sensors"][key]["enabled"]=True
        spec=configure(example,rooms)
        self.scene()
        live={"a_"+key:value for key,value in self.h.live.items()}
        stamp="1970-01-01T03:20:01+00:00"
        states={"states/"+s["entity"]:{"state":"24.4" if k=="lounge_auxiliary" else "16" if k=="balcony" else "23.5",
                                        "last_reported":stamp} for k,s in example["sensors"].items() if "entity" in s}
        inputs=extra_inputs(states.__getitem__,spec)
        memory={}
        zones,outdoors=observations(spec,live,inputs,memory,[],set(),self.h.now)
        self.assertEqual(set(zones),{"alpha","beta","gamma"})
        self.assertGreater(zones["beta"]["measured"],24)
        self.assertEqual(zones["gamma"]["measured"],23.5)
        self.assertEqual(outdoors["balcony"]["value"],16)
        cfg=deepcopy(example)
        cfg["observation_version"]="config-switch"
        observations(configure(cfg,rooms),live,inputs,memory,[],set(),self.h.now+50)
        self.assertEqual(memory["trackers"]["beta"]["changed_at"],self.h.now)
        cfg["sensors"]["lounge_auxiliary"]["weight"]=0.6
        observations(configure(cfg,rooms),live,inputs,memory,[],set(),self.h.now+70)
        self.assertEqual(memory["trackers"]["beta"]["changed_at"],self.h.now+70)
        self.assertEqual(memory["trackers"]["alpha"]["changed_at"],self.h.now)

    def test_opposed_real_cycle_yields_then_observes_and_serves_each_zone(self):
        self.scene(bed=("heat",22,23.4,300),lounge=("cool",25,24.6,300),study=("off",25,24.6,8))
        reduced=self.qualify()
        self.assertEqual([(a["room"],a["value"],a["purpose"]) for a in reduced["commands"]],[("bedroom",21,"handoff_reduce")])
        self.run_cycle(20,cache=("bedroom","living","study"))
        self.assertEqual(self.trace()["handoff"]["phase"],"verify_reduction")
        self.assertEqual(len(self.h.calls),1)
        stopping=self.run_cycle(600)
        self.assertEqual(stopping["commands"][-1]["purpose"],"handoff_off")
        self.assertEqual(stopping["commands"][-1]["value"],"off")
        # Simulate an echo with continued 300 W. It gives no authority to
        # apply a stronger cooling instruction, even after the time guard.
        self.run_cycle(20,cache=("bedroom","living","study"))
        proving=self.run_cycle(600)
        self.assertEqual(len(self.h.calls),2)
        self.assertEqual(proving["commands"][-1]["status"],"proxy_echo")
        self.assertEqual(self.trace()["handoff"]["phase"],"verify_exit")
        self.h.live["bedroom"]["adapter"]["power"]=8
        self.h.now+=600
        self.run_cycle()
        for _ in range(12):
            for room,row in self.h.live.items():
                row["adapter"]["power"]=8 if row["adapter"]["mode"]=="off" else 300
            end=self.run_cycle(600)
        self.assertTrue(any(a["room"]=="living" and a["purpose"]=="zone_strengthen" and a["status"]=="proxy_echo" for a in end["commands"]))
        self.assertTrue(any(a["room"]=="living" and a["purpose"]=="handoff_off" and a["status"]=="proxy_echo" for a in end["commands"]))
        self.assertTrue(any(a["room"]=="bedroom" and a["value"]=="heat" and a["status"]=="proxy_echo" for a in end["commands"]))
        self.assertEqual(end["holds"],{})
        self.assertFalse(any(a["room"]=="bedroom" and a["value"]=="cool" for a in end["commands"]))

    def test_conflict_explains_comfort_limit_with_two_unmet_demands(self):
        self.scene(bed=("heat",22,23.1,300),lounge=("cool",25,24.9,300))
        self.qualify()
        self.assertEqual(self.h.calls,[])
        self.assertEqual(self.trace()["unmet"],{"lounge":"no_comfort_safe_assignment","sleep":"no_comfort_safe_assignment"})
        last=next(x.kwargs for x in reversed(self.audit.call_args_list) if x.args==("cycle",) and "rooms" in x.kwargs)
        self.assertEqual(last["rooms"]["bedroom"]["status"],"no_comfort_safe_assignment")

    def test_cooling_weather_does_not_turn_a_slightly_cool_zone_into_heating_demand(self):
        example = json.loads(EXAMPLE.read_bytes())
        example["sensors"]["outdoor_reference"]["enabled"] = False
        example["sensors"]["balcony"].update(enabled=True, max_age_seconds=7200)
        self.enterContext(patch.object(pilot, "TOPOLOGY", configure(example, pilot.ROOMS)))
        for outdoor, contested in ((None, True), (17, True), (30, False)):
            with self.subTest(outdoor=outdoor):
                self.h.journal.unlink(missing_ok=True)
                self.h.calls.clear()
                reported = lambda: datetime.fromtimestamp(self.h.now, timezone.utc).isoformat()
                inputs = lambda *_: {} if outdoor is None else {
                    "sensor.example_balcony_temperature": {"state": str(outdoor), "last_reported": reported()}}
                self.enterContext(patch.object(pilot, "extra_inputs", side_effect=inputs))
                self.scene(bed=("off", 25, 23.4, 8), lounge=("off", 25, 24.8, 8), study=("off", 25, 24.8, 8))

                started = self.qualify()

                trace = self.trace()
                self.assertEqual(trace["conflict"], contested)
                self.assertEqual(trace["zones"]["sleep"]["qualified"], contested)
                self.assertEqual((started["commands"][0]["purpose"], started["commands"][0]["value"],
                                  started["commands"][0]["control"]["zone"]), ("energy_start", "cool", "lounge"))
                if not contested:
                    self.assertEqual(trace["season"]["mode"], "cool")
                    self.assertEqual(trace["zones"]["sleep"]["intent"], "maintain")
                for _ in range(10):
                    for row in self.h.live.values():
                        row["adapter"]["power"] = 8 if row["adapter"]["mode"] == "off" else 300
                    self.run_cycle(600)
                    self.assertEqual(self.trace()["conflict"], contested)
                trace = self.trace()
                self.assertEqual(trace["owner"], None if contested else "lounge")
                self.assertEqual("sleep" in trace["unmet"], contested)

    def test_season_needs_fresh_weather_and_keeps_hysteresis(self):
        from zone_control import season
        fresh = lambda value, at: {"outdoor": {"value": value, "quality": "fresh", "at": at}}
        targets, memory = [24, None, 24], {}
        self.assertEqual(season(fresh(23.9, -30), targets, memory, 0),
                         ({"mode": None, "temperature_c": 23.9, "target": 24, "at": -30}, {}))
        self.assertEqual(season(fresh(24, 50), targets, memory, 60)[1], {"heat": 0.8})
        self.assertEqual(season(fresh(22, 100), targets, memory, 120)[0]["mode"], "cool")
        self.assertEqual(season({"outdoor": {"value": 30, "quality": "stale", "at": 100}}, targets, memory, 3000)[0]["mode"], "cool")
        self.assertEqual(season(fresh(30, 200), [None], memory, 3000)[0]["mode"], "cool")
        self.assertEqual(season({}, targets, memory, 100+21600)[0]["mode"], "cool")
        self.assertEqual(season({}, targets, memory, 100+21601)[0], {"mode": None})
        season(fresh(26, 30000), targets, memory, 30000)
        self.assertEqual(season(fresh(21.9, 30060), targets, memory, 30060)[0]["mode"], None)
        self.assertEqual(season(fresh(14, 30120), targets, memory, 30120)[1], {"cool": 0.8})
        self.assertEqual(season(fresh(18, 30180), targets, memory, 30180)[0]["mode"], "heat")
        self.assertEqual(season(fresh(18.1, 30240), targets, memory, 30240)[0]["mode"], None)
        self.assertEqual(season(fresh(17, 30300), [26], memory, 30300)[0]["mode"], None)
        season({}, targets, memory, 30360)
        self.assertEqual(memory["season"], {"mode": None})

    def test_season_follows_the_coolest_fresh_environment_point(self):
        # 2026-11-29 11:49 (+08): a warm environment point read 27.5℃ while the outdoor reference read 20.7℃;
        # their median of 24.1℃ started cooling weather and hid the bedroom's heating demand until 17:48.
        from zone_control import outdoor_estimate, season
        points = {"warm": {"value": 27.5, "quality": "fresh", "at": 100},
                  "outdoor": {"value": 20.7, "quality": "fresh", "at": 50},
                  "old": {"value": 12.0, "quality": "stale", "at": -9000}}
        self.assertEqual(outdoor_estimate(points), 20.7)
        memory = {}
        self.assertEqual(season(points, [24, 24, 24], memory, 120),
                         ({"mode": None, "temperature_c": 20.7, "target": 24, "at": 100}, {}))
        legacy = dict(pilot.POLICY, season_environment_median=1)
        self.assertEqual(outdoor_estimate(points, legacy), 24.1)
        self.assertEqual(season(points, [24, 24, 24], {}, 120, legacy)[0]["mode"], "cool")
        self.assertIsNone(outdoor_estimate({"old": points["old"]}))

    def test_a_zone_moving_away_from_its_target_is_confirmed_before_the_full_dwell(self):
        from zone_control import track
        row = lambda: {"changed_at": 0, "points": [[0, 24.4], [300, 24.5], [600, 24.6]]}
        observation = {"value": 24.6, "at": 600, "quality": "fresh"}
        for delta, uncertainty, dwell, qualified in ((0.2, 0.1, 600, True), (0.2, 0.1, 1200, False),
                                                     (0.1, 0.1, 600, False), (0.2, 0.25, 600, False),
                                                     (-0.2, 0.1, 600, False)):
            with self.subTest(delta=delta, uncertainty=uncertainty, dwell=dwell):
                estimate = {"delta": delta, "uncertainty": uncertainty, "from": 0, "to": 600, "reports": 3}
                policy = dict(pilot.POLICY, predictive_dwell_seconds=dwell)
                result = track(row(), observation, 24, estimate, False, 610, policy)
                self.assertEqual((result["qualified"], result["direction"]), (qualified, "cool"))
        # Two reports shorter than the report span never qualify early.
        short = {"changed_at": 0, "points": [[300, 24.5], [600, 24.6]]}
        estimate = {"delta": 0.2, "uncertainty": 0.1, "from": 300, "to": 600, "reports": 2}
        self.assertFalse(track(short, observation, 24, estimate, False, 610, pilot.POLICY)["qualified"])

    def test_off_season_band_still_allows_real_demand_and_settles_running_recovery(self):
        from zone_control import track
        policy = dict(pilot.POLICY, tracking_bands={"heat": 1.5})
        for measured, qualified in ((22.4, True), (22.6, False)):
            with self.subTest(measured=measured):
                row = {"changed_at": 0, "points": [[0, measured], [600, measured], [1200, measured]]}
                result = track(row, {"value": measured, "at": 1200, "quality": "fresh"}, 24, None, False, 1210, policy)
                self.assertEqual((result["qualified"], result["direction"]), (qualified, "heat" if qualified else None))
        row = {"changed_at": 0, "points": [[0, 23.2], [600, 23.2], [1200, 23.3], [1800, 23.3]],
               "recovery": {"direction": "heat", "since": 0, "report_span": 600, "reports": 2, "last_outside": 600}}
        settled = track(row, {"value": 23.3, "at": 1800, "quality": "fresh"}, 24, None, False, 1810, policy)
        self.assertEqual((settled["intent"], settled["recovery_completed_at"]), ("maintain", 1800))
        self.assertNotIn("recovery", row)

    def test_heat_and_cool_recovery_survive_single_boundary_report_and_restart(self):
        for mode, outside, boundary, relapse, settled, setting in (
            ("heat",23.4,23.7,23.6,23.9,22),("cool",24.6,24.3,24.4,24.1,25)
        ):
            with self.subTest(mode=mode):
                self.h.journal.unlink(missing_ok=True)
                self.h.calls.clear()
                self.scene(bed=(mode,setting,outside,8))
                state=self.qualify()
                self.assertEqual(state["commands"][-1]["purpose"],"zone_strengthen")
                self.run_cycle(620,bed=boundary)
                before=self.trace()["zones"]["sleep"]
                self.assertTrue(before["recovery_active"])
                self.assertFalse(before["qualified"])
                self.assertEqual(before["settling_reports"],1)
                persisted=json.loads(self.h.journal.read_bytes())["closed_loop"]["trackers"]["sleep"]["recovery"]
                self.assertEqual(before["evidence_from"],persisted["since"])
                self.run_cycle(610,bed=boundary,cache=("bedroom",))
                self.assertEqual(self.trace()["zones"]["sleep"]["settling_reports"],1)
                self.assertEqual(len(self.h.calls),1)
                self.run_cycle(60,bed=relapse)
                self.assertEqual(len(self.h.calls),2)
                self.assertEqual(self.trace()["zones"]["sleep"]["evidence_from"],persisted["since"])
                self.run_cycle(600,bed=settled)
                self.assertTrue(self.trace()["zones"]["sleep"]["recovery_active"])
                self.run_cycle(600,bed=settled)
                self.assertFalse(self.trace()["zones"]["sleep"]["recovery_active"])
                self.assertEqual(self.trace()["zones"]["sleep"]["intent"],"maintain")

    def test_stale_stream_and_new_target_do_not_reuse_old_recovery(self):
        self.scene()
        self.qualify()
        self.run_cycle(1210,cache=("bedroom",))
        self.assertFalse(self.trace()["zones"]["sleep"]["qualified"])
        self.run_cycle(20)
        old=self.h.live["bedroom"]["signature"]
        self.h.live["bedroom"]["signature"]=(*old[:4],25,*old[5:])
        self.run_cycle(600)
        self.assertFalse(self.trace()["zones"]["sleep"]["recovery_active"])
        self.assertEqual(len(self.h.calls),1)

    def test_unused_disabled_sensor_preserves_journal_and_observation_dependencies(self):
        self.scene()
        self.qualify()
        before=self.run_cycle(20,cache=("bedroom","living","study"))
        obs=before["closed_loop"]["trackers"]
        definition=json.loads(EXAMPLE.read_bytes())
        definition["sensors"]["unused"]={"enabled":False,"role":"auxiliary","entity":"sensor.does_not_exist"}
        after_topo=configure(definition,pilot.ROOMS)
        self.assertEqual(self.topology["action_versions"],after_topo["action_versions"])
        old_sources={key:v["identity"] for key,v in obs.items()}
        memory={"setpoint":24,"target":24,"source_version":old_sources["sleep"],
                "learning_version":self.topology["learning_versions"]["bedroom"]}
        before["closed_loop"]["maintenance"]={"bedroom":{"heat":memory}}
        self.h.journal.write_text(json.dumps(before))
        with patch.object(pilot,"TOPOLOGY",after_topo):
            after=self.run_cycle(20,cache=("bedroom","living","study"))
        self.assertEqual(after["closed_loop"]["trackers"],obs)
        self.assertEqual(after["closed_loop"]["maintenance"]["bedroom"]["heat"],memory)
        self.assertEqual(after["baselines"],before["baselines"])
        self.assertEqual(len(after["commands"]),len(before["commands"]))

    def test_real_sqlite_row_learning_episode(self):
        db=self.h.db
        end=14000
        db.execute("CREATE TABLE observations (tick,adapter_mode,reported,measured,desired,temp_report)")
        db.executemany("INSERT INTO observations VALUES (?,'heat',25,24,24,?)",[(t,t) for t in range(end-1200,end+1,60)])
        db.executemany("INSERT INTO decisions VALUES ('bedroom',?,'x',0,'{\"learning_session\":1}')",
                       [(t,) for t in range(end-1200,end,60)])
        history=db.execute("SELECT * FROM observations ORDER BY tick").fetchall()
        record_episode(db,"bedroom",end,history,{"commands":[]},1,1200)
        self.assertEqual(db.execute("SELECT count(*) FROM stable_episode_quality").fetchone()[0],1)


class LivePowerTests(unittest.TestCase):
    def test_live_pair_bridges_lag_at_same_bands_and_real_gap_still_resets(self):
        context=["sensor.test","1970-01-01T00:00:00+00:00"]
        bands={"low":8,"above_low":8,"high":190,"learning":35}
        reports=[(t,1) for t in range(600,841,60)]
        old=power_evidence(600,[(600,1)],context,bands,None)
        lag=power_evidence(840,reports,context,bands,old)
        shadow={"power_evidence":lag,"ledger_reports":reports,"edges":[190],"reversal_low_cutoff":8,"low_power_cutoff":35}
        active={"power_context":context,"adapter":{"power_report_at":900,"power":2}}
        memory={}
        for _ in range(3):
            merged=attach(910,active,shadow,memory)
            self.assertEqual(merged["power_evidence"]["bands"]["low"]["seconds"],300)
        active["adapter"].update(power_report_at=1080,power=2)
        self.assertEqual(attach(1090,active,shadow,memory)["power_evidence"]["bands"]["low"]["seconds"],0)
        active["power_context"]=["sensor.test","1970-01-01T00:18:01+00:00"]
        active["adapter"]["power_report_at"]=1140
        self.assertEqual(attach(1150,active,shadow,memory)["power_evidence"]["bands"]["low"]["seconds"],0)


THREE_ZONE_EXAMPLE=Path(pilot.__file__).with_name("topology.three-zone.example.json")


class ThreeZoneStarTopologyTests(unittest.TestCase):
    def setUp(self):
        self.h=fixture.DispatchTests()
        self.addCleanup(self.h.doCleanups)
        self.h.setUp()
        self.legacy_rooms=pilot.ROOMS
        self.rooms={room: dict(cfg) for room, cfg in pilot.ROOMS.items()}
        self.rooms["study"]["temperature"]="sensor.example_office_temperature"
        self.topology=configure(json.loads(THREE_ZONE_EXAMPLE.read_bytes()),self.rooms)
        self.enterContext(patch.object(pilot,"ROOMS",self.rooms))
        self.enterContext(patch.object(pilot,"TOPOLOGY",self.topology))
        self.enterContext(patch.dict(pilot.POLICY,cascade_control=0))
        self.audit=self.enterContext(patch.object(pilot,"audit"))

    def scene(self, bed=("off",24,24.0,8), lounge=("off",24,24.0,8), study=("off",24,24.0,8)):
        self.h.whole_scene(bed,lounge,study)
        self.h.live["study"]["temperature_source"]=["sensor.example_office_temperature","test-epoch"]
        permit=json.loads(self.h.permit.read_bytes())
        for r,s in permit["rooms"].items():
            if s[0]=="off":
                permit["rooms"][r]=["cool",25,"auto"]
        self.h.permit.write_text(json.dumps(permit))
        self.h.park(*(r for r, state in self.h.live.items() if state["signature"][0]=="off"),ago=4000)

    def run_cycle(self, seconds=0, bed=None, lounge=None, study=None, *, cache=()):
        self.h.now += seconds
        for room, degrees in (("bedroom",bed),("living",lounge),("study",study)):
            if degrees is not None:
                self.h.live[room]["temperature"]=degrees
            self.h.observe(room,new_report=room not in cache)
            with self.h.db:
                self.h.db.execute("UPDATE decisions SET value=json_set(value,'$.power_evidence.bands.low.seconds',600) WHERE room=?",(room,))
        return self.h.snapshot()

    def qualify(self, bed=None, lounge=None, study=None):
        self.run_cycle(bed=bed,lounge=lounge,study=study)
        self.run_cycle(600,bed=bed,lounge=lounge,study=study)
        self.run_cycle(600,bed=bed,lounge=lounge,study=study)
        return self.run_cycle(600,bed=bed,lounge=lounge,study=study)

    def trace(self):
        return next(x.kwargs["assessment"] for x in reversed(self.audit.call_args_list)
                    if x.args==("cycle",) and "assessment" in x.kwargs)

    def status(self, room):
        return next(x.kwargs for x in reversed(self.audit.call_args_list)
                    if x.args==("cycle",) and "rooms" in x.kwargs)["rooms"][room]["status"]

    def reset(self):
        self.h.journal.unlink(missing_ok=True)
        self.h.calls.clear()
        self.h.now=fixture.NOW

    def test_assistance_is_withdrawn_before_it_drives_the_home_zone_past_its_target(self):
        # 2026-11-29 02:28 (+08): the living unit was strengthened for the office while
        # the lounge was already falling, then ran on at its own setting into 23.1℃.
        self.scene(bed=("off",24,24.0,8),lounge=("cool",24,25.0,740),study=("off",24,25.4,8))
        self.h.update_state(manual_holds={"study":"fixture"})
        assisted=self.qualify(bed=24.0,lounge=25.0,study=25.4)
        trace=self.trace()
        self.assertEqual(trace["owner"],"office")
        self.assertEqual(trace["feasible"]["office"],["living"])
        self.assertEqual([(a["room"],a["purpose"],a["value"],a["control"]["zone"]) for a in assisted["commands"]],
                         [("living","zone_strengthen",23,"office")])

        withdrawn=self.run_cycle(600,bed=24.0,lounge=24.4,study=25.3)
        trace=self.trace()
        self.assertTrue(trace["zones"]["lounge"]["qualified"])
        self.assertAlmostEqual(trace["zones"]["lounge"]["recent_trend"]["delta"],-0.6)
        self.assertEqual(trace["feasible"]["office"],[])
        self.assertEqual((withdrawn["commands"][-1]["purpose"],withdrawn["commands"][-1]["value"]),("zone_reduce",24))
        self.assertEqual(self.status("living"),"reduce_at_assistance_limit")

        # At the target and still falling, the unit eases to its weakest setting and keeps running.
        eased=self.run_cycle(300,bed=24.0,lounge=24.0,study=25.3)
        self.assertEqual((eased["commands"][-1]["purpose"],eased["commands"][-1]["value"]),("hold_easing",26))
        self.assertEqual(self.status("living"),"ease_and_hold")
        self.assertFalse(any(a["room"]=="living" and a["value"]==22 for a in eased["commands"]))

    def test_stopped_unit_helps_another_zone_only_with_a_learned_home_response(self):
        # 2026-11-29 01:18 (+08): the living unit started for the office while the lounge needed 0.5℃.
        for rate, zone in ((None,"lounge"),(0.9,"lounge"),(0.1,"office")):
            with self.subTest(rate=rate):
                self.reset()
                self.scene(bed=("off",24,24.0,8),lounge=("off",24,24.5,8),study=("off",24,25.4,8))
                learned={"living":{"cool":{"definition":self.topology["zone_versions"]["lounge"],"rate":rate,
                                           "samples":3,"at":0}}} if rate is not None else {}
                self.h.update_state(manual_holds={"study":"fixture"},closed_loop={"home_response":learned})
                started=self.qualify(bed=24.0,lounge=24.5,study=25.4)
                trace=self.trace()
                self.assertEqual("living" in trace["feasible"]["office"],zone=="office")
                self.assertEqual([(a["room"],a["purpose"],a["value"],a["control"]["zone"]) for a in started["commands"]],
                                 [("living","energy_start","cool",zone)])

    def test_withdrawn_help_returns_to_the_setting_before_it_not_to_rest(self):
        self.scene(bed=("off",24,24.0,8),lounge=("cool",24,25.0,740),study=("off",24,25.4,8))
        self.h.update_state(manual_holds={"study":"fixture"},
                            closed_loop={"setpoint_offset":learned_offset(self.topology,"living","cool",{1.5:10},{2.5:10})})
        assisted=self.qualify(bed=24.0,lounge=25.0,study=25.4)
        self.assertEqual([(a["room"],a["purpose"],a["value"],a["control"]["zone"]) for a in assisted["commands"]],
                         [("living","zone_strengthen",23,"office")])

        withdrawn=self.run_cycle(600,bed=24.0,lounge=24.4,study=25.3)

        # The lounge still needs cooling, so the unit goes back to 24℃ rather than its resting 26℃.
        self.assertEqual((withdrawn["commands"][-1]["purpose"],withdrawn["commands"][-1]["value"]),("zone_reduce",24))
        self.assertEqual(self.status("living"),"reduce_at_assistance_limit")

    def test_run_started_to_help_follows_the_home_zone_once_the_helped_zone_recovers(self):
        self.scene(bed=("off",24,24.0,8),lounge=("off",24,24.5,8),study=("off",24,25.4,8))
        learned={"living":{"cool":{"definition":self.topology["zone_versions"]["lounge"],"rate":0.1,"samples":3,"at":0}}}
        self.h.update_state(manual_holds={"study":"fixture"},closed_loop={"home_response":learned})
        started=self.qualify(bed=24.0,lounge=24.5,study=25.4)
        self.assertEqual([(a["room"],a["purpose"],a["control"]["zone"]) for a in started["commands"]],
                         [("living","energy_start","office")])
        self.h.live["living"]["adapter"]["power"]=600
        initial=self.run_cycle(60,bed=24.0,lounge=24.6,study=25.4)
        self.assertEqual((initial["commands"][-1]["purpose"],initial["commands"][-1]["value"]),("reversal_initial",25))

        home=self.run_cycle(600,bed=24.0,lounge=25.0,study=24.0)

        # The office no longer needs help while the lounge does: no withdrawal towards the weakest setting.
        self.assertEqual(self.trace()["owner"],"lounge")
        last=home["commands"][-1]
        self.assertEqual((last["purpose"],last["value"],last["control"]["zone"]),("zone_strengthen",24,"lounge"))

    def learned_interval(self, zone, typical):
        return {"report_interval":{zone:{"definition":self.topology["zone_versions"][zone],"last":None,
                                         "intervals":[typical]*6,"typical":typical,"slow":typical}}}

    def test_an_overdue_zone_does_not_hold_the_allocation_from_a_zone_that_can_act(self):
        # The lounge is further off target, but its reading is overdue.
        for typical, started in ((None,("living","lounge")),(298,("study","office"))):
            with self.subTest(typical=typical):
                self.reset()
                self.scene(bed=("off",24,24.0,8),lounge=("off",24,25.6,8),study=("off",24,25.0,8))
                if typical:
                    self.h.update_state(closed_loop=self.learned_interval("lounge",typical))
                for seconds in (0,600,600):
                    self.run_cycle(seconds,bed=24.0,lounge=25.6,study=25.0)

                state=self.run_cycle(800,bed=24.0,study=25.0,cache=("living",))

                self.assertEqual([(a["room"],a["purpose"],a["control"]["zone"]) for a in state["commands"]],
                                 [(started[0],"energy_start",started[1])])
                if typical:
                    self.assertEqual(self.trace()["zones"]["lounge"]["reason"],"report_overdue")

    def test_an_overdue_zone_does_not_make_an_opposing_unit_yield(self):
        for typical in (None,200):
            with self.subTest(typical=typical):
                self.reset()
                self.scene(bed=("heat",22,23.6,300),lounge=("off",24,24.0,8),study=("off",24,25.2,8))
                if typical:
                    self.h.update_state(closed_loop=self.learned_interval("office",typical))
                for seconds in (0,600,600):
                    self.run_cycle(seconds)

                state=self.run_cycle(600,cache=("study",))

                purposes=[(a["room"],a["purpose"]) for a in state["commands"]]
                trace=self.trace()
                self.assertEqual(("bedroom","handoff_reduce") in purposes,typical is None)
                self.assertEqual(trace["conflict"],typical is None)
                self.assertEqual(trace["owner"],"office" if typical is None else "sleep")

    def test_overdue_lounge_report_holds_a_stronger_initial_setting(self):
        for typical, sent in ((None, True), (298, False)):
            with self.subTest(typical=typical):
                self.reset()
                self.scene(bed=("off",24,24.0,8),lounge=("off",25,24.8,8),study=("off",24,24.0,8))
                if typical:
                    self.h.update_state(closed_loop={"report_interval":{"lounge":{
                        "definition":self.topology["zone_versions"]["lounge"],"last":None,
                        "intervals":[typical]*6,"typical":typical,"slow":typical}}})
                started=self.qualify(bed=24.0,lounge=24.8,study=24.0)
                self.assertEqual([(a["room"],a["purpose"]) for a in started["commands"]],[("living","energy_start")])

                held=self.run_cycle(800,bed=24.0,study=24.0,cache=("living",))

                self.assertEqual(("reversal_initial",24) in [(a["purpose"],a["value"]) for a in held["commands"]],sent)
                self.assertEqual(self.trace()["zones"]["lounge"]["report_overdue"],not sent)
                if not sent:
                    self.assertEqual(self.status("living"),"测点超过常规间隔未上报，暂缓加强初值")
                    resumed=self.run_cycle(60,bed=24.0,lounge=24.6,study=24.0)
                    self.assertIn(("reversal_initial",24),[(a["purpose"],a["value"]) for a in resumed["commands"]])

    def test_home_start_uses_the_learned_resting_setting(self):
        # The living unit idled above setting minus lounge reading of 2.2℃ and still ran at 1.2℃.
        for run, initial in ((None, 24), ({1.2: 10}, 26)):
            with self.subTest(initial=initial):
                self.reset()
                self.scene(bed=("off",24,24.0,8),lounge=("off",24,24.8,8),study=("off",24,24.0,8))
                offsets=learned_offset(self.topology,"living","cool",run,{2.2:10}) if run else {}
                self.h.update_state(closed_loop={"setpoint_offset":offsets})
                started=self.qualify(bed=24.0,lounge=24.8,study=24.0)
                self.assertEqual([(a["room"],a["purpose"],a["value"]) for a in started["commands"]],
                                 [("living","energy_start","cool")])

                initialized=self.run_cycle(60,bed=24.0,lounge=24.8,study=24.0)

                self.assertEqual((initialized["commands"][-1]["purpose"],initialized["commands"][-1]["value"]),
                                 ("reversal_initial",initial))

    def test_projected_overrun_within_minimum_run_eases_then_stops_when_it_passes(self):
        self.scene(bed=("off",24,24.0,8),lounge=("cool",24,24.5,740),study=("off",24,24.0,8))
        self.h.live["living"]["adapter"]["last_mode_change"]=self.h.now-400
        self.run_cycle(bed=24.0,lounge=24.5,study=24.0)
        self.assertEqual(self.h.calls,[])

        eased=self.run_cycle(300,lounge=24.1)
        self.assertEqual((eased["commands"][-1]["purpose"],eased["commands"][-1]["value"]),("min_run_easing",26))

        self.run_cycle(20,cache=("bedroom","living","study"))
        self.assertEqual(len(self.h.calls),1)
        # Once the minimum run has passed, the eased unit holds on its own thermostat inside the ideal band ...
        self.run_cycle(200,cache=("bedroom","living","study"))
        self.assertEqual(len(self.h.calls),1)
        self.assertEqual(self.status("living"),"hold_at_weakest_setting")
        # ... and stops once the lounge goes past it.
        stopped=self.run_cycle(300,lounge=23.4)
        self.assertEqual((stopped["commands"][-1]["purpose"],stopped["commands"][-1]["value"]),("energy_off","off"))
        self.assertEqual(self.status("living"),"exit_contrary_or_risky_output")

    def test_the_lounge_unit_starts_instead_of_waiting_for_the_study_unit(self):
        # 2026-11-29 20:13-20:21 (+08): the lounge was 0.7-1.1℃ warm while only the study unit (0.35) cooled it.
        for first, expected, status in ((1, [("living","energy_start","cool")], "start_for_confirmed_zone_error"),
                                        (0, [("study","zone_strengthen",23)], "maintain_existing_zone_assignment")):
            with self.subTest(own_unit_first=first):
                self.reset()
                with patch.dict(pilot.POLICY, own_unit_first=first):
                    self.scene(bed=("off",24,24.0,8),lounge=("off",24,24.9,8),study=("cool",24,24.9,500))
                    state=self.qualify(bed=24.0,lounge=24.9,study=24.9)
                trace=self.trace()
                self.assertEqual(trace["owner"],"lounge")
                self.assertIn("study",trace["feasible"]["lounge"])
                self.assertEqual(self.commands(state),expected)
                self.assertEqual(self.status("living"),status)

    def test_a_held_unit_stops_after_an_hour_without_running_power(self):
        for idle, stopped in ((1000, False), (4000, True)):
            with self.subTest(idle=idle):
                self.reset()
                self.scene(bed=("off",24,24.0,8),lounge=("cool",26,24.0,6),study=("off",24,24.0,8))
                self.h.live["living"]["adapter"]["last_mode_change"]=self.h.now-idle
                state=self.run_cycle(bed=24.0,lounge=24.0,study=24.0)
                if stopped:
                    self.assertEqual(self.commands(state),[("living","energy_off","off")])
                    self.assertEqual(self.status("living"),"exit_idle_hold")
                else:
                    self.assertEqual(state["commands"],[])

    def test_a_fast_unit_starts_one_degree_weaker_without_a_learned_resting_setting(self):
        # 2026-11-29: the living unit cooled the lounge by about 1℃ per 10 minutes at full output from a 24℃ start.
        for rate, initial in ((None,24),(0.3,24),(1.0,25)):
            with self.subTest(rate=rate):
                self.reset()
                self.scene(bed=("off",24,24.0,8),lounge=("off",24,24.8,8),study=("off",24,24.0,8))
                if rate is not None:
                    self.h.update_state(closed_loop={"home_response":{"living":{"cool":{
                        "definition":self.topology["zone_versions"]["lounge"],"rate":rate,"samples":3,"at":0}}}})
                started=self.qualify(bed=24.0,lounge=24.8,study=24.0)
                self.assertEqual(self.commands(started),[("living","energy_start","cool")])
                initialized=self.run_cycle(60,bed=24.0,lounge=24.8,study=24.0)
                self.assertEqual((initialized["commands"][-1]["purpose"],initialized["commands"][-1]["value"]),
                                 ("reversal_initial",initial))

    def test_a_started_unit_gets_time_to_draw_running_power_before_it_is_strengthened(self):
        # 2026-11-29 07:40 (+08): the living unit was strengthened ten minutes after its start while drawing 7 W.
        for watts in (7, 600):
            with self.subTest(watts=watts):
                self.reset()
                self.scene(bed=("off",24,24.0,8),lounge=("off",24,24.8,8),study=("off",24,24.0,8))
                self.assertEqual(self.commands(self.qualify(bed=24.0,lounge=24.8,study=24.0)),
                                 [("living","energy_start","cool")])
                self.h.live["living"]["adapter"]["power"]=watts
                self.run_cycle(60,bed=24.0,lounge=24.8,study=24.0)
                state=self.run_cycle(600,bed=24.0,lounge=24.8,study=24.0)
                if watts==600:
                    self.assertEqual(state["commands"][-1]["purpose"],"zone_strengthen")
                    continue
                self.assertEqual(state["commands"][-1]["purpose"],"reversal_initial")
                self.assertEqual(self.status("living"),"wait_output_after_command")
                later=self.run_cycle(300,bed=24.0,lounge=24.8,study=24.0)
                self.assertEqual((later["commands"][-1]["purpose"],later["commands"][-1]["value"]),("zone_strengthen",23))

    def test_heating_after_cooling_waits_for_post_stop_evidence_instead_of_an_hour(self):
        # The old guard counted an hour from the start of the cooling run.
        for stopped_ago, allowed in ((1500, True), (600, False)):
            with self.subTest(stopped_ago=stopped_ago):
                self.reset()
                self.scene(bed=("off",24,24.0,8),lounge=("off",24,23.4,8),study=("off",24,24.0,8))
                for seconds in (0,600,600):
                    self.run_cycle(seconds,bed=24.0,lounge=23.4,study=24.0)
                parked=json.loads(self.h.journal.read_bytes())["parked"]
                off_at=self.h.now+600-stopped_ago
                parked["living"]={"off_at":off_at,"mode":"cool","started_at":off_at-1200}
                self.h.update_state(parked=parked)

                state=self.run_cycle(600,bed=24.0,lounge=23.4,study=24.0)

                trace=self.trace()
                self.assertTrue(trace["zones"]["lounge"]["qualified"])
                self.assertLess(self.h.now-off_at+1200,3600)
                if allowed:
                    self.assertEqual([(a["room"],a["purpose"],a["value"]) for a in state["commands"]],
                                     [("living","energy_start","heat")])
                else:
                    self.assertEqual(state["commands"],[])
                    self.assertIn([["living","mode","heat","energy_start"],"等待停机后重新确认的反向需求"],
                                  trace["rejections"])

    def test_bedroom_and_study_are_isolated_from_each_other_while_connected_through_lounge(self):
        # Study needs cooling, bedroom is cool near the opposite boundary, lounge is comfortable.
        # Because sleep and office have no direct link, bedroom neither assists office nor blocks study via peer_risk.
        self.scene(bed=("off",24,23.2,8),lounge=("off",24,24.0,8),study=("off",24,25.2,8))
        state=self.qualify()
        trace=self.trace()
        self.assertEqual(trace["owner"],"office")
        self.assertNotIn("bedroom",trace["feasible"]["office"])
        self.assertIn("study",trace["feasible"]["office"])
        self.assertEqual(trace["risks"]["study"],[])
        self.assertEqual((state["commands"][-1]["room"],state["commands"][-1]["value"],state["commands"][-1]["purpose"]),
                         ("study","cool","energy_start"))

        # Living room connects to both sleep and office, so cold bedroom blocks living from cooling lounge.
        self.h.journal.unlink(missing_ok=True)
        self.h.calls.clear()
        self.scene(bed=("off",24,23.1,8),lounge=("off",24,25.0,8),study=("off",24,24.0,8))
        self.qualify()
        trace=self.trace()
        self.assertEqual(trace["owner"],None)
        self.assertEqual(trace["feasible"]["lounge"],[])
        self.assertEqual(trace["unmet"]["lounge"],"no_comfort_safe_assignment")
        self.assertEqual(trace["feasible"]["sleep"],[])
        self.assertEqual(trace["unmet"]["sleep"],"no_comfort_safe_assignment")

        # When living is actively cooling while bedroom is cold, peer_risk flags sleep on living (not on study).
        self.h.journal.unlink(missing_ok=True)
        self.h.calls.clear()
        self.scene(bed=("off",24,23.1,8),lounge=("cool",24,24.5,300),study=("cool",24,24.5,300))
        self.run_cycle(bed=23.1,lounge=24.5,study=24.5)
        trace=self.trace()
        self.assertTrue(any(r["point"] == "sleep" and r["reason"] == "peer_comfort_risk" for r in trace["risks"]["living"]))
        self.assertEqual(trace["risks"]["study"],[])

    def test_opposite_operation_remains_forbidden_even_between_bedroom_and_study(self):
        # Even though bedroom (sleep) and study (office) have no direct connection,
        # opposite_operation.enabled is false so opposing heat in bedroom must yield before study cools.
        self.scene(bed=("heat",22,23.6,300),lounge=("off",24,24.0,8),study=("off",24,25.2,8))
        state=self.qualify()
        trace=self.trace()
        self.assertEqual(trace["owner"],"office")
        self.assertTrue(trace["conflict"])
        self.assertEqual(trace["handoff"]["blocker"],"bedroom")
        self.assertEqual((state["commands"][-1]["room"],state["commands"][-1]["purpose"]),("bedroom","handoff_reduce"))

    def enable_opposite_operation(self):
        definition=json.loads(THREE_ZONE_EXAMPLE.read_bytes())
        definition["opposite_operation"]["enabled"]=True
        self.topology=configure(definition,self.rooms)
        self.enterContext(patch.object(pilot,"TOPOLOGY",self.topology))

    def commands(self, state):
        return [(a["room"],a["purpose"],a["value"]) for a in state["commands"]]

    def test_enabled_opposite_operation_serves_bedroom_and_study_together(self):
        # The scene above with opposite operation enabled: the study starts and the bedroom keeps heating.
        self.enable_opposite_operation()
        self.scene(bed=("heat",22,23.6,300),lounge=("off",24,24.0,8),study=("off",24,25.2,8))
        self.qualify()
        trace=self.trace()
        self.assertTrue(trace["conflict"])
        self.assertIsNone(trace["handoff"])
        self.assertEqual({trace["owner"],*trace["co_owners"]},{"sleep","office"})
        for _ in range(4):
            state=self.run_cycle(20)
        commands=self.commands(state)
        self.assertIn(("study","energy_start","cool"),commands)
        self.assertIn(("bedroom","zone_strengthen",23),commands)
        self.assertFalse(any(purpose.startswith("handoff") for _,purpose,_ in commands))
        self.assertEqual([a["control"]["zone"] for a in state["commands"] if a["purpose"]=="energy_start"],["office"])

    def test_study_cooling_its_own_zone_keeps_running_while_the_bedroom_starts_heating(self):
        # 2026-11-29 16:52, 18:16, 19:32 and 20:52 (+08): the study was stopped each time the bedroom needed heat.
        for enabled in (False,True):
            with self.subTest(enabled=enabled):
                self.reset()
                if enabled:
                    self.enable_opposite_operation()
                self.scene(bed=("off",24,23.1,8),lounge=("off",24,24.0,8),study=("cool",24,24.1,500))
                state=self.qualify(bed=23.1,lounge=24.0,study=24.1)
                if enabled:
                    self.assertEqual(self.commands(state),[("bedroom","energy_start","heat")])
                    self.assertEqual(self.status("study"),"hold_effective_setting")
                else:
                    self.assertEqual(self.commands(state),[("study","zone_reduce",25)])
                    self.assertEqual(self.status("bedroom"),"wait_opposite_or_observation")

    def test_enabled_opposite_operation_still_excludes_the_lounge_unit(self):
        self.enable_opposite_operation()
        self.scene(bed=("off",24,23.1,8),lounge=("cool",24,24.1,500),study=("off",24,24.0,8))
        state=self.qualify(bed=23.1,lounge=24.1,study=24.0)
        # The living unit reaches the bedroom (0.35), so it still stops before the bedroom heats.
        self.assertEqual(self.commands(state),[("living","zone_reduce",25),("living","energy_off","off"),
                                               ("bedroom","energy_start","heat")])

    def test_a_dormant_unit_still_stops_to_reverse_for_its_own_zone(self):
        # The unit is the only one serving its zone's opposite demand, so nothing else can tolerate its mode.
        for enabled in (False,True):
            with self.subTest(enabled=enabled):
                self.reset()
                if enabled:
                    self.enable_opposite_operation()
                self.scene(bed=("cool",26,23.6,8),lounge=("off",24,24.0,8),study=("off",24,24.0,8))
                self.h.live["bedroom"]["adapter"]["last_mode_change"]=self.h.now-600
                state=self.qualify(bed=23.6,lounge=24.0,study=24.0)
                self.assertEqual(self.trace()["owner"],"sleep")
                self.assertEqual(self.commands(state),[("bedroom","energy_off","off")])
                self.assertEqual(self.status("bedroom"),"exit_dormant_opposition")

    def test_an_opposing_peer_serves_its_own_zone_and_does_not_ask_for_the_opposite(self):
        from zone_control import opposing_allowed
        disabled=self.topology
        self.enable_opposite_operation()
        zone=lambda direction=None: {"quality":"fresh","paused":False,"direction":direction}
        zones={"sleep":zone("heat"),"lounge":zone(),"office":zone()}
        modes={"bedroom":"heat","living":"off","study":"cool"}
        self.assertTrue(opposing_allowed("bedroom","sleep","study",modes,zones,self.topology))
        self.assertTrue(opposing_allowed("bedroom","sleep","study",modes,dict(zones,office=zone("cool")),self.topology))
        self.assertFalse(opposing_allowed("bedroom","sleep","study",modes,zones,self.topology,{"study"}))
        self.assertFalse(opposing_allowed("bedroom","sleep","study",modes,dict(zones,office=zone("heat")),self.topology))
        self.assertFalse(opposing_allowed("bedroom","sleep","living",dict(modes,living="cool"),zones,self.topology))
        self.assertFalse(opposing_allowed("bedroom","sleep","study",modes,zones,disabled))

    def test_independent_lock_groups_prevent_living_hold_from_locking_study(self):
        self.scene(bed=("off",24,24.0,8),lounge=("off",24,24.0,8),study=("off",24,25.2,8))
        self.h.update_state(holds={"living":"fixture_hold"})
        state=self.qualify()
        self.assertEqual((state["commands"][-1]["room"],state["commands"][-1]["value"],state["commands"][-1]["purpose"]),
                         ("study","cool","energy_start"))

    def test_orphaned_legacy_lock_group_hold_fails_closed_across_controller_and_learning(self):
        import house_dispatch
        import steady_learning

        self.scene(bed=("off",24,24.0,8),lounge=("off",24,24.0,8),study=("off",24,25.2,8))
        self.h.update_state(holds={"living_study":"伴侣回报超时或与指令不一致，已暂停复发"})
        state=self.qualify()
        self.assertEqual(state["commands"],[])
        self.assertEqual(self.h.calls,[])
        self.assertIn("living_study",state["holds"])

        readings={room: pilot.room_advice(room,self.h.live[room]["signature"][0],offsets=self.h.live[room]["offsets"],
                                          feedback=self.h.live[room],house_since=0) for room in self.rooms}
        gate=house_dispatch.final_gate(("study","mode","cool","energy_start"),self.h.now,self.h.live,readings,
                                       set(self.rooms),state,self.rooms,topology=self.topology,trace=self.trace())
        self.assertEqual(gate,"存在未归属当前锁组的暂停记录，已暂停发令")

        virtual={"state":"auto","shared_attrs":json.dumps({"preset_mode":"标准"})}
        self.assertIsNone(steady_learning.learning_active(
            {"start":1,"holds":state["holds"],"manual_holds":{},"isolated_rooms":[]},
            "study",virtual,100,lock_group="study",active_lock_groups={"bedroom","living","study"}))

    def test_orphaned_transition_group_still_supports_initial_safety_easing_and_cleanup(self):
        self.scene(bed=("off",24,24.0,8),lounge=("heat",28,24.0,300),study=("off",24,24.0,8))
        self.h.update_state(transitions={
            "living_study": {
                "id": self.h.now - 10,
                "mode": "heat",
                "ready_at": self.h.now - 1,
                "members": {"living": {"phase": "initial", "target": 24.0, "control": {"zone": "lounge", "target": 24.0}}},
            }
        })
        state=self.run_cycle(20)
        self.assertEqual((state["commands"][-1]["room"],state["commands"][-1]["value"],state["commands"][-1]["purpose"]),
                         ("living",24,"initial_safety_easing"))
        self.assertEqual(state["commands"][-1]["transaction"],self.h.now - 30)

    def test_shadow_helpers_stop_coupling_living_and_study_when_sensors_are_independent(self):
        import cadence
        import service
        import steady_learning

        self.assertEqual(service.shared_sensor_groups(self.rooms),())
        self.assertEqual(service.independent_temperature_rooms(self.rooms),["bedroom","living","study"])
        self.assertEqual(service.shared_sensor_groups(self.legacy_rooms),(("living","study"),))
        self.assertEqual(service.independent_temperature_rooms(self.legacy_rooms),["bedroom","living"])

        proposals={
            "living":{"mode":"cool","source_fresh":True,"send_after":100,"hypothetical_send":True,"reason":"ok"},
            "study":{"mode":"cool","source_fresh":True,"send_after":120,"hypothetical_send":True,"reason":"ok"},
        }
        service.coordinate(proposals,self.rooms)
        self.assertTrue(proposals["living"]["hypothetical_send"])
        self.assertTrue(proposals["study"]["hypothetical_send"])

        service.coordinate(proposals,self.legacy_rooms)
        self.assertTrue(proposals["living"]["hypothetical_send"])
        self.assertFalse(proposals["study"]["hypothetical_send"])
        self.assertIn("客厅与书房",proposals["study"]["reason"])

        custom_rooms={
            "bedroom":{"name":"Bedroom","temperature":"sensor.shared_bs"},
            "living":{"name":"Living room","temperature":"sensor.living_only"},
            "study":{"name":"Study","temperature":"sensor.shared_bs"},
        }
        custom_proposals={
            "bedroom":{"mode":"cool","source_fresh":True,"send_after":100,"hypothetical_send":True,"reason":"ok"},
            "study":{"mode":"cool","source_fresh":True,"send_after":120,"hypothetical_send":True,"reason":"ok"},
        }
        service.coordinate(custom_proposals,custom_rooms)
        self.assertFalse(custom_proposals["study"]["hypothetical_send"])
        self.assertIn("Bedroom与Study",custom_proposals["study"]["reason"])

        with TemporaryDirectory() as tmp:
            journal=Path(tmp)
            cadence.save_receipt(journal,"living",100,"accepted",101)
            beeps=cadence.latest_beeps(self.h.db,200,journal,shared_groups=())
            self.assertIn("living",beeps)
            self.assertNotIn("study",beeps)

            # Without topology.json, room_lock_groups must still match continuous_pilot.group() ("living_study")
            # even when living and study use independent temperature sensors.
            fake_rooms_path=journal/"rooms.json"
            with patch.object(service,"CONFIG",fake_rooms_path):
                fallback_groups=service.room_lock_groups(self.rooms)
            self.assertEqual(fallback_groups,{"bedroom":"bedroom","living":"living_study","study":"living_study"})

            # With topology.json present, room_lock_groups uses each actuator's configured lock_group.
            (journal/"topology.json").write_bytes(THREE_ZONE_EXAMPLE.read_bytes())
            with patch.object(service,"CONFIG",fake_rooms_path):
                topo_groups=service.room_lock_groups(self.rooms)
            self.assertEqual(topo_groups,{"bedroom":"bedroom","living":"living","study":"study"})

        session={"start":1,"holds":{"living":"fixture"},"manual_holds":{},"isolated_rooms":[]}
        virtual={"state":"auto","shared_attrs":json.dumps({"preset_mode":"标准"})}
        self.assertIsNone(steady_learning.learning_active(session,"living",virtual,100,lock_group="living"))
        self.assertEqual(steady_learning.learning_active(session,"study",virtual,100,lock_group="study"),1)
        legacy_session={"start":1,"holds":{"living_study":"fixture"},"manual_holds":{},"isolated_rooms":[]}
        self.assertIsNone(steady_learning.learning_active(legacy_session,"study",virtual,100,lock_group=fallback_groups["study"]))


class LearnedResponseAndReversalTests(unittest.TestCase):
    topology={"actuators":{"living":{"zone":"lounge"}},"zone_versions":{"lounge":"v1"}}

    def learn(self, local, to, delta, *, output=True, since=100, changed=0, version="v1"):
        from zone_control import learn_home_response
        topology=dict(self.topology,zone_versions={"lounge":version})
        zones={"lounge":{"quality":"fresh","recent_trend":{"delta":delta,"from":to-300,"to":to,"reports":2}}}
        readings={"living":{"power_evidence":{"bands":{"above_low":{"since":0},"high":{"since":since}}}}}
        live={"living":{"adapter":{"last_mode_change":changed}}}
        return learn_home_response(local,topology,zones,{"living":"cool"},{"living":output},readings,live)

    def test_home_response_learns_once_per_report_while_the_unit_runs(self):
        local={}
        self.assertEqual(self.learn(local,700,-0.8)["living"]["cool"],{"definition":"v1","rate":0.8,"samples":1,"at":700})
        self.learn(local,700,-0.2)
        self.assertEqual(local["home_response"]["living"]["cool"]["samples"],1)
        self.assertEqual(self.learn(local,1000,-0.6)["living"]["cool"]["rate"],0.7)
        # Fan-only idling has output above the off level but no stretch above the running threshold.
        for kwargs in ({"output":False},{"since":1100},{"since":None},{"changed":1100}):
            with self.subTest(**kwargs):
                self.assertEqual(self.learn(local,1300,-2.0,**kwargs)["living"]["cool"]["samples"],2)
        self.assertEqual(self.learn(local,1300,-0.3,version="v2")["living"]["cool"],
                         {"definition":"v2","rate":0.3,"samples":1,"at":1300})

    def test_home_response_from_another_zone_definition_is_discarded_while_stopped(self):
        from zone_control import home_headroom
        from house_policy import POLICY
        local={"home_response":{"living":{"cool":{"definition":"v1","rate":0.1,"samples":5,"at":700},
                                          "heat":{"definition":"v2","rate":0.2,"samples":4,"at":600}},
                                "removed_unit":{"cool":{"definition":"v1","rate":0.1,"samples":5,"at":700}}}}
        learned=self.learn(local,1000,-0.5,output=False,version="v2")
        self.assertEqual(learned,{"living":{"heat":{"definition":"v2","rate":0.2,"samples":4,"at":600}}})
        zone={"measured":24.6,"target":24,"response_trend":None,"recent_trend":None}
        self.assertFalse(home_headroom(zone,"cool",False,learned.get("living"),POLICY))
        self.assertEqual(self.learn(local,1300,-0.5,output=False,version="v3"),{})

    def test_recent_slope_uses_the_latest_pair_of_five_minute_reports(self):
        from zone_control import recent_slope
        from house_policy import POLICY
        # Lounge reports of 2026-11-29 02:17:30, 02:22:26 and 02:27:24 (+08).
        points=[[0,24.8],[296,24.9],[594,24.5]]
        slope=recent_slope(points,640,POLICY)
        self.assertEqual((slope["from"],slope["to"]),(296,594))
        self.assertAlmostEqual(slope["delta"],-0.4*600/298)
        self.assertIsNone(recent_slope([[0,24.8],[200,24.9]],210,POLICY))
        self.assertIsNone(recent_slope(points,594+POLICY["sparse_report_age_seconds"]+1,POLICY))
        self.assertIsNone(recent_slope([[0,24.8],[2000,24.5]],2010,POLICY))

    def test_home_headroom_uses_trajectory_when_running_and_learned_response_when_stopped(self):
        from zone_control import home_headroom
        from house_policy import POLICY
        zone={"measured":24.5,"target":24,"response_trend":None,"recent_trend":{"delta":-0.4}}
        self.assertTrue(home_headroom(zone,"cool",True,None,POLICY))
        self.assertFalse(home_headroom(dict(zone,recent_trend={"delta":-0.8}),"cool",True,None,POLICY))
        learned=lambda rate, samples=3: {"cool":{"rate":rate,"samples":samples}}
        self.assertFalse(home_headroom(zone,"cool",False,None,POLICY))
        self.assertFalse(home_headroom(zone,"cool",False,learned(0.1,2),POLICY))
        self.assertTrue(home_headroom(zone,"cool",False,learned(0.3),POLICY))
        self.assertFalse(home_headroom(zone,"cool",False,learned(0.4),POLICY))
        self.assertFalse(home_headroom(dict(zone,measured=23.5),"heat",False,learned(0.4),POLICY))

    def test_home_headroom_counts_the_coast_after_the_unit_stops(self):
        from zone_control import home_headroom
        from house_policy import POLICY
        zone={"measured":24.5,"target":24,"response_trend":None,"recent_trend":{"delta":-0.4}}
        learned={"cool":{"rate":0.3,"samples":3}}
        self.assertTrue(home_headroom(zone,"cool",True,None,POLICY,0.1))
        self.assertFalse(home_headroom(zone,"cool",True,None,POLICY,0.2))
        self.assertTrue(home_headroom(zone,"cool",False,learned,POLICY,0.0))
        self.assertFalse(home_headroom(zone,"cool",False,learned,POLICY,0.1))

    def test_reversal_needs_post_stop_evidence_that_doubles_with_recent_reversals(self):
        from zone_control import reversal_wait, reversals
        from house_policy import POLICY
        start=lambda value, at, target=24: {"room":"living","status":"proxy_echo","kind":"mode","value":value,
                                            "proxy_at":at,"target_at_send":target}
        commands=[start("heat",0),start("cool",1000),start("cool",2000),start("heat",3000),
                  dict(start("cool",3500),status="unconfirmed"),dict(start("heat",3600),room="study")]
        self.assertEqual(reversals(commands,"living",0),2)
        self.assertEqual(reversals(commands,"living",2500),1)
        trace={"zones":{"lounge":{"qualified":True,"direction":"cool","evidence_from":20000,"target":24,"at":21400}},
               "action_scopes":{"living":{"zone":"lounge"}}}
        parked={"off_at":20300,"mode":"heat"}
        waiting="等待停机后重新确认的反向需求"
        once=[start("heat",15000),start("cool",16000)]
        thrice=[start("cool",14000),start("heat",15000),start("cool",16000),start("heat",17000)]
        retargeted=[start("heat",15000),start("cool",16000),start("heat",19000,target=23)]
        unknown=[start("heat",15000),start("cool",16000),start("heat",19000,target=None)]
        for history, now, expected in (([],21499,waiting),([],21500,None),
                                       (once,22699,"近期已换向 1 次，延长停机后的反向需求确认"),(once,22700,None),
                                       (thrice,23899,"近期已换向 3 次，延长停机后的反向需求确认"),(thrice,23900,None),
                                       ([start("heat",1000),start("cool",2000)],21500,None),(retargeted,21500,None),
                                       (unknown,21500,"近期已换向 2 次，延长停机后的反向需求确认")):
            with self.subTest(history=len(history),now=now):
                self.assertEqual(reversal_wait("living","cool",24,parked,now,{"commands":history},trace,self.topology,POLICY),
                                 expected)
        # A zone target taken from another source (an entity, or a shared zone) is not a retargeting.
        shared=dict(trace,zones={"lounge":dict(trace["zones"]["lounge"],target=25)})
        self.assertEqual(reversal_wait("living","cool",24,parked,22699,{"commands":once},shared,self.topology,POLICY),
                         "近期已换向 1 次，延长停机后的反向需求确认")
        self.assertEqual(reversal_wait("living","cool",None,parked,22699,{"commands":once},trace,self.topology,POLICY),
                         "近期已换向 1 次，延长停机后的反向需求确认")
        for zone in ({"qualified":False,"direction":"cool","evidence_from":20000,"target":24,"at":21400},
                     {"qualified":True,"direction":"heat","evidence_from":20000,"target":24,"at":21400},
                     {"qualified":True,"direction":"cool","evidence_from":20000,"target":24,"at":20200}):
            with self.subTest(zone=zone):
                self.assertEqual(reversal_wait("living","cool",24,parked,30000,{"commands":[]},
                                               dict(trace,zones={"lounge":zone}),self.topology,POLICY),waiting)


if __name__=="__main__":
    unittest.main()
