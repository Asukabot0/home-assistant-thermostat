"""Check what the zone controller learns online about each unit and sensor."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "home-assistant/shadow"))
from house_policy import POLICY
import zone_control


def bins(values):
    return {f"{x:.1f}": weight for x, weight in values.items()}


def rounded(side):
    return {key: round(weight, 2) for key, weight in side.items()}


class SetpointOffsetTests(unittest.TestCase):
    topology = {"actuators": {"living": {"zone": "lounge"}}, "zone_versions": {"lounge": "v1"}}

    def observe(self, local, now, *, watts, setting=26, measured=24.0, mode="cool", report=None, version="v1"):
        live = {"living": {"adapter": {"mode": mode, "setpoint": setting, "power": watts, "from_power_s": 10,
                                       "power_report_at": now-10 if report is None else report, "last_mode_change": 0},
                           "power_context": ["meter", 1]}}
        readings = {"living": {"reversal_low_cutoff": 8, "power_evidence": {
            "context": ["meter", 1], "last_report": now-10, "bands": {"high": {"threshold": 176}}}}}
        zones = {"lounge": {"measured": measured, "target": 24, "quality": "fresh"}}
        topology = dict(self.topology, zone_versions={"lounge": version})
        return zone_control.learn_setpoint_offset(local, topology, zones, live, readings, now)["living"]["modes"]

    def test_settled_running_and_fan_idle_reports_are_binned_once_per_power_report(self):
        local = {}
        self.assertEqual(self.observe(local, 1000, watts=500), {})
        # A report taken before the setting settled does not count when a later poll reuses it.
        self.assertEqual(self.observe(local, 1305, watts=500, report=1250), {})
        self.assertEqual(self.observe(local, 1310, watts=500, report=1300)["cool"]["run"], {"2.0": 1})
        self.assertEqual(self.observe(local, 1320, watts=500, report=1300)["cool"]["run"], {"2.0": 1})
        for watts, report in ((5, 1350), (150, 1410)):
            with self.subTest(watts=watts):
                entry = self.observe(local, report+10, watts=watts, report=report)["cool"]
                self.assertEqual((entry["run"], entry["idle"]), ({"2.0": 1}, {}))
        self.assertEqual(self.observe(local, 1480, watts=90, measured=23.5, report=1470)["cool"]["idle"], {"2.5": 1})
        self.assertEqual(rounded(self.observe(local, 1540, watts=500, setting=25, report=1530)["cool"]["run"]), {"2.0": 1})
        self.assertEqual(rounded(self.observe(local, 1850, watts=500, setting=25, report=1840)["cool"]["run"]),
                         {"2.0": 1, "1.0": 1})

    def test_estimate_needs_agreement_and_bounds_from_running_reports_alone(self):
        estimate = zone_control.offset_estimate
        # Bedroom cooling, 11-27 to 11-29 (+08): still running 1.5℃ above the zone, idle from 2.5℃.
        bedroom = estimate({"run": bins({-0.5: 10, 1.0: 20, 1.5: 5}), "idle": bins({2.5: 7, 3.1: 15})}, "cool")
        self.assertEqual((bedroom["offset"], bedroom["low"], bedroom["high"], bedroom["bound"], bedroom["contradiction"]),
                         (2.0, 1.5, 2.5, 1.5, 0.0))
        # Living cooling: hardly ever idle, so only a bound; four reports at 0.3℃ and above are not enough for it.
        living = estimate({"run": bins({-1.3: 30, 0.3: 3, 1.3: 1}), "idle": bins({2.0: 2.8})}, "cool")
        self.assertEqual((living["offset"], living["bound"]), (None, -1.3))
        living = estimate({"run": bins({-1.3: 30, 0.3: 4, 1.3: 1}), "idle": bins({2.0: 2.8})}, "cool")
        self.assertEqual((living["offset"], living["bound"]), (None, 0.3))
        # Study cooling on 11-29 20:48-20:52 (+08): a ramp-down after easing to 25℃ ran at 1.1℃ for a few reports.
        study = estimate({"run": bins({-0.9: 20, 0.1: 6, 1.1: 4}), "idle": {}}, "cool")
        self.assertEqual((study["offset"], study["bound"]), (None, 0.1))
        # Bedroom heating disagreed with itself.
        mixed = estimate({"run": bins({-1.1: 10, 0.4: 10, 1.5: 10}), "idle": bins({-1.0: 5, 0.5: 5, 1.8: 5})}, "heat")
        self.assertEqual((mixed["offset"], mixed["bound"], mixed["contradiction"]), (None, None, 0.667))
        # Five of six idle reports disagree; the many running reports must not hide that.
        lopsided = estimate({"run": bins({0.0: 150}), "idle": bins({-0.5: 5, 2.0: 1})}, "cool")
        self.assertEqual((lopsided["offset"], lopsided["bound"], lopsided["contradiction"]), (None, None, 0.833))
        # Study heating on 11-29 (+08): a five-minute burst at 23℃ amid idle reports in the same bin.
        burst = estimate({"run": bins({-1.4: 4, 0.4: 7, 1.2: 3, 1.8: 5}), "idle": bins({-1.4: 3})}, "heat")
        self.assertEqual((burst["offset"], burst["bound"], burst["contradiction"]), (None, None, 0.136))
        merged = estimate({"run": {"-0.0": 3, "0.0": 4}, "idle": {}}, "cool")
        self.assertEqual((merged["evidence"], merged["bound"]), ([7, 0], 0.0))
        heating = estimate({"run": bins({1.0: 10, 2.0: 10}), "idle": bins({-0.5: 6, 0.0: 6})}, "heat")
        self.assertEqual((heating["offset"], heating["low"], heating["high"], heating["bound"]), (0.5, 0.0, 1.0, 1.0))
        scarce = estimate({"run": bins({1.0: 4}), "idle": bins({2.5: 10})}, "cool")
        self.assertEqual((scarce["offset"], scarce["bound"], scarce["evidence"]), (None, None, [4, 10]))

    def test_entries_fade_and_are_dropped_for_another_zone_definition(self):
        local = {"setpoint_offset": {"living": {"modes": {"cool": {"definition": "v1", "run": {"1.0": 8}, "idle": {}, "at": 0}}},
                                     "removed": {"modes": {}}}}
        self.assertEqual(self.observe(local, 3*86400-300, watts=500, setting=25)["cool"]["run"], {"1.0": 8})
        self.assertNotIn("removed", local["setpoint_offset"])
        self.assertEqual(self.observe(local, 3*86400, watts=500, setting=25, report=3*86400)["cool"]["run"], {"1.0": 5})
        fresh = self.observe(local, 3*86400+20, watts=500, setting=25, version="v2")["cool"]
        self.assertEqual((fresh["definition"], fresh["run"]), ("v2", {"1.0": 1}))

    def test_a_reading_just_above_the_setting_bins_with_zero(self):
        local = {}
        self.observe(local, 1000, watts=500, measured=26.03)
        self.assertEqual(self.observe(local, 1310, watts=500, measured=26.03, report=1300)["cool"]["run"], {"0.0": 1})

    def test_estimates_fade_while_no_report_qualifies(self):
        local = {"setpoint_offset": {"living": {"modes": {"cool": {
            "definition": "v1", "run": {"1.2": 10}, "idle": {"2.2": 10}, "at": 0}}}}}
        self.assertEqual(self.observe(local, 3600, watts=5)["cool"]["offset"], 1.7)

        cool = self.observe(local, 30*86400, watts=5, mode="off")["cool"]

        self.assertEqual((cool["offset"], cool["bound"], cool["run"]), (None, None, {"1.2": 10}))
        self.assertIsNone(zone_control.resting_setting("living", "cool", {"target": 24}, local))

    def test_resting_setting_from_the_offset_or_beyond_the_running_bound(self):
        def resting(entry, mode="cool", target=24):
            local = {"setpoint_offset": {"living": {"modes": {mode: entry}}}}
            return zone_control.resting_setting("living", mode, {"target": target}, local)
        self.assertAlmostEqual(resting({"offset": 1.65, "bound": 0.3}), 25.65)
        self.assertEqual(resting({"offset": None, "bound": 0.3}), 25)
        self.assertEqual(resting({"offset": None, "bound": 0.0}), 25)
        self.assertEqual(resting({"offset": None, "bound": -0.5}, "heat", 22), 21)
        # Running while the room was far off target says nothing that would allow a stronger setting.
        self.assertIsNone(resting({"offset": None, "bound": -1.1}))
        self.assertIsNone(resting({"offset": None, "bound": 1.0}, "heat", 22))
        self.assertIsNone(resting({"offset": None, "bound": 1.1}, "heat", 24))
        self.assertIsNone(resting({"offset": None, "bound": None}))
        self.assertIsNone(resting({"offset": 1.0, "bound": 0.5}, target=None))
        self.assertIsNone(zone_control.resting_setting("living", "cool", {"target": 24}, {}))


class CoastTests(unittest.TestCase):
    topology = {"actuators": {"bedroom": {"zone": "sleep", "influences": {"sleep": 1.0}},
                              "living": {"zone": "lounge", "influences": {"lounge": 1.0, "sleep": 0.35}}},
                "zone_versions": {"sleep": "v1", "lounge": "v1"}}

    def cycle(self, local, now, *, modes=None, watts=None, parked=None, points=None, actions=(), version="v1", report=None,
              changed=None):
        modes = {"bedroom": "off", "living": "off", **(modes or {})}
        watts = {"bedroom": 5, "living": 5, **(watts or {})}
        live = {room: {"adapter": {"mode": modes[room], "power": watts[room], "from_power_s": 10,
                                   **({"last_mode_change": changed} if changed is not None else {})},
                       "power_context": ["meter", 1]} for room in modes}
        readings = {room: {"power_evidence": {"context": ["meter", 1], "last_report": now-10 if report is None else report,
                                              "bands": {"high": {"threshold": 176}}}} for room in modes}
        if points is not None:
            local["trackers"] = {zone: {"points": [p for p in series if p[0] <= now]} for zone, series in points.items()}
        topology = dict(self.topology, zone_versions={"sleep": version, "lounge": version})
        return zone_control.learn_coast(local, topology, live, readings, parked or {}, list(actions), now, POLICY)

    def run_and_stop(self, local, start, after, *, unit="living", zone="lounge", reference=(100, 24.2), stop_at=150,
                     others=None):
        points = {zone: [[start+reference[0], reference[1]], *([start+400+300*i, v] for i, v in enumerate(after))]}
        running = {peer: "cool" for peer in others or {}}
        for now in (start, start+60, start+120):
            self.cycle(local, now, modes={**running, unit: "cool"}, watts={**(others or {}), unit: 600}, points=points)
        for now in range(start+200, start+stop_at+POLICY["sparse_report_age_seconds"]+101, 100):
            self.cycle(local, now, modes=running, watts=others, points=points,
                       parked={unit: {"off_at": start+stop_at, "mode": "cool"}})
        return local["coast"]

    def test_stop_from_running_records_how_far_the_zone_keeps_moving_once(self):
        local = {}
        lounge = {"lounge": [[-200, 24.4], [100, 24.2], [400, 24.0], [700, 23.9], [1000, 24.1], [1300, 23.5]]}
        for now in (0, 60, 120):
            self.cycle(local, now, modes={"living": "cool"}, watts={"living": 600}, points=lounge)
        stop = {"living": {"off_at": 150, "mode": "cool"}}
        self.assertEqual(self.cycle(local, 500, parked=stop, points=lounge)["living"]["modes"], {})

        learned = self.cycle(local, 1010, parked=stop, points=lounge)["living"]["modes"]["cool"]

        # Turned back by 0.2℃ at 1000 s, 0.3℃ past the last report before the stop.
        self.assertEqual((learned["coast"], learned["spread"], learned["samples"], learned["at"]), (0.3, 0.0, 1, 150))
        self.assertEqual(self.cycle(local, 1400, parked=stop, points=lounge)["living"]["modes"]["cool"]["samples"], 1)

    def test_window_ends_when_another_unit_starts_and_disturbed_or_unproven_stops_are_skipped(self):
        sleep = [[-900, 24.5], [100, 24.2], [400, 24.1], [700, 23.6]]
        start = {"room": "living", "kind": "mode", "value": "cool", "proxy_at": 500, "before": ["off", 26, "auto"]}
        local = {}
        for now in (0, 60, 120):
            self.cycle(local, now, modes={"bedroom": "cool"}, watts={"bedroom": 400}, points={"sleep": sleep})
        self.cycle(local, 510, modes={"living": "cool"}, parked={"bedroom": {"off_at": 150, "mode": "cool"}},
                   points={"sleep": sleep}, actions=[start])
        self.assertEqual(local["coast"]["bedroom"]["modes"]["cool"]["coast"], 0.1)

        cases = {"living ran meanwhile": dict(others={"living": 600}),
                 "switched off long after the run": dict(stop_at=900),
                 "stale reference": dict(reference=(-900, 24.5))}
        for name, case in cases.items():
            with self.subTest(name):
                local = {}
                self.run_and_stop(local, 0, [24.0, 23.9], unit="bedroom", zone="sleep", **case)
                self.assertEqual(local["coast"]["bedroom"]["modes"], {})
                self.assertEqual(local["coast"]["bedroom"]["off_at"], case.get("stop_at", 150))
        self.run_and_stop(local, 3000, [24.0, 23.9], unit="bedroom", zone="sleep", others={"living": 100})
        self.assertEqual(local["coast"]["bedroom"]["modes"]["cool"]["coast"], 0.3)

    def test_a_stop_after_easing_counts_from_the_last_running_report(self):
        # Eased at 120 s and switched off at 300 s: the zone is measured from the compressor stop.
        local = {}
        self.run_and_stop(local, 0, [24.0, 23.9], unit="bedroom", zone="sleep", stop_at=300)
        learned = local["coast"]["bedroom"]["modes"]["cool"]
        self.assertEqual((learned["coast"], learned["samples"], learned["at"]), (0.3, 1, 300))

    def test_an_eased_unit_that_keeps_its_mode_counts_from_its_compressor_stop(self):
        lounge = {"lounge": [[100, 24.2], [400, 24.0], [700, 23.9], [1000, 24.1]]}
        easing = {"room": "living", "kind": "temperature", "value": 26, "before": ["cool", 24, "auto"],
                  "proxy_at": 100, "purpose": "hold_easing"}
        for command, counted in ((easing, True), (dict(easing, value=23, purpose="zone_strengthen"), False)):
            with self.subTest(purpose=command["purpose"]):
                local = {}
                for now in (0, 60, 120):
                    self.cycle(local, now, modes={"living": "cool"}, watts={"living": 600}, points=lounge, actions=[command])
                for now in range(200, 1300, 100):
                    self.cycle(local, now, modes={"living": "cool"}, watts={"living": 6}, points=lounge, actions=[command])
                if counted:
                    learned = local["coast"]["living"]["modes"]["cool"]
                    self.assertEqual((learned["coast"], learned["samples"], learned["at"]), (0.3, 1, 110))
                    self.assertEqual(local["coast"]["living"]["counted"], 110)
                    # Switched off later, the same run is not counted again.
                    stop = {"living": {"off_at": 1250, "mode": "cool"}}
                    for now in (1300, 1400, 2400):
                        self.cycle(local, now, parked=stop, points=lounge, actions=[command])
                    self.assertEqual((local["coast"]["living"]["modes"]["cool"]["samples"], local["coast"]["living"]["off_at"]),
                                     (1, 1250))
                    self.assertNotIn("pending", local["coast"]["living"])
                else:
                    # The unit's own thermostat stopped after a strengthening, not the controller.
                    self.assertEqual(local["coast"]["living"]["modes"], {})
                    self.assertNotIn("pending", local["coast"]["living"])

    def test_restart_within_the_window_still_counts_the_reports_before_it(self):
        lounge = {"lounge": [[100, 24.2], [400, 24.0], [700, 23.6]]}
        start = {"room": "living", "kind": "mode", "value": "cool", "proxy_at": 450, "before": ["off", 26, "auto"]}
        for name, actions in (("by the controller", [start]), ("by hand", [])):
            with self.subTest(name):
                local = {}
                for now in (0, 60, 120):
                    self.cycle(local, now, modes={"living": "cool"}, watts={"living": 600}, points=lounge)
                self.cycle(local, 200, parked={"living": {"off_at": 150, "mode": "cool"}}, points=lounge)

                self.cycle(local, 460, modes={"living": "cool"}, points=lounge, actions=actions)

                self.assertEqual(local["coast"]["living"]["modes"]["cool"]["coast"], 0.2)
                self.assertNotIn("pending", local["coast"]["living"])

    def test_a_reused_running_report_does_not_extend_eligibility(self):
        lounge = {"lounge": [[100, 24.2], [400, 24.0], [700, 24.2]]}
        stop = {"living": {"off_at": 200, "mode": "cool"}}
        for last, counted in ((110, True), (0, False)):
            with self.subTest(last_running_report=last):
                local = {}
                self.cycle(local, 0, modes={"living": "cool"}, watts={"living": 600}, points=lounge, report=0)
                self.cycle(local, 115, modes={"living": "cool"}, watts={"living": 600}, points=lounge, report=last)
                self.cycle(local, 200, parked=stop, points=lounge)
                self.cycle(local, 1300, parked=stop, points=lounge)
                self.assertEqual("cool" in local["coast"]["living"]["modes"], counted)

    def test_a_peer_that_ran_during_the_window_disturbs_it_even_after_running_again(self):
        sleep = {"sleep": [[100, 24.2], [400, 23.6], [700, 23.4]]}
        stop = {"bedroom": {"off_at": 150, "mode": "cool"}}
        local = {}
        for now in (0, 60, 120):
            self.cycle(local, now, modes={"bedroom": "cool"}, watts={"bedroom": 400}, points=sleep)
        for now in (200, 260):
            self.cycle(local, now, modes={"living": "cool"}, watts={"living": 600}, parked=stop, points=sleep)
        for now in range(400, 1100, 100):
            self.cycle(local, now, parked=stop, points=sleep)

        # The living unit runs again as the window closes, replacing its earlier run.
        self.cycle(local, 1150, modes={"living": "cool"}, watts={"living": 600}, parked=stop, points=sleep)

        self.assertEqual(local["coast"]["living"]["run"][1], 1140)
        self.assertEqual((local["coast"]["bedroom"]["modes"], local["coast"]["bedroom"]["off_at"]), ({}, 150))

    def test_a_restart_by_hand_ends_the_window_when_the_mode_changed(self):
        lounge = {"lounge": [[100, 24.2], [250, 24.0], [400, 23.6]]}
        local = {}
        for now in (0, 60, 120):
            self.cycle(local, now, modes={"living": "cool"}, watts={"living": 600}, points=lounge)
        self.cycle(local, 200, parked={"living": {"off_at": 150, "mode": "cool"}}, points=lounge)

        # Restarted at 300 s, first seen running at 460 s.
        self.cycle(local, 460, modes={"living": "cool"}, points=lounge, changed=300)

        self.assertEqual(local["coast"]["living"]["modes"]["cool"]["coast"], 0.2)

    def test_a_new_zone_definition_drops_the_pending_stop(self):
        lounge = {"lounge": [[100, 24.2], [400, 23.9], [700, 23.8]]}
        stop = {"living": {"off_at": 150, "mode": "cool"}}
        local = {}
        for now in (0, 60, 120):
            self.cycle(local, now, modes={"living": "cool"}, watts={"living": 600}, points=lounge)
        self.cycle(local, 200, parked=stop, points=lounge)
        self.cycle(local, 300, parked=stop, points=lounge, version="v2")
        self.assertEqual((local["coast"]["living"].get("pending"), local["coast"]["living"]["off_at"]), (None, 150))
        self.cycle(local, 1300, parked=stop, points=lounge, version="v2")
        self.assertEqual(local["coast"]["living"]["modes"], {})

    def test_the_margin_applies_only_while_the_unit_draws_running_power(self):
        local = {"coast": {"living": {"run": ["cool", 900, 1000], "modes": {
            "cool": {"definition": "v1", "coast": 0.1, "spread": 0.1, "samples": 3, "at": 0}}}}}
        self.assertAlmostEqual(zone_control.running_coast(local, "living", "cool", 1100), 0.2)
        self.assertEqual(zone_control.running_coast(local, "living", "cool", 1200), 0.0)
        self.assertEqual(zone_control.running_coast(local, "living", "heat", 1100), 0.0)
        self.assertEqual(zone_control.running_coast(local, "bedroom", "cool", 1100), 0.0)

    def test_mean_and_spread_of_three_stops_give_the_margin(self):
        local = {}
        for start, after in ((0, [24.0, 24.2]), (2000, [24.2, 24.4]), (4000, [24.0, 23.9, 24.1])):
            self.run_and_stop(local, start, after)
        entry = local["coast"]["living"]["modes"]["cool"]
        self.assertEqual((entry["coast"], entry["spread"], entry["samples"]), (0.167, 0.2, 3))
        self.assertAlmostEqual(zone_control.coast_margin(local, "living", "cool"), 0.367)

    def test_margin_needs_three_stops_and_entries_follow_the_zone_definition(self):
        def entry(samples):
            return {"definition": "v1", "coast": 0.17, "spread": 0.11, "samples": samples, "at": 0}
        self.assertEqual(zone_control.coast_margin({"coast": {"living": {"modes": {"cool": entry(2)}}}}, "living", "cool"), 0.0)
        self.assertAlmostEqual(zone_control.coast_margin({"coast": {"living": {"modes": {"cool": entry(3)}}}}, "living", "cool"), 0.28)
        self.assertEqual(zone_control.coast_margin({}, "living", "heat"), 0.0)
        local = {"coast": {"living": {"modes": {"cool": entry(3)}}, "removed": {"modes": {"cool": entry(5)}}}}
        self.cycle(local, 0)
        self.assertEqual(local["coast"]["living"]["modes"]["cool"]["samples"], 3)
        self.assertNotIn("removed", local["coast"])
        self.cycle(local, 20, version="v2")
        self.assertEqual(local["coast"]["living"]["modes"], {})


class ReportIntervalTests(unittest.TestCase):
    topology = {"zones": {"lounge": {}, "sleep": {}}, "zone_versions": {"lounge": "v1", "sleep": "v1"}}

    def report(self, local, at, *, quality="fresh", version="v1"):
        topology = dict(self.topology, zone_versions={"lounge": version, "sleep": "v1"})
        zones = {"lounge": {"at": at, "quality": quality}, "sleep": {"at": None, "quality": "unavailable"}}
        return zone_control.learn_report_intervals(local, topology, zones)

    def test_intervals_skip_repeats_and_outages_and_restart_for_another_definition(self):
        local = {}
        # Lounge reports every 298 s, with a repeat 5 s after one report and a missed report.
        for at in (0, 298, 303, 596, 894, 894, 1192, 1788, 2086):
            learned = self.report(local, at)["lounge"]
        self.assertEqual((learned["intervals"], learned["typical"], learned["slow"]),
                         ([298, 293, 298, 298, 596, 298], 298, 596))
        self.assertNotIn("sleep", local["report_interval"])
        self.report(local, 2400, quality="stale")
        self.assertEqual(self.report(local, 9000)["lounge"]["intervals"][-1], 298)
        self.assertEqual(self.report(local, 9298)["lounge"]["intervals"][-1], 298)
        self.assertEqual(len(self.report(local, 9596)["lounge"]["intervals"]), 8)
        fresh = self.report(local, 9894, version="v2")["lounge"]
        self.assertEqual((fresh["intervals"], fresh["typical"], fresh["last"]), ([], None, 9894))

    def test_feedback_lag_and_overdue_follow_the_typical_interval(self):
        intervals = {"sleep": {"typical": 601, "slow": 899}, "lounge": {"typical": None}}
        self.assertEqual((zone_control.feedback_lag(intervals, "sleep"), zone_control.feedback_lag(intervals, "lounge"),
                          zone_control.feedback_lag(intervals, "office")), (300.5, 0, 0))
        # Office report 22 s after the study unit's 19:13 strengthening on 2026-11-28 (+08).
        action, zone = {"proxy_at": 0}, {"at": 22}
        self.assertTrue(zone_control.response_ready(600, zone, action, 600))
        self.assertFalse(zone_control.response_ready(600, zone, action, 600, 300.5))
        self.assertTrue(zone_control.response_ready(900, {"at": 622}, action, 600, 300.5))
        lounge = {"typical": 298}
        for age, quality, overdue in ((744, "fresh", False), (746, "fresh", True), (900, "stale", False)):
            with self.subTest(age=age, quality=quality):
                self.assertEqual(zone_control.report_overdue({"at": 0, "quality": quality}, lounge, age), overdue)
        self.assertFalse(zone_control.report_overdue({"at": 0, "quality": "fresh"}, None, 5000))


if __name__ == "__main__":
    unittest.main()
