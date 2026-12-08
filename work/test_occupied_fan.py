from datetime import datetime, timezone
from unittest import TestCase
from unittest.mock import patch

import test_cascade_control as base
from presence_control import fan_quiet, presence

pilot = base.pilot


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


class TestPresence(TestCase):
    def test_no_vacancy_from_unavailable_pir_or_interrupted_polls(self):
        topology = {"zones": {"z": {"occupancy": ["o"]}}, "sensors": {"o": {"entity": "e", "kind": "mmwave"}}}
        state = {}
        def read(t, marker, reported=None):
            return presence("z", topology, {"e": {"state": marker, "last_changed": iso(0),
                                                     "last_reported": iso(t if reported is None else reported)}}, state, t)
        for t in range(0, 1800, 60):
            self.assertEqual(read(t, "off"), "unknown")
        self.assertEqual(read(1800, "off"), "vacant")
        self.assertEqual(read(1860, "on"), "occupied")
        self.assertEqual(read(1920, "unavailable"), "unknown")
        self.assertEqual(read(2000, "off"), "unknown")
        self.assertEqual(read(4000, "off"), "unknown")
        topology["sensors"]["o"]["kind"] = "pir"
        self.assertEqual(read(9000, "on", 0), "unknown")
        for t in range(0, 2000, 60):
            self.assertEqual(read(t, "off"), "unknown")

    def test_stateful_detectors_need_no_heartbeat_and_vacancy_restarts_after_gap(self):
        for kind in ("mmwave", "combined"):
            with self.subTest(kind=kind):
                topology = {"zones": {"z": {"occupancy": ["o"]}},
                            "sensors": {"o": {"entity": "e", "kind": kind}}}
                memory = {}
                def read(t, state, changed=0):
                    row = {"state": state, "last_changed": iso(changed),
                           "last_reported": iso(changed)}
                    return presence("z", topology, {"e": row}, memory, t)
                self.assertEqual(read(10 * 3600, "on"), "occupied")
                for t in range(10 * 3600, 10 * 3600 + 1800, 60):
                    self.assertEqual(read(t, "off"), "unknown")
                self.assertEqual(read(10 * 3600 + 1800, "off"), "vacant")
                self.assertEqual(read(10 * 3600 + 1860, "unavailable"), "unknown")
                self.assertEqual(presence("z", topology, {}, memory, 10 * 3600 + 1870), "unknown")
                self.assertEqual(read(10 * 3600 + 1920, "off"), "unknown")
                self.assertEqual(read(10 * 3600 + 1930, "on"), "occupied")

    def test_fan_power_needs_contiguous_reports_after_switch(self):
        v = {"power_context": "meter", "adapter": {"power": 31, "from_power_s": 0}}
        reports = [(t, 31) for t in range(300, 601, 60)]
        r = {"power_evidence": {"context": "meter", "last_report": 600}, "live_power_reports": reports}
        self.assertTrue(fan_quiet(600, v, r, {}, pilot.POLICY, 300, after=300))
        self.assertFalse(fan_quiet(600, v, r, {}, pilot.POLICY, 300, after=301))
        r["live_power_reports"] = [reports[0], reports[-1]]
        self.assertFalse(fan_quiet(600, v, r, {}, pilot.POLICY, 300, after=300))
        r["live_power_reports"] = [*reports[:2], (420, 150), *reports[3:]]
        self.assertFalse(fan_quiet(600, v, r, {}, pilot.POLICY, 300, after=300))


class TestFanCycle(TestCase):
    def setUp(self):
        self.c = base.CascadeControlTests()
        self.addCleanup(self.c.doCleanups)
        self.c.setUp()
        raw = self.c.raw_topology
        raw["occupied_fan"] = True
        raw["sensors"]["occupancy_fixture"] = {"role": "occupancy", "kind": "mmwave", "entity": "binary_sensor.example_bed"}
        raw["zones"]["sleep"]["occupancy"] = ["occupancy_fixture"]
        self.c.topology = base.configure(raw, self.c.rooms)
        self.enterContext(patch.object(pilot, "TOPOLOGY", self.c.topology))
        self.h = self.c.h
        self.signal = "on"
        self.enterContext(patch.object(pilot, "extra_inputs", side_effect=lambda *_: {
            "binary_sensor.example_bed": {"state": self.signal, "last_changed": iso(0), "last_reported": iso(self.h.now)}
        }))
        self.proof = self.enterContext(patch("presence_control.fan_quiet", return_value=True))

    def scene(self, **kwargs):
        self.c.scene(**kwargs)
        for v in self.h.live.values():
            v["adapter"]["modes"].append("fan_only")
            v["adapter"]["fan_modes"] = ["auto", "低"]

    def test_peer_risk_is_diagnostic_not_an_action(self):
        self.scene(bed=("off", 24, 23.2, 1), lounge=("cool", 24, 24.0, 140), study=("cool", 25, 24.0, 140))
        self.signal = "unavailable"
        state = self.c.run_cycle(200, bed=23.2, lounge=24.0, study=24.0)
        self.assertTrue(any(x["reason"] == "peer_comfort_risk" for x in self.c.trace()["risks"]["living"]))
        self.assertEqual(state["commands"], [])

    def test_occupied_starts_fan_and_selects_low_after_echo(self):
        self.scene()
        state = self.c.run_cycle()
        self.assertEqual(self.c.commands(state), [("bedroom", "occupied_fan", "fan_only")])
        state = self.c.run_cycle(20)
        self.assertEqual(state["commands"][0]["status"], "proxy_echo")
        self.assertEqual(self.c.commands(state)[-1], ("bedroom", "occupied_fan_low", "低"))
        self.signal = "unavailable"
        state = self.c.run_cycle(20, powers={"bedroom": 31})
        self.assertEqual(state["commands"][-1]["status"], "proxy_echo")
        self.assertEqual(len(state["commands"]), 2)

    def test_manual_off_does_not_restart(self):
        self.scene(bed=("cool", 25, 24.0, 32))
        self.h.snapshot()
        v = self.h.live["bedroom"]
        v["signature"] = ("off", None, "auto", *v["signature"][3:])
        v["adapter"].update(mode="off", setpoint=None, power=1, last_mode_change=self.h.now)
        state = self.c.run_cycle(20)
        self.assertTrue(state["manual_off"]["bedroom"])
        state = self.c.run_cycle(7500)
        self.assertEqual(state["commands"], [])

    def test_opposite_handoff_still_issues_physical_stop(self):
        self.c.set_opposite(False)
        self.scene(bed=("off", 24, 23.1, 1), study=("cool", 25, 24.0, 140))
        self.h.park("bedroom", previous="heat", ago=4000)
        self.signal = "unavailable"
        self.c.run_cycle(bed=23.1, lounge=24.0, study=24.0, powers={"study": 140})
        self.c.run_cycle(60, bed=23.1, lounge=24.0, study=24.0, powers={"study": 140})
        state = self.c.run_cycle(360, bed=23.1, lounge=24.0, study=24.0, powers={"study": 140})
        self.assertIn(("study", "cascade_handoff_off", "off"), self.c.commands(state))

    def test_same_mode_restart_needs_fan_low_power_evidence(self):
        self.scene(bed=("cool", 25, 24.0, 32))
        self.c.run_cycle()
        self.c.run_cycle(200)
        self.assertEqual(self.h.live["bedroom"]["adapter"]["mode"], "fan_only")
        self.proof.return_value = False
        for i in range(4):
            state = self.c.run_cycle(360, bed=25.0, powers={"bedroom": 32})
        self.assertNotIn(("bedroom", "energy_start", "cool"), self.c.commands(state))
        self.proof.return_value = True
        state = self.c.run_cycle(20, bed=25.0)
        self.assertIn(("bedroom", "energy_start", "cool"), self.c.commands(state))

    def test_vacancy_ends_fan_only_after_dwell(self):
        self.scene()
        self.c.run_cycle()
        self.c.run_cycle(20)
        self.c.run_cycle(20, powers={"bedroom": 31})
        self.signal = "off"
        for i in range(30):
            state = self.c.run_cycle(60, powers={"bedroom": 31})
        self.assertNotIn(("bedroom", "vacant_fan_off", "off"), self.c.commands(state))
        state = self.c.run_cycle(60, powers={"bedroom": 31})
        self.assertIn(("bedroom", "vacant_fan_off", "off"), self.c.commands(state))

    def enable_setback(self):
        self.c.raw_topology["vacant_tracking_band_c"] = 1.5
        configured = base.configure(self.c.raw_topology, self.c.rooms)
        self.assertEqual(self.c.topology["action_versions"], configured["action_versions"])
        self.enterContext(patch.object(pilot, "TOPOLOGY", configured))
        self.presence = "vacant"
        self.enterContext(patch.object(base.cascade_control, "presence",
            side_effect=lambda z, *_: self.presence if z == "sleep" else "unknown"))

    def test_vacancy_band_preserves_target_and_allows_recovery_outside(self):
        self.enable_setback()
        self.scene(bed=("off", 25, 25.5, 1))
        self.c.run_cycle(bed=25.5)
        state = self.c.run_cycle(360, bed=25.5)
        self.assertEqual(state["commands"], [])
        self.assertEqual(self.c.trace()["zones"]["sleep"]["target"], 24.0)
        self.assertEqual(self.c.trace()["action_scopes"]["bedroom"]["vacant_tracking_band_c"], 1.5)
        self.c.run_cycle(360, bed=25.7)
        state = self.c.run_cycle(360, bed=25.7)
        self.assertIn(("bedroom", "energy_start", "cool"), self.c.commands(state))

    def test_occupied_or_unknown_restores_normal_band(self):
        for returned in ("occupied", "unknown"):
            with self.subTest(returned=returned):
                if not hasattr(self, "presence"):
                    self.enable_setback()
                self.presence = "vacant"
                self.h.journal.unlink(missing_ok=True)
                self.h.calls.clear()
                self.h.now = base.fixture.NOW
                self.scene(bed=("off", 25, 24.9, 1))
                self.c.run_cycle(bed=24.9)
                self.c.run_cycle(360, bed=24.9)
                self.presence = returned
                state = self.c.run_cycle(360, bed=24.9)
                self.assertNotIn("vacant_tracking_band_c", self.c.trace()["action_scopes"]["bedroom"])
                self.assertIn(("bedroom", "energy_start", "cool"), self.c.commands(state))

    def test_active_room_yields_inside_vacancy_band(self):
        self.enable_setback()
        self.scene(bed=("cool", 25, 25.1, 190))
        state = self.c.run_cycle(bed=25.1)
        self.assertIn(("bedroom", "energy_off", "off"), self.c.commands(state))
        self.assertEqual(self.c.status("bedroom"), "vacant_setback_satisfied")


    def test_unlearned_low_power_band_stops_cooling_in_fan_without_bypassing_hard_off(self):
        self.enable_setback()
        self.scene(bed=("cool", 24, 23.2, 20))
        observe = self.h.observe

        def without_model(room, **kwargs):
            observe(room, **kwargs)
            if room == "bedroom":
                with self.h.db:
                    self.h.db.execute(
                        """UPDATE decisions SET value=json_set(value,'$.model',NULL,
                        '$.reversal_low_cutoff',NULL,'$.power_evidence.bands.low',NULL) WHERE room=?""",
                        (room,),
                    )

        with patch.object(self.h, "observe", side_effect=without_model):
            # No independent sign of an active compressor, so leave the mode alone.
            state = self.c.run_cycle(bed=23.2)
            self.assertEqual(self.c.commands(state), [])
            # A reliable compressor reading is sufficient to shed cooling, even
            # while a restart from hard-off cannot yet be verified.
            state = self.c.run_cycle(60, bed=23.2, powers={"bedroom": 190})
            self.assertFalse(self.c.trace()["output_evidence"]["bedroom"])
            self.assertEqual(self.c.commands(state), [("bedroom", "occupied_fan", "fan_only")])
            for _ in range(6):
                state = self.c.run_cycle(60, bed=23.2, powers={"bedroom": 20})
            self.assertEqual(self.h.live["bedroom"]["adapter"]["mode"], "fan_only")
            self.assertEqual(self.c.commands(state), [("bedroom", "occupied_fan", "fan_only")])
