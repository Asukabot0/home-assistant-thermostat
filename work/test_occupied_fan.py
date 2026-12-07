from datetime import datetime, timezone
from unittest import TestCase
from unittest.mock import patch

import test_cascade_control as base
from presence_control import fan_quiet, presence

pilot = base.pilot


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


class TestPresence(TestCase):
    def test_no_vacancy_from_unavailable_pir_stale_or_interrupted_polls(self):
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
        self.assertEqual(read(9000, "on", 0), "unknown")
        topology["sensors"]["o"]["kind"] = "pir"
        for t in range(0, 2000, 60):
            self.assertEqual(read(t, "off"), "unknown")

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
