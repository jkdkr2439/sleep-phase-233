"""Run with python -B audit/test_audit.py from the repository root."""
import unittest
from outputs import *
from branch import recode,TAU,CUTS
from held import decide
from predict import folds
from sensors import align
class Verification(unittest.TestCase):
    def test_receipts(self):
        entries=read("identity")["entries"]+read("held_identity")["entries"]
        measured=[e for e in entries if e["group"]!="documentation"]
        self.assertEqual(len(set(e["source_path"] for e in measured)),54)
        self.assertTrue(all(e["full_match"] and e["remote_sha256"]==e["local_sha256"] and
                            e["remote_bytes"]==e["local_bytes"] for e in entries))
        self.assertEqual(sum(e["local_bytes"] for e in measured),8651069305)
    def test_replay(self):
        r=read("replay")
        self.assertTrue(r["all_equal"])
        self.assertEqual(sum(sum(a.values()) for a in r["same_arrays"].values()),24)
        self.assertEqual(len(r["same_results"]),13)
    def test_timing(self):
        for k in "ABCDEF":
            s,_=packets(k)
            self.assertEqual(s["clock"]["used"],"ANALOG")
            self.assertLess(s["clock"]["late_max_ms"],5)
            self.assertEqual(s["headers"]["complex"]["axis"],0)
            self.assertEqual(s["headers"]["magnitude"]["axis"],3)
            with np.load(DATA/f"{k}.npz") as d, np.load(DATA/f"{k}_sensors.npz") as u:
                keep=d["lab"]>0
                for j,z in enumerate(range(12,38)):
                    sample=d["r"]+((z//2)+(25 if z%2==0 else 0))*15+9
                    np.testing.assert_allclose(u["eeg"][:,j],d["x"][sample],atol=1e-12)
                bad={"MRTRIGGER":np.zeros(10),"ANALOG":np.zeros(10)}
                with self.assertRaises(ValueError):align(k,d,bad)
                i=np.flatnonzero(keep[1:]&keep[:-1])+1
                splits=list(folds(i))
                np.testing.assert_array_equal(np.concatenate([v for t,v in splits]),np.arange(len(i)))
                self.assertTrue(all(np.min(abs(i[t,None]-i[v]))>10 for t,v in splits))
    def test_held(self):
        h=read("held_decision")
        for k in "EF":self.assertEqual(h["runs"][k],decide(*packets(k)))
        self.assertFalse(h["both_E1"])
        self.assertFalse(h["both_E2"])
    def test_branch(self):
        phi=np.array([3.12,-3.12,.02,-.02])
        w=np.array([.5,.5,-.5,-.5])
        observed,err=recode(phi,w)
        self.assertLess(err,1e-12)
        for c,a in zip(np.deg2rad(CUTS),observed):
            direct=c+np.mod(phi-c,TAU)
            self.assertAlmostEqual(a,w@direct)
            np.testing.assert_allclose(np.exp(1j*direct),np.exp(1j*phi),atol=1e-12)
        for k in "DEF":
            d=read("branch_"+k)
            u,m=packets(k)
            self.assertLess(d["max_unit_complex_diff"],1e-12)
            self.assertLess(d["max_direct_check_error"],1e-10)
            self.assertAlmostEqual(d["arithmetic_phase_r"][0],u["variants"]["echo"]["phase_r"])
            self.assertAlmostEqual(d["arithmetic_prediction_skill"][0],m["models"]["phys"]["skill"][0])
    def test_component_sum(self):
        for k,v in read("diagnostic").items():
            self.assertAlmostEqual(v["phase_change_corr"],v["predicted_over_baseline_component"]+v["residual_component"])
            self.assertAlmostEqual(v["recomputed_skill"],packets(k)[1]["models"]["phys"]["skill"][0])
    def test_pairing(self):
        for k in "ABCD":
            d=read("geometry_"+k)
            self.assertGreater(d["reconstruction"]["r_q05_median_q95"][1],d["next_volume_control"]["r_q05_median_q95"][1])
            self.assertTrue(all(0<q["squared_weight_fraction"]<1 for q in d["slice_metrics"]))
if __name__=="__main__":unittest.main(verbosity=2)
