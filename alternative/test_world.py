"""Local regression checks on the evidence and independent physical identities."""
import unittest,hashlib,csv
from geometry import perfect,exact,load,OUT,ROOT,skills,integrate,AMP,M1,GAMMA,np
from physics import forward
class Study(unittest.TestCase):
    def test_receipts(self):
        rows=(OUT/"SHA256SUMS").read_text().splitlines()
        self.assertEqual({s.split()[1] for s in rows},{f.name for f in OUT.iterdir() if f.suffix in (".csv",".json",".png")})
        for row in rows:
            digest,name=row.split()
            data=(OUT/name).read_bytes()
            self.assertEqual(hashlib.sha256(data if name.endswith(".png") else data.replace(b"\r\n",b"\n")).hexdigest(),digest,name)
    def test_recompute(self):
        rec=load("physics")
        b=load("branches")
        self.assertEqual(rec["replayed"],5)
        for name,s in rec["observations"].items():
            self.assertEqual(forward(name),s)
            self.assertTrue(b[name]["validation"]["accepted"])
        self.assertEqual(rec["proposed"]["available"]["status"],"UNKNOWN")
        self.assertEqual(rec["proposed"]["added"]["choice"]["separated_pairs"],3)
    def test_gradient_units_and_sign(self):
        t=np.linspace(-.2,.2,9)
        # z(x,t)=-x sin(theta(t)). arcsin gives exact constant z-velocity per x.
        for a in [0,AMP,-AMP]:
            got=integrate(lambda u:np.arcsin(a*u),t,16)
            np.testing.assert_allclose(got,-GAMMA*M1*a,atol=2e-13)
        s=load("physics")["observations"]
        self.assertEqual(s["normal"]["phase_at_t0_mrad"],-s["reverse"]["phase_at_t0_mrad"])
        self.assertEqual(s["balanced"]["peak_abs_lr_mrad"],0)
        self.assertGreater(s["balanced"]["emf_peak_uV"],0)
        self.assertEqual(s["delay"]["strongest_negative_lag_ms"],100)
    def test_derangements(self):
        self.assertEqual(exact(),load("robust")["exact"])
        full=perfect()
        self.assertEqual(len({r["order"] for r in full}),9)
        for a,b in zip(full,load("geometry")["perfect"]):
            self.assertTrue(all(i!=v for i,v in enumerate(a["order"])))
            self.assertEqual(a["corrected"],b["corrected"])
            self.assertGreater(a["raw"],.88)
        np.testing.assert_allclose(sorted(a["corrected"] for a in full),[-1]*4+[0]*4+[1],atol=1e-12)
    def test_measures(self):
        x=np.arange(100).reshape(20,5)
        self.assertEqual(skills(x,x+np.arange(5))["skill"],1)
        self.assertAlmostEqual(skills(x,-x)["skill"],-3)
        scores=[load("score_"+k) for k in "ABCDEF"]
        self.assertEqual(sum(s["samples"] for s in scores),1779)
        self.assertEqual(sum(s["pairs"] for s in scores),1767)
        for s in scores:
            r=s["signals"]
            self.assertAlmostEqual(r["front"]["beta"]-r["back_projection"]["beta"],r["residual"]["beta"])
            self.assertGreater(s["spatial"]["skill"],0)
            self.assertNotEqual(r["front"]["abs_peak_ms"],0)
            self.assertLess(s["blocked"]["combined"]["transported"],0)
        self.assertEqual([s["run"] for s in scores if s["strict_spatial_gate"]],list("CDF"))
    def test_physical_transfer(self):
        for k,g in load("geometry")["rows"].items():
            self.assertLess(g["max_d_slope_rad_m"],1e-9)
            self.assertLess(g["sine_score"]["skill"],0)
            self.assertAlmostEqual(g["optimistic_skill"],g["sine_score"]["correlation"]**2)
            self.assertLess(g["optimistic_skill"],.006)
            self.assertLess(abs(g["slow"]["adjusted"]["measured_eeg_r"]),.034)
            self.assertLess(load("pulse_"+k)["template_residual_identity"],1e-7)
    def test_swaps(self):
        with (OUT/"swaps.csv").open() as f:sw=list(csv.DictReader(f))
        self.assertEqual(len(sw),26)
        self.assertEqual([sum(abs(float(x[c]))<=.05 for x in sw) for c in ("C38_clean","C40_clean","C42_clean")],[7,11,10])
        for row in sw:
            val=load("geometry")["rows"][row["run"]]["slow"]["adjusted"]["swap_ratio"][int(row["schedule"])-1]
            self.assertEqual(float(row["C42_clean"]),val)
        self.assertEqual([x["run"] for x in sw if x["schedule"]=="1" and int(x["hit"])],["F"])
    def test_awake(self):
        a=load("awake")
        self.assertEqual(a["train_volumes"]+a["held_volumes"],875)
        self.assertEqual(a["n_events"]["O"][1],67)
        self.assertEqual(len(a["outcomes"]),3)
        self.assertTrue(all(x>10*y for x,y in a["first16_spatial_coherence"]))
        self.assertLess(abs(a["magnitude_test_late_pct"]),.001)
        self.assertLess(a["skill_vs_temporal_mean"]["te_ratio"][2],0)
if __name__=="__main__":unittest.main(verbosity=2)
