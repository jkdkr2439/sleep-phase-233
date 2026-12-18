import unittest
from model6 import *
import identity6 as ident
from figure6 import digest
from boundary6 import solve,project
from audit6 import all_offsets
from bridge6 import pooled
class Challenge(unittest.TestCase):
    def test_seal(self):
        d={f.name:digest(f) for f in P.iterdir() if f.suffix in (".png",".csv",".json")}
        self.assertEqual(d,{line[66:]:line[:64] for line in (P/"SHA256SUMS").read_text().splitlines()})
    def test_parent(self):
        self.assertEqual(read("boundary")["parent"],sha("level4/evidence/direct.json"))
        self.assertEqual(read("return")["base"],sha(P/"boundary.json"))
        for k,v in read("replay")["inputs"].items():self.assertEqual(sha(P/(k+".json")),v)
    def test_geometry(self):
        f,v,u,h=geometry()
        self.assertTrue(np.all(np.sign(v)==np.sign(u)))
        np.testing.assert_allclose(f[:,:,2],np.broadcast_to(u/np.maximum(1,u*u+h*h),v.shape))
        self.assertGreater(np.linalg.norm(f[:,:,2]-v),.1)
    def test_model(self):
        a=simulate()
        self.assertEqual(sum(a["gates"].values()),8)
        self.assertEqual(len(a["swaps"]),30)
        self.assertLess(a["swap_abs_mean"],.15)
        self.assertGreater(a["abs_mag_max"],0)
        self.assertAlmostEqual(a["half_ratio"],1.)
        self.assertTrue(all(row["passed"] for row in read("model")["layouts"]))
    def test_negatives(self):
        a=read("model")["results"]
        self.assertEqual({k for k in a if a[k]["passed"]},{"main","wide","narrow","shifted","asymmetric","rigid"})
        self.assertEqual(a["delay"]["peak"],200)
        self.assertAlmostEqual(a["repeat"]["swap_abs_mean"],1.)
        self.assertAlmostEqual(a["reverse"]["beta"],-a["main"]["beta"])
        self.assertFalse(a["swap_map"]["gates"]["map"])
        self.assertEqual(a["off"]["abs_phase_max_rad"],0)
    def test_identity(self):
        r=ident.periodic(17)
        self.assertLess(r["complex_error"],1e-12)
        self.assertGreater(r["reverse_separation_rad"],.01)
    def test_rank(self):
        q=ident.design()
        for row in q.values():
            a=np.array(row["normalized"])
            self.assertEqual(row["rank"],1+int(abs(np.linalg.det(a))>1e-10))
        self.assertGreater(q["near"]["condition"],400)
        self.assertAlmostEqual(q["reverse"]["condition"],1.)
        b=np.array([[1.,1.],[1.,-1.]])
        np.testing.assert_allclose(b@b.T,2*np.eye(2))
    def test_pulses(self):
        a=read("identity")["finite"]
        self.assertLess(a["base"]["quad_error"],1e-11)
        self.assertLess(a["base"]["rel_error"],2e-8)
        self.assertTrue(a["base"]["analysis"]["passed"])
        for x in ("off","balanced","reverse"):self.assertFalse(a[x]["analysis"]["passed"])
        np.testing.assert_allclose(ident.finite(wave()[:1],16),-ident.finite(wave()[:1],16,-1))
    def test_ledger(self):
        a=read("bridge")
        self.assertEqual(sum(t["pairs"] for t in a["run"]),1767)
        self.assertEqual([len(t["pins"]["matching"]) for t in a["run"]],[5,5,1,5,5,5])
        self.assertLess(max(abs(t["c74_delta"]) for t in a["run"]),1e-13)
        for t in a["run"]:
            v=t["observed_data"]
            for k in ("lagged","halves","swapped"):
                np.testing.assert_allclose(np.add(v["transport"][k],v["residual"][k]),v["observed"][k],atol=1e-12)
    def test_bridge(self):
        a=read("bridge")
        self.assertFalse(a["passed"])
        for key,peak in [("observed",-400),("transport",-500)]:
            q=pooled(a["run"],"observed_data",key)
            self.assertEqual(q["peak"],peak)
            self.assertFalse(q["pass_timing"])
        self.assertEqual(a["attenuated"],6)
        b=a["pooled"]["simulated_response"]
        self.assertTrue(b["aligned"]["pass_timing"])
        self.assertEqual(b["minus200"]["peak"],-200)
    def test_full_rotation(self):
        a=np.arange(42.).reshape(14,3)
        x=np.cos(a);y=np.sin(a)
        p=all_offsets(y,None,np.ones(3),[x]*6)
        v=x-x.mean(0)
        np.testing.assert_allclose(p,[np.sum(np.roll(v,i,axis=0)*y)/np.sqrt(np.sum(v*v)*x.size) for i in range(len(x))],atol=1e-14)
    def test_offsets(self):
        with (P/"offsets.csv").open() as f:rows=list(csv.DictReader(f))
        for k in read("audit")["results"]:
            y=[r for r in rows if r["control"]==k]
            q=read("audit")["results"][k]["pooled"]
            self.assertEqual(q["n"],len(y))
            self.assertEqual(q["attenuated"],sum(abs(float(r["before"]))>abs(float(r["after"])) for r in y))
    def test_split(self):
        a=read("split")
        v=[r["central"] for r in a["results"].values()]
        self.assertEqual(sum(r["peak"]==0 for r in v),3)
        self.assertTrue(all(r["beta"]<0 for r in v))
        self.assertEqual(sum(r["max_ratio"]<.15 for r in v),5)
        self.assertFalse(any(z["passed"] for r in a["results"].values() for z in r.values()))
        self.assertEqual([int(k) for k,v in a["angles"].items() if v["passed"]],[0,5,10,15])
    def test_engine(self):
        a=read("replay")
        self.assertEqual(len(a["rows"]),18)
        for k,row in a["rows"].items():
            self.assertEqual(row["before_hash"],a["parent"])
            z=json.loads(row["emitted_observation"]["readings_json"])
            if k in CASES:self.assertEqual(z["gates"],read("model")["results"][k]["gates"])
        self.assertEqual(a["probes"]["proportional_only"]["status"],"UNKNOWN")
        for k in ("reverse","nulled"):self.assertEqual(a["probes"][k]["choice"]["separated_pairs"],3)
    def test_primal_against_dense(self):
        z=np.array([[[1.,-1.,0.],[3.,1.,-4.]]])
        edges=np.array([(0,1),(1,2),(3,4),(4,5),(0,3),(1,4),(2,5)])
        B=np.eye(6)[edges[:,0]]-np.eye(6)[edges[:,1]]
        flow=np.linalg.lstsq(B.T,z.ravel()*.0025/.0024,rcond=None)[0]
        self.assertAlmostEqual(solve(z)[0],2*flow@flow)
        with self.assertRaises(ValueError):solve(np.ones_like(z))
    def test_dual_against_dense(self):
        u,v=np.mgrid[:6,:6].reshape(2,-1)
        X=np.c_[np.ones(36),u,v]
        y=u*v+np.cos(u)
        Q=np.eye(36)-X@np.linalg.pinv(X)
        for k in [(u<3).astype(int),2*(u<3)+(v<3)]:
            H=np.eye(max(k)+1)[k].T
            Z=np.eye(36)-np.linalg.pinv(H)@H
            out=project(X,y,k)
            fit=Q@Z@np.linalg.lstsq(Q@Z,Q@y,rcond=1e-10)[0]
            np.testing.assert_allclose(fit,out["seen"],atol=1e-11)
    def test_sealed(self):
        b=read("boundary")["rows"]
        self.assertEqual(len(b),24)
        for row in b:
            self.assertLess(row["div_over_peak"],1e-12)
            self.assertAlmostEqual(row["lost_rel"],row["seen_rel"])
            if row["mode"]=="four":self.assertGreater(row["seen_rel"],.69)
            else:self.assertLess(row["seen_rel"],1e-12)
    def test_returns(self):
        a=read("return")["rows"]
        self.assertEqual(len(a),12)
        for r in a:
            self.assertEqual(r["blocked"],0)
            self.assertLess(r["div_over_peak"],1e-12)
            self.assertEqual(r["unseen_peak_ratio"]>1,r["returns"]=="one")
if __name__=="__main__":unittest.main(verbosity=2)
