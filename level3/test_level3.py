import unittest
from replay import *
from shared import ranks
class Study(unittest.TestCase):
    def test_hashes(self):
        items=(P/'SHA256SUMS').read_text().splitlines()
        self.assertEqual({s.split()[1] for s in items},{x.name for x in P.iterdir() if x.suffix in ('.json','.png','.csv')})
        for item in items:
            digest,name=item.split()
            b=(P/name).read_bytes()
            self.assertEqual(hashlib.sha256(b if name.endswith(".png") else b.replace(b"\r\n",b"\n")).hexdigest(),digest,name)
    def test_anatomy(self):
        for k in KEYS:
            r=read("reg_"+k)
            self.assertGreater(r["fraction_valid"],.98)
            for row in r['source']['files']:
                self.assertIn('/ses-1/' if k=="D" else '/ses-2/',row["url"])
                self.assertEqual(sha(D/row["name"]),row["sha256"])
            for q in r["align"].values():
                self.assertFalse(q["flag"])
                self.assertGreater(q["MI_after"],max(q["wrong_shift_MI"]))
            self.assertLess(read("front_"+k)["error"],1e-7)
    def test_flux(self):
        a=np.ones((6,7,8));a[:,1,3]=0
        for cc in [True,False]:
            v,r=loops(a,cc)
            self.assertEqual(abs(v).max(),1)
            self.assertTrue(np.all(v[a==0]==0))
            self.assertLess(r["net_vertical"],1e-10)
        for k in KEYS:
            for v in read("forward_"+k)["conservation"].values():
                for n in ["fluid","tissue"]:
                    self.assertLess(v[n]["unscaled_divergence"],1e-12)
                    self.assertLess(v[n]["net_vertical"],1e-9)
    def test_law(self):
        h=np.arange(12).reshape(3,4)*.01
        f=np.linspace(0,1,4)
        a=np.array([1.,2.,.2,-1.])
        t=np.arange(3)*.001
        z=mix(h,f,a,a,t,t)
        np.testing.assert_allclose(abs(z),1)
        np.testing.assert_allclose(z.conj(),mix(h,f,a,a,t,t,-1))
        np.testing.assert_allclose(mix(h,f,a,-a,t,t,0),1)
        np.testing.assert_allclose(flank(.1,.2),-flank(.1,-.2))
        np.testing.assert_allclose(flank(.1,.2),-flank(.1,.2)[::-1])
        np.testing.assert_allclose(flank(.1,0.),0)
    def test_sandbox(self):
        a=read("replay")
        self.assertEqual(a["decision"]["choice"]["separated_pairs"],5)
        self.assertEqual(sum(map(len,a["receipts"].values())),36)
        for k,rows in a["receipts"].items():
            self.assertEqual(len({w["before_hash"] for w in rows.values()}),1)
            self.assertTrue(all(w["validation"]["accepted"] for w in rows.values()))
            self.assertEqual(json.loads(rows["off"]["emitted_observation"]["readings_json"])["rms"],0.)
    def test_held(self):
        for k in KEYS:
            row=read("fit_"+k)
            self.assertGreater(min(t["min_gap"] for t in row["splits"]),10)
            self.assertEqual(sum(t["test"] for t in row["splits"]),read("front_"+k)["frames"])
            d=read("split_"+k)
            self.assertEqual(d["prediction_delta_under_held_response_change"],0)
            self.assertGreater(min(d["scores"][k]["side"]),0)
            self.assertNotIn(k,read("transfer3")["rows"][k]["train"])
            for r in [row["coarse"],d["scores"]]:
                for q in r.values():
                    self.assertAlmostEqual(q["skill"],1-np.sum(q["loss"])/np.sum(r["mean"]["loss"]))
    def test_reference_ranks(self):
        for key,row in read("common").items():
            a=np.array(row["matrix"])
            self.assertTrue(np.all(np.isfinite(a)))
            self.assertEqual(ranks(a),row["all"])
            self.assertEqual(row["all"]["count"],720)
            self.assertEqual(row["no_D"]["count"],120)
        for k in KEYS:
            for row in read("shared_"+k)["scores"].values():
                v=np.array(row["moments"])
                coeff=v[:,0,2]/v[:,0,1]
                np.testing.assert_allclose(row["gains"],coeff)
                d,h,c=v[:,1].T
                self.assertAlmostEqual(1-(d+coeff**2*h-2*coeff*c).sum()/d.sum(),row["skill"])
    def test_signed_failure(self):
        for k in KEYS:
            r=read("forward_"+k)["metrics"]
            self.assertLess(r[k]["skill"],0)
            self.assertLess(read("tail")["rows"][k]["skill"],0)
            self.assertAlmostEqual(r["rigid"]["skill"],g.load("geometry")["rows"][k]["sine_score"]["skill"])
            self.assertGreater(r[k]["skill"],r["rigid"]["skill"])
    def test_walls(self):
        for k in KEYS:
            r=read("boundary_"+k)
            self.assertEqual(sum(s["pairs"] for s in r["slices"]),r["pairs"])
            self.assertEqual(r["opposed"],r["matched"]+r["opposite"])
            self.assertEqual(read("advect_"+k)["cells"],r["cells"])
if __name__=="__main__":unittest.main(verbosity=2)
