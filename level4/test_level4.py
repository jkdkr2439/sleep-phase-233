"""Structural tests, negative interventions and independent score checks."""
from mom4 import *
import judge as j
import unittest
class Night(unittest.TestCase):
    def test_inputs(self):
        a=read4("selection")
        self.assertEqual(len(a["selected"]),12)
        for k in keys:
            r=read4("input_"+k)
            self.assertEqual(sha4(D/(k+"_ref.npz")),r["ref_sha"])
            if k[-1]=="0":continue
            s=a["selected"][k]
            self.assertNotEqual(s["original"],s["t"])
            self.assertEqual(s["stage"]["sha"],sha4(D/(s["t"]+".txt")))
            self.assertIn("sub-"+RUN[k[0]][0]+"/ses-"+k[1],s["image"]["path"])
            self.assertEqual(s["volumes"],r["frames"])
            if k[-1]=="1":
                self.assertEqual(s["image"]["sha"],r["sha256"])
                self.assertEqual(sha4(D/(k+"_observations.npz")),r["obs_sha"])
                self.assertEqual(s["eligible"],r["eligible"])
            else:self.assertFalse(r["whole"])
    def test_geometry(self):
        for k in keys:
            r=read4("align_"+k);h=np.array(r["H"])
            self.assertAlmostEqual(abs(np.linalg.det(h[:3,:3])),1,places=4)
            self.assertLess(r["array_error"],5e-5)
            self.assertEqual(r["source"],read4("input_"+k)["ref_sha"])
    def test_covector(self):
        h=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        field=np.array([2.,3.,7.])
        i=np.array([1.,4.,-2.]);v=np.array([.1,.2,.3])
        self.assertAlmostEqual(field@(h@(i+v))-field@(h@i),field@h@v)
    def test_history(self):
        old=read4("audit57")["rows"]
        self.assertEqual(sum(r['scores'] for r in old.values()),72)
        self.assertLess(max(r["max_error"] for r in old.values()),1e-8)
    def test_moments(self):
        for k in keys:
            if k[-1]=="2":continue
            r=j.m(k)
            self.assertGreater(min(r['min_gap']),10)
            self.assertGreater(min(r["idx"]),15)
            self.assertGreater(r["usable_cells"],0)
            self.assertLess(r["brute_relative_error"],1e-8)
            for key,a in r["stats"].items():
                S=np.array(a)
                self.assertTrue(np.isfinite(S).all())
                self.assertTrue(np.all(S[:,:,2]**2<=S[:,:,0]*S[:,:,1]+1e-7))
                self.assertTrue(np.all(S[:,:,0]==S[:,:1,0]))
                np.testing.assert_allclose(S[:,r["names"].index("aligned_"+k)],S[:,r["names"].index("raw_"+k)])
    def test_held_targets(self):
        # Modify every other recipient except A1, recompute A1's transfer row.
        prior=j.m
        original=j.grid("1","0","aligned","level","source")[0]
        import copy
        def altered(k):
            rec=copy.deepcopy(prior(k))
            if k[1]=="1":
                rec['source_fit']=[[1,1,100]]*2
                for arm in rec['stats']:
                    rec['stats'][arm][1:]=[np.zeros((36,3)).tolist()]*8
            return rec
        try:
            j.m=altered
            np.testing.assert_array_equal(original,j.grid("1","0","aligned","level","source")[0])
        finally:j.m=prior
    def test_assignment(self):
        self.assertEqual(len(set(map(tuple,j.orders))),720)
        self.assertEqual(j.summary(np.ones((6,6)))["ties"],720)
        self.assertEqual(j.summary(np.eye(6))["strict_wins"],6)
        for report in ("matrices","static"):
            for key,r in read4(report)["results"].items():
                v=np.array(r["matrix"]);self.assertEqual(v.shape,(6,6))
                self.assertAlmostEqual(r["own"],np.trace(v)/6)
                self.assertAlmostEqual(r["wrong"],v[~np.eye(6,dtype=bool)].mean())
                self.assertEqual(r["rank"],1+sum(np.trace(v[:,p])/6>r["own"]+1e-12 for p in j.orders))
    def test_permutations(self):
        import csv
        with (P/"permutations.csv").open() as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),720);self.assertEqual(rows[0]["assignment"],K)
        for key,v in rows[0].items():
            if key!="assignment":self.assertAlmostEqual(float(v),read4("matrices")["results"][key]["own"])
    def test_sandbox(self):
        a=read4("replay")
        self.assertEqual(len(a['rows']),14)
        for k in "01":
            records=[v for t,v in a['rows'].items() if t.startswith(k)]
            self.assertEqual(len(set(v['before_hash'] for v in records)),1)
            self.assertTrue(all(v["validation"]["accepted"] for v in records))
            self.assertEqual(json.loads(a["rows"][k+"_off"]["emitted_observation"]["readings_json"])["margin"],0.)
    def test_timescale(self):
        import scale4 as s
        data=read4("timescale")
        for k,a in data["details"].items():
            idx=np.array(j.m(k)["idx"])
            tr,te=s.split(idx)
            self.assertGreater(min(idx[te])-max(idx[tr]),10)
            self.assertGreaterEqual(min(tr),10)
            self.assertEqual(idx[te].tolist(),a['testing'])
            self.assertEqual(idx[tr].tolist(),a['training'])
            x={(r["operator"],r["span"]):r for r in data["scale"] if r["run"]==k}
            self.assertAlmostEqual(x["ref9",0]["gain"],j.source_gain(k,"level"))
            self.assertAlmostEqual(x["delta_sin",1]["gain"],j.source_gain(k,"diff"))
            for n in s.WINDOWS:
                for field in "DPC":
                    self.assertAlmostEqual(x["ref9",0][field],sum(x[t,n][field] for t in ("within","between")),places=6)
            for lag in s.LAGS:
                count=sum(int(np.all(np.diff(idx[p:p+lag+1])==1)) for p in range(len(idx)-lag))
                self.assertEqual(count,a["pairs"][str(lag)])
    def test_parts(self):
        from scale4 import chunks,parts
        starts=chunks(np.array([0,1,2,9,10,11,12,13,20]),3)
        self.assertEqual(starts.tolist(),[0,3,6,8])
        y=np.array([1,2,3,8,9,10,4,8,1],float)[:,None]
        w,b=parts(y,-2*y,starts)
        np.testing.assert_allclose(w,[12,48,-24])
        self.assertLess(b[2],0.)
    def test_chronological(self):
        a=read4("timescale")
        self.assertEqual(len(a["chronological"]),12)
        for row in a["chronological"]:
            self.assertEqual(row["source_gain"],j.source_gain(row["donor"],"level"))
            self.assertNotEqual(row["run"],row["donor"])
            for label,(train,test) in zip(("early","shift"),a["details"][row["run"]]["moments"]):
                d,p,c=test
                self.assertAlmostEqual(train[2]/train[1],row[label+"_gain"])
                for suffix,coef in [("_score",row[label+"_gain"]),("_fixed",row["source_gain"])]:
                    self.assertAlmostEqual(1-(d+p*coef**2-2*c*coef)/d,row[label+suffix])
    def test_increment_rebuild(self):
        d=read4("direct")
        inc=read4("increments")
        self.assertLess(max(d["errors"].values()),1e-12)
        self.assertEqual(len(read4("recheck")["rows"]),14)
        for row in inc["data"].values():self.assertLess(row["error"],1e-10)
        for name,r in d["results"].items():
            direction,label=name.split("_")
            a=int(label=="zero")
            raw=np.array([d["held"][i+direction[0]][a] for i in K])
            actual=1-raw[:,:,2]/raw[:,:,0]
            np.testing.assert_allclose(actual,r["matrix"])
            if not a:np.testing.assert_allclose(actual,inc["results"][direction+"_sin_delta_source"]["matrix"],atol=1e-10,rtol=0)
    def test_increment_ranks(self):
        import csv
        with (P/"increments_assignments.csv").open() as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),720)
        for key,r in read4("increments")["results"].items():
            v=np.array(r["matrix"])
            expected=[np.mean([v[i,K.index(x)] for i,x in enumerate(row["order"])]) for row in rows]
            np.testing.assert_allclose([float(row[key]) for row in rows],expected)
            self.assertEqual(r["rank"],1+sum(x>r["own"]+1e-12 for x in expected))
    def test_frame_control(self):
        rows=read4("frames")["rows"]
        self.assertEqual(len(rows),144)
        for r in rows:
            self.assertGreater(r["cells"],100)
            if r["pair"]=="02":
                self.assertAlmostEqual(r["header_mm"],0.)
                self.assertAlmostEqual(r["array"],r["header"])
    def test_identity(self):
        from increments4 import responses
        u=np.array([[.1,-3.0],[.2,3.0]])
        a,_=responses(u,np.array([0]))
        b,_=responses(u+np.pi,np.array([0]))
        np.testing.assert_allclose(a[0],-b[0])
        np.testing.assert_allclose(a[1:],b[1:])
    def test_files(self):
        lines=(P/"SHA256SUMS").read_text().splitlines()
        self.assertEqual({s.split()[1] for s in lines},{x.name for x in P.iterdir() if x.suffix in ('.json','.png','.csv')})
        for line in lines:
            digest,name=line.split()
            b=(P/name).read_bytes()
            self.assertEqual(hashlib.sha256(b if name.endswith(".png") else b.replace(b"\r\n",b"\n")).hexdigest(),digest,name)
if __name__=="__main__":unittest.main(verbosity=2)
