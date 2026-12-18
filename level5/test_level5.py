"""Run Early while acquiring. Run the full suite after sealing results."""
from judge5 import *
import unittest,copy,math
class Early(unittest.TestCase):
    def test_selection(self):
        q=read("selection")
        self.assertFalse({r["sub"] for r in selected.values()} & set(q["old"]))
        self.assertEqual(len(q["subjects"]),len(q["excluded"])+len(persons))
        self.assertEqual(len(set(r["image"]["sha"] for r in selected.values())),len(runs))
        self.assertEqual(len(persons),6)
        for k,r in selected.items():
            pool=[v for v in q["candidates"] if v["sub"]==r["sub"] and v["ses"]==k[-1] and v.get("adjacent",0)>0]
            ok=[v for v in pool if v["eligible"]>=120]
            if not ok:ok=[v for v in pool if v["eligible"]==max(u["eligible"] for u in pool)]
            self.assertEqual(r,min(ok,key=lambda v:(v["image"]["size"],v["t"])))
            self.assertEqual(r["code"]+r["ses"],k)
            self.assertIn("sub-"+r["sub"]+"/ses-"+r["ses"]+"/func-complex/",r["image"]["path"])
        for r in q["candidates"]:self.assertEqual(sha4(D/(r["t"]+".txt")),r["stage"]["sha"])
    def test_history(self):
        r=read("historical")
        self.assertEqual(r["comparisons"],72)
        self.assertEqual(r["previous"],sha4("level4/evidence/direct.json"))
        for c in r["checks"].values():self.assertLess(c["max_delta"],1e-10)
    def test_gate_falsifiers(self):
        z={"B":dict(own=.1,margin=.1,min_drop=.01),"map_swap":dict(margin=.1,min_drop=.01),"shift":dict(own=-1)}
        self.assertTrue(all(gate5(z).values()))
        for arm,criteria in z.items():
            for crit in criteria:
                t=copy.deepcopy(z);t[arm][crit]=0. if arm!="shift" else .1
                self.assertFalse(all(gate5(t).values()))
    def test_negative_assignment(self):
        for y,n in [(np.ones((6,6)),720),(np.eye(6),1)]:
            r,_=stats5(y,persons)
            self.assertEqual(r["ties"],n)
        r,_=stats5(np.roll(np.eye(6),1,axis=1),persons)
        self.assertLess(r["margin"],0)
        self.assertGreater(r["rank"],1)
    def test_algebra(self):
        x=np.array([[-1.,0.,2.],[4.,2.,3.]])
        w=np.arange(24,dtype=float).reshape(2,3,4)
        y=np.arange(8,dtype=float).reshape(2,4)
        for g in (-.4,0,.25):
            q=skill(moment(x,y,w),g)
            np.testing.assert_allclose(q,[1-np.sum((y-g*x@v)**2)/np.sum(y*y) for v in w])
    def test_rotation(self):
        t=np.array([[3.,1.],[-3.,1.3],[.1,1.5]])
        z=np.exp(1j*(t+np.array([1.02,-7.])))
        np.testing.assert_allclose((z[1:]*z[:-1].conj()).imag,np.sin(np.diff(t,axis=0)))
        self.assertGreater(np.max(abs(np.diff(np.sin(t),axis=0)-np.diff(np.sin(t+np.pi),axis=0))),.1)
class Results(unittest.TestCase):
    def test_sources(self):
        for k in runs:
            i=bind(k)
            q=read("input_"+k)
            for suffix,key in [("_ref.npz","ref_sha"),("_observations.npz","obs_sha")]:
                self.assertEqual(sha4(D/(k+suffix)),q[key])
            y=read("mom_"+k)
            self.assertEqual(i.tolist(),y["idx"])
            self.assertEqual(int(sum(np.diff(i)==1)),y["pairs"])
            self.assertGreater(y["cells"],0)
            self.assertLess(y["brute_error"],1e-8)
    def test_geometry(self):
        for k in runs:
            x=read("align_"+k)
            self.assertEqual(x["anchor"],persons[0]+"2")
            self.assertLess(x["array_error"],5e-5)
            self.assertAlmostEqual(np.linalg.det(np.array(x["H"])[:3,:3]),1,places=4)
            self.assertEqual(x["source"],read("input_"+k)["ref_sha"])
    def test_binding(self):
        v=read("verdict")
        self.assertEqual(v["lock"],sha4("level5/LOCK.md"))
        for k in runs:
            self.assertEqual(v["data"][k],sha4(P/("mom_"+k+".json")))
            q=read("mom_"+k)
            h=np.array(q["held"])
            self.assertTrue(np.isfinite(h).all())
            self.assertTrue(np.all(h[:,:,0]==h[:,:1,0]))
            self.assertTrue(np.all(h[:,:,2]**2<=h[:,:,0]*h[:,:,1]+1e-8))
    def test_no_target_gain(self):
        v={k:read("mom_"+k) for k in runs}
        for src,dst in ("12","21"):
            changed=copy.deepcopy(v)
            for i in persons:changed[i+dst]["native"]=[[1,1,-123.]]*3
            for mode in MODES:
                np.testing.assert_array_equal(matrix(v,src,dst,mode),matrix(changed,src,dst,mode))
            for k in runs:changed[k]["native"]=[[1,1,-123.]]*3
            np.testing.assert_array_equal(matrix(v,src,dst,"fixed"),matrix(changed,src,dst,"fixed"))
    def test_gate(self):
        v=read("verdict");r=v["results"]
        ok=True
        for t in ("1to2_","2to1_"):
            q=r[t+"B"];b=r[t+"map_swap"];h=r[t+"shift"]
            ok &= min(q["own"],q["own"]-q["wrong"],b["own"]-b["wrong"],q["own"]-h["own"])>EPS
            for v0 in (q,b):
                for i,k in enumerate(persons):
                    x=np.delete(np.delete(np.array(v0["matrix"]),i,0),i,1)
                    margin=np.trace(x)/len(x)-x[~np.eye(len(x),dtype=bool)].mean()
                    self.assertAlmostEqual(v0["drop"][k],margin)
                    ok &= margin>EPS
            for mode in ("gain_swap","map_swap"):
                np.testing.assert_allclose(np.diag(q["matrix"]),np.diag(r[t+mode]["matrix"]))
        self.assertEqual(bool(ok),v["passed"])
    def test_direct(self):
        v=read("direct")
        self.assertLess(max(v["errors"].values()),1e-12)
        for key,x in v["checks"].items():
            t=key[3];j=int(key.endswith("_B"))
            raw=np.array([v["held"][p+t][j] for p in persons])
            np.testing.assert_allclose(1-raw[:,:,2]/raw[:,:,0],read("verdict")["results"][key]["matrix"],atol=1e-10,rtol=0)
    def test_permutations(self):
        with (P/"assignments.csv").open() as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(set(row["order"] for row in rows)),math.factorial(len(persons)))
        for key,x in read("verdict")["results"].items():
            a=x["matrix"]
            b=[sum(a[i][persons.index(k)] for i,k in enumerate(row["order"]))/len(persons) for row in rows]
            np.testing.assert_allclose([float(y[key]) for y in rows],b)
            self.assertEqual(x["rank"],1+sum(t>x["own"]+EPS for t in b))
    def test_replay(self):
        a=read("replay")["rows"]
        self.assertEqual(len(a),20)
        for t in "12":
            self.assertEqual(len(set(r["before_hash"] for k,r in a.items() if k.startswith(t))),1)
            self.assertEqual(json.loads(a[t+"_off"]["emitted_observation"]["readings_json"])["margin"],0)
        self.assertTrue(all(x["validation"]["accepted"] for x in a.values()))
    def test_static(self):
        a=read("static")
        self.assertGreater(a["cells"],1000)
        for r in a["results"].values():
            x=np.array(r["matrix"])
            self.assertLess(abs(x).max(),1+EPS)
            self.assertAlmostEqual(r["own"],np.diag(x).mean())
    def test_posthoc(self):
        with (P/"diagnostic.csv").open() as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),len(runs))
        for r in rows:
            k=r["person"]+r["direction"][-1]
            a=read("mom_"+k)
            d,p,c=np.array(a["held"][0]).T
            g=c/p
            v=1-(d-2*g*c+g*g*p)/d
            i=persons.index(k[0])
            self.assertAlmostEqual(float(r["same_map_ceiling"]),v[i])
            self.assertAlmostEqual(float(r["most_favorable_donor_ceiling"]),v.max())
            self.assertAlmostEqual(float(r["gain_loss"])+float(r["own"]),v[i])
            self.assertEqual(r["donor"],a["donors"][int(v.argmax())])
    def test_manifest(self):
        files=(P/"SHA256SUMS").read_text().splitlines()
        self.assertEqual({x.split()[1] for x in files},{p.name for p in P.iterdir() if p.suffix in (".json",".csv",".png")})
        for line in files:
            h,name=line.split()
            b=(P/name).read_bytes()
            self.assertEqual(hashlib.sha256(b if name.endswith(".png") else b.replace(b"\r\n",b"\n")).hexdigest(),h)
    def test_timing(self):
        q=read("timing")["rows"]
        self.assertEqual([r["run"] for r in q if r["delta"]],["L2"])
        a=read("sensitivity")
        z=a["L2_interior"]
        base=set(z["idx"])
        self.assertEqual(z["pair_start"],[i for i in sorted(base) if {i-1,i,i+1,i+2}<=base])
        self.assertEqual(len(a["removed"])+z["pairs"],read("mom_L2")["pairs"])
        for k,r in a["five_person_records"].items():
            self.assertNotEqual(k[0],"L")
            self.assertFalse(any(t.startswith("L") for t in r["donors"]))
            self.assertEqual(len(r["source_support"]),20)
            np.testing.assert_allclose(r["native"],read("mom_"+k)["native"])
            self.assertGreaterEqual(r["cells"],read("mom_"+k)["cells"])
    def test_joint(self):
        q=read("joint")["results"];v=read("verdict")["results"]
        for key,z in q.items():
            a=np.array(v["1to2_"+key]["matrix"]);b=np.array(v["2to1_"+key]["matrix"])
            np.testing.assert_allclose(z["matrix"],(a+b.T)/2)
            self.assertAlmostEqual(z["margin"],(v["1to2_"+key]["margin"]+v["2to1_"+key]["margin"])/2)
if __name__=="__main__":unittest.main(verbosity=2)
