"""Checks runnable from tracked receipts, including the recorded order of Git seals."""
import unittest,csv
from audit8 import *
v=read("verdict")
group=v["group"]
class TestEvidence(unittest.TestCase):
    def test_hashes(self):
        entries={s[66:]:s[:64] for s in (P/"SHA256SUMS").read_text().splitlines()}
        self.assertEqual(entries,{f.name:(sha4(f) if f.suffix==".png" else digest(f)) for f in P.iterdir() if f.suffix in (".csv",".json",".png")})
        for path,h in read("sealed")["code"].items():self.assertEqual(h,digest(path))
    def test_links(self):
        for name,field in [("sealed","strict"),("conditional","secondary")]:
            self.assertEqual(v[field],digest(P/(name+".json")))
        for name in ("independent","replay"):
            self.assertEqual(read(name)["source"],digest(P/"verdict.json"))
        self.assertEqual(read("independent")["shifts"],digest(P/"shifts.csv"))
        self.assertEqual(read("conditional")["raw"],digest(P/"full.json"))
        for k,r in read("selection")["chosen"].items():
            self.assertEqual(read("full")["hashes"][k]["image"],r["sources"]["image"]["sha"])
    def test_history(self):
        def commit(name):
            return subprocess.check_output(["git","log","--diff-filter=A","-1","--format=%H","--","level8/evidence/"+name+".json"],text=True).strip()
        history=[commit(s) for s in ["selection","forecasts","sealed","full","conditional","verdict"]]
        self.assertEqual(history[-2],v["precommit"])
        self.assertEqual(len(set(history)),len(history))
        for u,b in zip(history,history[1:]):subprocess.check_call(["git","merge-base","--is-ancestor",u,b])
        times=[read("selection")["end"],read("forecasts")["start"],read("local")["end"],read("sealed")["utc"],read("full")["start"],read("full")["end"],read("conditional")["start"],read("conditional")["end"],v["start"],v["end"],read("independent")["start"]]
        self.assertEqual(times,sorted(times))
    def test_identity(self):
        self.assertEqual([r["person"] for r in v["rows"]],list("NOP"))
        self.assertEqual(sum(r["pairs"] for r in v["rows"]),550)
        self.assertFalse(set(read("selection")["used"])&set(IDS.values()))
        for r,a,l in zip(v["rows"],read("forecasts")["rows"],read("local")["rows"],strict=True):
            self.assertEqual(r["person"],a["person"])
            self.assertEqual(r["cells"]*r["pairs"],read("transport_"+r["person"])["samples"])
            for name,ref in (("plain",a["nominal"]),("motion",a["expected"]),("local",l["expected"])):
                self.assertAlmostEqual(r["metrics"][name]["beta"],ref,places=13)
    def test_aggregate(self):
        self.assertEqual(aggregate(v["rows"]),group)
        for k in ("primary","secondary"):
            self.assertEqual(all(group[k].values()),group[k+"_pass"])
    def test_sign(self):
        for r in v["rows"]:
            for key in ("motion","transport"):
                a=r["metrics"][key];b=r["metrics"][key+"_reverse"]
                self.assertAlmostEqual(a["skill"]+b["skill"],-2*a["power"]/a["energy"],places=13)
                self.assertEqual(a["beta"],-b["beta"])
                self.assertAlmostEqual(a["power"],r["metrics"][key+"_shift"]["power"],places=10)
    def test_fft(self):
        for n in (5,12,27):
            x=np.arange(n*6).reshape(n,6)
            y=np.sin(x);z=np.cos(x*.3)
            s=shifted(y,z)
            np.testing.assert_allclose(s,[stats(y,np.roll(z,j,0))["skill"] for j in range(n)],atol=1e-12)
    def test_ranks(self):
        with (P/"shifts.csv").open() as f:rr=list(csv.DictReader(f))
        self.assertEqual(len(rr),2200)
        for a,r in zip(read("independent")["rows"],v["rows"]):
            self.assertLess(a["max_skill_error"],EPS)
            for k,h in a["ranks"].items():
                v0=[z for z in rr if z["mode"]==k and z["person"]==r["person"]]
                self.assertEqual([int(z["roll_rows"]) for z in v0],list(range(r["pairs"])))
                s=np.array([float(z["skill"]) for z in v0])
                self.assertAlmostEqual(s[0],r["metrics"][k]["skill"],places=12)
                self.assertEqual(1+sum(s>s[0]+EPS),h["rank"])
    def test_exploratory(self):
        from split8 import components
        a=read("split")
        self.assertTrue(a["exploratory"])
        for k,value in components().items():self.assertEqual(a[k],value)
        for name,b in a["bias"].items():
            self.assertAlmostEqual(b["mean_squared"],b["squared_mean"]+b["centered"],places=20)
        for r in a["rows"]:
            self.assertAlmostEqual(r["left"],r["residual"]-r["motion"],places=14)
            self.assertAlmostEqual(r["parallel"]+r["orthogonal"],r["extra"],places=14)
    def test_pete(self):
        info=read("replay");self.assertEqual(len(info["cases"]),33)
        for r in v["rows"]:
            for k in ["off",*r["metrics"]]:
                row=info["cases"][r["person"]+"_"+k]
                self.assertTrue(row["validation"]["accepted"])
                d=json.loads(row["emitted_observation"]["readings_json"])
                self.assertAlmostEqual(d["skill"],0 if k=="off" else r["metrics"][k]["skill"],places=12)
        self.assertEqual(info["tests"]["single"]["status"],"UNKNOWN")
if __name__=="__main__":unittest.main(verbosity=2)
