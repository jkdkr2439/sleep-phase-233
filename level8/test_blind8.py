"""Guards, synthetic tests and replay of only the sealed pre-outcome inputs."""
import unittest,io
from unittest.mock import patch
import score8 as sc
import transport8 as tr
import predict8 as pr
from predict8 import *
class Blind(unittest.TestCase):
    def test_no_overlap(self):
        r=read("selection");used=set(r["used"])
        self.assertEqual(len(used),12)
        self.assertFalse(used.intersection(IDS.values()))
        self.assertEqual(len(set(v["sub"] for v in r["chosen"].values())),3)
        for k,v in r["chosen"].items():
            self.assertEqual(v["sub"],IDS[k])
            candidates=[t for t in r["rows"] if t["k"]==k and t.get("pairs",0)]
            pick=min(candidates,key=lambda u:(max(0,120-u["eligible"]),u["size"],u["t"]))
            self.assertEqual(pick["t"],v["t"])
    def test_clock(self):
        for k,r in read("selection")["chosen"].items():
            n=reference(k)[0];ns,idx,p,peak,times=clock(k,r,n)
            self.assertEqual(n,ns);self.assertTrue((idx>=16).all())
            self.assertTrue(np.all(idx[p+1]-idx[p]==1))
            self.assertLessEqual(abs(times[5]).max(),peak)
    def test_ledger(self):
        s=tr.gate()
        self.assertTrue(s["all_targets_absent"])
        self.assertEqual(s["prior"],subprocess.check_output(["git","log","-1","--format=%P","--","level8/evidence/sealed.json"],text=True).strip())
    def test_mutation(self):
        s=read("sealed");s["ledger"]="not the seal"
        with patch.object(tr,"read",return_value=s):
            with self.assertRaises(ValueError):tr.gate()
    def test_no_target_read(self):
        f=io.BytesIO(b"h"*352+b"\0"*(VOL*16)+b"x"*100)
        class Guard(io.BytesIO):
            def read(self,n=-1):
                if n<0 or self.tell()+n>352+16*VOL:raise ValueError("leak")
                return super().read(n)
        with patch.object(pr.gzip,"open",return_value=Guard(f.getvalue())),patch.object(extract,"header",return_value=(19,None)):
            self.assertEqual(reference("M")[0],19)
    def test_magnitude_phase_invariant(self):
        full=np.zeros((24,72,96),bool);full[0,0,0]=True
        a=dict(frames=18,prefix_raw=hashlib.sha256(b"\0"*(16*VOL)).hexdigest())
        def get(z):
            stream=io.BytesIO(b"h"*352+b"\0"*(VOL*16)+np.full(2*VOL//8,z,dtype="<c8").tobytes())
            with patch.object(tr.gzip,"open",return_value=stream),patch.object(extract,"header",return_value=(18,None)):
                return tr.amplitude(None,a,np.array([16,17]),full)
        np.testing.assert_array_equal(get(3+4j),get(-4+3j))
        np.testing.assert_array_equal(get(-3-4j),np.array([[5.],[5.]]))
    def test_predictions(self):
        for a in read("forecasts")["rows"]:
            d=tr.load_forecast(a)
            self.assertEqual(d["est"].shape,(a["pairs"],a["cells"]))
            self.assertEqual(a["fixed_gain"],prior()[1])
            self.assertEqual(a["nominal"],prior()[0])
            for v in a["receipt"].values():
                self.assertLess(abs(v["gap"]),1e-10);self.assertLess(v["divergence"],1e-8)
            t=d["t"][d["obs"]];j=np.where(d["obs"])[0]
            h=d["x"][5][:,j]*t
            self.assertAlmostEqual(np.mean(h*h),1.)
            self.assertAlmostEqual(np.mean(d["est"]*h),a["expected"])
            np.testing.assert_allclose(d["plain"],h*prior()[0])
    def test_projection(self):
        X=np.c_[np.ones(12),np.arange(12),np.arange(12)**2]
        q=np.linalg.qr(X)[0]
        z=np.sin(X[:,1])[None,:]
        np.testing.assert_allclose(deplane(z,q),deplane(z+X[:,2],q),atol=1e-11)
    def test_nulls(self):
        y=np.arange(20.).reshape(4,5)
        self.assertEqual(sc.stats(y,y)["skill"],1)
        self.assertEqual(sc.stats(y,-y)["skill"],-3)
        self.assertEqual(sc.stats(y,0*y)["skill"],0)
    def test_local(self):
        for v in read("local")["rows"]:
            self.assertEqual(sha4(D/(v["person"]+"_local.npy")),v["sha"])
            self.assertTrue(all(x["unscaled_divergence"]<1e-12 for x in v["loops"]))
if __name__=="__main__":unittest.main(verbosity=2)
