import unittest,json
import numpy as np
from pilot import statistic,standardize,runs,basis,eeg_at
from extract import D,Path,stages,markers,header,gzip
from worlds import forward,Scanner,TransitionEngine,source_fingerprint,fingerprint
from transfer import compare
def saved(name):
    return json.loads(Path("results/"+name+".json").read_text())
class Tests(unittest.TestCase):
    def test_exact_shifts(self):
        rng=np.random.default_rng(3)
        x=rng.normal(size=(37,6))
        y=x*.05+rng.normal(size=x.shape)
        q=np.ones((37,1))/np.sqrt(37)
        expected=[np.mean(np.roll(standardize(x),i,axis=0)*standardize(y)) for i in range(37)]
        out=statistic(x,y,q,[np.arange(37)])
        self.assertAlmostEqual(out["r"],expected[0])
        self.assertAlmostEqual(out["shift_tail"],np.mean(np.abs(expected)>=abs(expected[0])-1e-12))
        self.assertAlmostEqual(compare(standardize(x),standardize(y),[np.arange(37)])["upper_tail"],
                               np.mean(np.array(expected)>=expected[0]-1e-12))
    def test_segments(self):
        self.assertEqual([a.tolist() for a in runs(np.array([1,0,1,1,0,1]))],[[0],[1,2],[3]])
    def test_invalid_mri(self):
        with gzip.open(D/"A.nii.gz") as f: h=bytearray(f.read(352))
        h[70]=16
        with self.assertRaises(ValueError): header(h)
    def test_invalid_sync(self):
        with self.assertRaises(ValueError):markers("A",100)
        with self.assertRaises(ValueError):stages("A",445)
    def test_nominal_time(self):
        d=dict(lab=np.array([2]),r=np.array([0]),x=np.arange(751))
        # z=12 is acquired after the odd slices. z=13 is seventh.
        self.assertTrue(np.array_equal(eeg_at(d)[0,:2],np.rint(np.array([31*.06+.018,6*.06+.018])*250)))
    def test_inputs_and_endpoints(self):
        for k in "ABCD":
            with np.load(D/f"{k}.npz") as f: d=dict(f)
            s=saved("pilot_"+k)
            keep=d["lab"]>0
            self.assertEqual(int(sum(keep)),s["n"])
            self.assertEqual(len(d["r"]),saved("qc_"+k)["volumes"])
            x=eeg_at(d)
            y=d["roi"][keep,:,0]
            r=np.mean([np.corrcoef(a,b)[0,1] for a,b in zip(x.T,y.T)])
            self.assertAlmostEqual(r,s["statistics"]["phase"]["r"])
            self.assertAlmostEqual(s["injected"]["0.0"]["r"],r)
            self.assertLess(s["injected"]["-0.1"]["r"],r)
            self.assertGreater(s["injected"]["0.1"]["r"],r)
            self.assertTrue(np.allclose(basis(d,keep,True).T@basis(d,keep,True),np.eye(14)))
    def test_lag_lock(self):
        report=saved("transfer")
        for k in "ABCD":
            t=saved("pilot_"+k)["timing"]
            delta=(t["code5_0.1"][0]+t["code5_0.25"][0])/2-t["code5_0"][0]
            self.assertAlmostEqual(delta,report["runs"][k]["phase"]["positive_minus_zero"]["delta"])
        self.assertEqual(report["criterion_met"],all(report["runs"][k]["phase"]["positive_minus_zero"]["passes"] for k in "CD"))
    def test_gradient_removal(self):
        for data in saved("ramp").values():
            self.assertLess(data["max_residual_gain"],1e-10)
            self.assertLess(np.ptp([row["plane_removed"]["r"] for row in data["cases"]]),1e-10)
            self.assertTrue(np.all(np.diff([row["phase"]["r"] for row in data["cases"]])>0))
    def test_identical_signal(self):
        for seed in range(12):
            a=forward("neural",seed)[0]
            b=forward("artifact",seed)[0]
            self.assertTrue(np.array_equal(a,b))
            self.assertGreater(np.max(abs(a-forward("off",seed)[0])),0.)
    def test_pete_replay(self):
        import worlds
        ref=saved("counterexample")
        self.assertEqual(ref["pete_hash"],source_fingerprint())
        # C9 bound the original adapter including its machine-specific imports.
        # Verify the original bytes and the portable revision independently.
        import hashlib,subprocess
        old=subprocess.check_output(["git","show","aba5d24c22c22ed7528cb47a0c01030de5b3a69b:worlds.py"])
        live=Path(worlds.__file__).read_bytes().replace(b"\r\n",b"\n")
        self.assertEqual(hashlib.sha256(live).hexdigest(),"8199343b7e84e9237b04fb258d005ddd0bf55f3106e680636c7663b988da3347")
        self.assertIn(ref["adapter_hash"],[hashlib.sha256(old).hexdigest(),fingerprint(worlds.__file__)])
        self.assertEqual(old.splitlines()[:7],live.splitlines()[:7])
        self.assertEqual(old.splitlines()[9:],live.splitlines()[14:])
        for receipt in saved("branch_receipts").values():
            engine=TransitionEngine(Scanner(),seed=233)
            engine._restore_row(receipt)
            self.assertEqual(engine.state.hash,receipt["after_hash"])
    def test_corruption(self):
        row=saved("branch_receipts")["neural"]
        row["seed"]=0
        with self.assertRaises(ValueError): TransitionEngine(Scanner(),seed=233)._restore_row(row)
    def test_circular_cache(self):
        from circular import summarize
        for k in "ABCD":
            self.assertEqual(saved("circular")[k],summarize(k,False))
if __name__=="__main__":unittest.main()
