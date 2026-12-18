import unittest
from flow7 import *
from strain7 import minimax,span
from envelope7 import temporal,bound
from ipm7 import interior
from dual7 import faster
from report7 import results
from scipy.sparse import csc_matrix
class Evidence(unittest.TestCase):
    def test_files(self):
        entries={s[66:]:s[:64] for s in (P/"SHA256SUMS").read_text().splitlines()}
        self.assertEqual(entries,{f.name:(sha(f) if f.suffix==".png" else digest(f)) for f in P.iterdir() if f.suffix in (".csv",".json",".png")})
    def test_chain(self):
        for f in ("joint_shape","envelope","strain"):self.assertEqual(read(f)["parent"],digest(P/"flow.json"))
        self.assertEqual(read("replay")["source"],digest(P/"flow.json"))
        self.assertEqual(read("flow")["binding"],digest(P/"shape.json"))
        for key,v in read("shape")["upstream"].items():self.assertEqual(digest(old.P/(key+".json")),v)
    def test_inputs(self):
        a=read("shape")["inputs"]
        self.assertEqual(sum(t["cells"] for t in a),30234)
        self.assertEqual(sum(t["pairs"] for t in a),1767)
        for r in a:
            self.assertEqual(r["missing"],0)
            self.assertEqual(sha(Path("data",r["person"]+"_struct.npz")),r["struct"])
    def test_shift(self):
        f=np.arange(27).reshape(3,3,3)
        for ax in range(3):
            for j in (-1,1):
                self.assertFalse(np.any(shift(f,ax,j).take(0 if j==1 else -1,axis=ax)))
    def test_floor_direct(self):
        p,q=np.mgrid[:4,:4].reshape(2,-1);X=np.c_[np.ones(len(p)),p,q]
        Z=np.eye(len(p))-X@np.linalg.pinv(X);t=Z@(p*q+np.sin(q));t/=np.linalg.norm(t)/4
        active=p+q>3
        d=SimpleNamespace(n=16,t0=t.reshape(1,4,4),slices=[(p,q,X,None)])
        ans=floor(d,np.stack([np.zeros((4,4),bool),active.reshape(4,4)]))
        expected=np.linalg.norm(Z[:,active]@np.linalg.lstsq(Z[:,active],t,rcond=None)[0]-t)/4
        self.assertAlmostEqual(expected,ans["floor"])
    def test_shape(self):
        for k in K:
            a={r["mode"]:r["floor"] for r in read("shape")["rows"] if r["person"]==k}
            self.assertEqual(len(a),13)
            self.assertTrue(a["valid"]==0<a["dilate2"]<a["dilate1"]<a["positive"]<a["strict"])
            self.assertAlmostEqual(a["none"],1.)
    def test_graph(self):
        B=csc_matrix([[1.,0,-1],[-1,1,0],[0,-1,1]])
        cap=np.array([.7,1.,.2]);c=np.array([2.,-1.,3.])
        q,p,_=maximize(B,cap,c)
        self.assertAlmostEqual(certify(B,cap,c,q,p)["dual"],.8)
        with self.assertRaises(ValueError):certify(B,cap,c,q+.5,p)
    def test_joint_small(self):
        A=csc_matrix([[1.,-1.,0.],[1.,0.,-1.]])
        cost=np.array([0.,0.,-1.])
        for fn in (interior,faster):
            u=fn(A,np.array([.35,.5]),cost)
            np.testing.assert_allclose(u.x,[.35]*3,atol=1e-9)
    def test_flows(self):
        a=read("flow")["rows"];self.assertEqual(len(a),42)
        for k in K:
            r={v["mode"]:v for v in a if v["person"]==k}
            self.assertEqual(r["no_lateral"]["unit_beta"],0.)
            self.assertLessEqual(r["no_return"]["upper"],r["fluid"]["upper"]+1e-10)
            self.assertLessEqual(r["fluid"]["upper"],r["common"]["upper"]+1e-10)
            for t in r.values():
                self.assertLess(abs(t["gap"]),1e-10)
                self.assertLessEqual(t["upper"],t["free_upper"]+1e-12)
                self.assertLess(t["divergence"],1e-9)
    def test_factor(self):
        self.assertAlmostEqual(C,.04280608486075308)
        a=list(grid(read("flow")["rows"]))
        self.assertEqual(len(a),504)
        self.assertTrue(all(r["decision"]=="excluded" for r in a if r["moment_ratio"]==0))
    def test_time(self):
        q=SimpleNamespace(x=np.arange(12).reshape(4,3),h=np.cos(np.arange(18).reshape(6,3)),pair=np.array([0,1,3,4]))
        self.assertAlmostEqual(np.sum(temporal(q)*q.h),np.sum(q.x*(q.h[q.pair+1]-q.h[q.pair])))
    def test_nonlinear(self):
        d=SimpleNamespace(x=np.array([[1.],[-.4],[-.6]]),h=np.array([[-1.],[.3],[1.],[-.5]]),pair=np.arange(3),t=np.array([[[1.]]]),obs=np.ones((1,1,1),bool),n=1)
        for a in (0.,.1,.5,.9,1.):
            f=d.t*a
            for v in (.1,1.,3.):
                r=score(d,[(f,f,v)]);err,hi=bound(d,f,v)
                self.assertLessEqual(abs(r["mixed"]-r["linear"]),err+1e-13)
                self.assertLessEqual(abs(r["mixed"]),hi+err+1e-13)
    def test_envelope(self):
        for r in read("envelope")["rows"]:
            self.assertLessEqual(r["fixed_upper"],r["arbitrary_upper"]+1e-12)
            if r["fixed"]=="attainable":self.assertEqual(r["arbitrary"],"attainable")
    def test_pattern(self):
        r=read("joint_shape")["rows"]
        self.assertEqual(len(r),12)
        for v in r:
            self.assertAlmostEqual(v["maximum"],v["dual"],places=8)
            self.assertLess(max(v["div"],v["residual"],v["overrun"],v["station"]),1e-7)
            target=next(x["observed_beta"] for x in read("shape")["inputs"] if x["person"]==v["person"])
            if v["feasible"]:self.assertAlmostEqual(target,v["linear"],places=10)
        with (P/"pattern.csv").open() as f:
            for ref in csv.DictReader(f):
                self.assertAlmostEqual(float(ref["maximum"]),r[K.index(ref["person"])]["maximum"],places=8)
    def test_minimax(self):
        a,b=np.mgrid[:2,:2].reshape(2,-1)
        X=np.c_[np.ones(4),a,b]
        error,dual=minimax(X,a*b)
        self.assertAlmostEqual(error,.25);self.assertAlmostEqual(dual,.25)
    def test_peak(self):
        self.assertAlmostEqual(span(np.array([-1.,1.]),1),.25)
        self.assertAlmostEqual(span(np.array([1.,1.,1.]),2),1.)
        for v in results():
            self.assertGreaterEqual(v["continuous_ratio"],1.)
            self.assertLessEqual(v["contamination01"],v["contamination001"])
            self.assertAlmostEqual(v["moment101"]*1.01,v["axial_percent"])
    def test_replay(self):
        r=read("replay");self.assertEqual(len(r["cases"]),24)
        self.assertEqual(r["probes"]["single"]["status"],"UNKNOWN")
        self.assertEqual(r["probes"]["flip"]["choice"]["separated_pairs"],2)
        for name,row in r["cases"].items():
            q=json.loads(row["emitted_observation"]["readings_json"])
            self.assertEqual(name,q["id"]+"_"+q["mode"])
            self.assertTrue(row["validation"]["accepted"])
if __name__=="__main__":unittest.main(verbosity=2)
