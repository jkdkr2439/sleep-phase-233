"""Post-score receipt for clock checks already enforced by the sealed readers."""
from predict8 import *
def run():
    tracked_faq=info("FAQ")["sha"]
    require(sha4("data/FAQ")==tracked_faq,"FAQ binding")
    rows=[]
    for a in read("forecasts")["rows"]:
        k=a["person"];n=a["frames"]
        old=extract.D;extract.D=D
        try:r=extract.markers(k,n)
        finally:extract.D=old
        require(sha4(dest(k,"vmrk"))==read("prefix")["hashes"][k]["vmrk"],"marker binding")
        temp=read("selection")["chosen"][k]
        ns,idx=stage(k,temp)
        require(n==ns==reference(k)[0] and idx.max()<n and idx.min()>=16,"count")
        with np.load(D/(k+"_strict.npz")) as f:np.testing.assert_array_equal(idx,f["idx"])
        rows.append(dict(person=k,stages=ns,frames=n,markers=len(r),unused=len(r)-n,
            step_samples=int(np.diff(r)[0]),start_sample=int(r[0]),last_sample=int(r[-1]),
            first_index=int(idx.min()),last_index=int(idx.max())))
    save("timing",dict(utc=now(),faq_sha=tracked_faq,faq_lines=[89,93],rows=rows,
        source=digest(P/"forecasts.json"),code=digest(__file__)))
    print(rows)
if __name__=="__main__":run()
