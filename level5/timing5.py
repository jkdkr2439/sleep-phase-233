"""Cross-check physical header lengths, motion rows and EEG marker counts against rounded scores."""
from select5 import *
import zlib
def get(key):
    r=read("selection")["selected"][key]
    n,idx=score(r)
    src=r["image"]
    prefix=r['stage']['path'].split('sleep_scoring_mr/')[1][:-4]
    raw=subprocess.check_output(["curl.exe","-fsSL","--max-time","50","--retry","2","--range","0-65535","--max-filesize","65536",URL+src["path"]])
    size,aff=s.extract.header(zlib.decompressobj(31).decompress(raw,352))
    out=dict(run=key,score=n,header=size,delta=size-n,head_sha=hashlib.sha256(raw).hexdigest(),
        last_included=int(idx[-1]),compatible=bool(idx.max()<size))
    if size!=n:
        for path,name in [("derivatives/afni_proc_motionpars/"+prefix+".1D","motion"),("derivatives/eeg_gac_cbc/"+prefix+"_eeg.vmrk","markers")]:
            obj=info(path)
            data=subprocess.check_output(["curl.exe","-fsSL","--max-time","50","--retry","2",URL+path])
            require(hashlib.sha256(data).hexdigest()==obj["sha"],"metadata")
            (D/(key+"_"+name+".txt")).write_bytes(data)
            out[name]=obj
            if name=="motion":out["motion_len"]=len(np.loadtxt(D/(key+"_"+name+".txt")))
            else:
                times=[int(x.split(",")[2]) for x in data.decode(errors="ignore").splitlines() if ",R128," in x]
                out["triggers"]=len(times);out["spacings"]=sorted(set(np.diff(times).tolist()))
    return out
if __name__=="__main__":
    with cf.ThreadPoolExecutor(3) as ex:
        rows=list(ex.map(get,read("selection")["selected"]))
    for r in rows:print(r["run"],r["score"],r["header"],r["delta"],r.get("motion_len"),r.get("triggers"),r.get("spacings"))
    save("timing",dict(utc=time4(),code=sha4(__file__),rows=rows))
