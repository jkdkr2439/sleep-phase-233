from identity import *
import numpy as np
def select():
    keys=set(git("ls-tree","-r","--name-only",TAG).decode().splitlines())
    recommended=re.findall(r"\d{8}_\d{4}",(DATA/"FAQ").read_text())
    rows=[]
    picked={}
    for k,sub in zip("EF",["00047","00056"]):
        eligible=[]
        for t in recommended:
            t=t.replace("_","T")
            RUN[k]=(sub,t,0)
            entries=list(files(k))
            name,key=entries[4]
            if key not in keys:continue
            receipt=compare(name,key,"stage")
            require(receipt["full_match"],"stage source "+t)
            scores=np.loadtxt(DATA/name,skiprows=1,usecols=(1,2,3))
            full=int(sum(np.isin(scores[:,0],[2,3])&(scores[:,1]==0)&(scores[:,2]==1)))
            have=all(key in keys for _,key in entries) and aux(k)[0] in keys
            size=int(re.search(rb"SHA256E-s(\d+)--",git("show",TAG+":"+entries[-1][1]))[1]) if have else None
            rows.append(dict(subject=sub,stamp=t,stage_file=receipt,full_epochs=full,bytes=size,complete=have))
            if have and full>=20 and size<=2500000000:eligible.append((size,t))
            print(k,t,full,have,size)
        if eligible:
            size,t=min(eligible)
            picked[k]=[sub,t,size]
    save("new_selection.json",dict(eligible_candidates=rows,selected=picked))
    print(picked)
if __name__=="__main__":select()
