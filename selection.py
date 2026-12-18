"""Eligibility metadata only, independent of phase and EEG associations."""
from acquire import D
from xml.etree import ElementTree as ET
import numpy as np,re,json
out=[]
for sub in ('03','06','14','29'):
    rows=ET.parse(D/f"{sub}.xml").findall("{*}Contents")
    for stamp in re.findall(r"\d{8}_\d{4}",(D/"FAQ").read_text()):
        stamp=stamp.replace("_","T")
        keys=[r for r in rows if f"{stamp}_bold.nii.gz" in r[0].text and "/func-complex/" in r[0].text]
        if not keys: continue
        size=int(keys[0].find("{*}Size").text)
        scores=np.loadtxt(D/(stamp+".txt"),skiprows=1,usecols=(1,2,3))
        epochs=int(sum((scores[:,2]==1)&(scores[:,1]==0)&np.isin(scores[:,0],[2,3])))
        eligible=epochs>=20 and size<2500000000
        out.append(dict(subject=sub,stamp=stamp,bytes=size,epochs=epochs,eligible=eligible))
        if eligible:break
print(out)
open("results/eligibility.json","w").write(json.dumps(out,indent=2)+"\n")
