"""C82 timing controls. Keep the full G–L verdict immutable."""
from judge5 import *
def contrast(data,who):
    out={};gates={}
    for src,dst in ("12","21"):
        r={op:stats5(matrix(data,src,dst,op,who),who)[0] for op in ("B","shift","map_swap","gain_swap","fixed")}
        name=src+"to"+dst
        out[name]=r;gates[name]=gate5(r)
    return dict(who=who,results=out,gate=gates,passed=all(all(g.values()) for g in gates.values()))
def check():
    start=time4()
    configure()
    full={k:read("mom_"+k) for k in runs}
    checks=contrast(full,persons)
    require(checks["gate"]==read("verdict")["gate"],"unchanged comparator")
    # Change pairs only on L2. Refit its native gain and all six predictions into that target.
    bank={k:m.refdata(k) for k in runs}
    alt=observe("L2",bank,persons,"12",trim_edges=True)
    source=set(full["L2"]["idx"])
    keep=[i for i in sorted(source) if all(j in source for j in range(i-1,i+3))]
    require(keep==alt["pair_start"],"one-step interior")
    trimmed=contrast(dict(full,L2=alt),persons)
    # Drop L entirely, including static masks. Anchor remains G2.
    who=persons.replace("L","")
    keys=[k for k in runs if k[0] in who]
    m.keys=keys
    try:
        records={}
        for k in keys:
            np.testing.assert_array_equal(bind(k),full[k]["idx"])
            records[k]=observe(k,bank,who,"12")
    finally:m.keys=runs
    strict=contrast(records,who)
    save("sensitivity",dict(start=start,end=time4(),code=sha4(__file__),L2_interior=alt,
        removed=sorted(set(full["L2"]["pair_start"])-set(keep)),trimmed=trimmed,strict=strict,
        five_person_records=records))
    print("interior",len(keep),trimmed["passed"],"strict",strict["passed"])
if __name__=="__main__":check()
