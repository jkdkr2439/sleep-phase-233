"""Read-only consistency checks, run at the study root with the tracked records."""
from pathlib import Path
import json,re,hashlib,csv,statistics
import fitz
from pypdf import PdfReader

root=Path(__file__).resolve().parents[1]
source=root/'paper/manuscript.md'
md=source.read_text(encoding='utf-8')
doc=root/'output/pdf/sleep-eeg-mri-phase.pdf'
def rows(rel):
    with (root/rel).open(encoding='utf-8') as h:return list(csv.DictReader(h))
def read(rel):return json.loads((root/rel).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def contains(s):
    assert s in md,s
def pct(x,n=2):return f'{100*float(x):.{n}f}%'.replace('-','−')
def check():
    assert __debug__,'Use standard Python without -O'
    assert len(re.findall(r'(?m)^\$\$ .+ \$\$$',md))==25
    assert [int(x) for x in re.findall(r'### Step (\d+)\.',md)]==list(range(1,31))
    assert len(re.findall(r'(?m)^\[\d+\] ',md))==11
    for name in ('paper/manuscript.md','README.md','paper/README.md'):
        file=root/name
        for x in re.findall(r'\]\(([^)]+)\)',file.read_text(encoding='utf-8')):
            if not x.startswith(('https://','#')):assert (file.parent/x.split('#')[0]).exists(),x
    for loc in re.findall(r'\| ([a-z0-9]+/(?:evidence/)?[a-z_0-9.]+) \|',md):
        assert (root/loc).is_file(),loc
    for name in ('level8','level7','level6','level5','level4','level3','alternative'):
        p=root/name/'evidence'
        for entry in (p/'SHA256SUMS').read_text().splitlines():
            path=p/entry[66:]
            assert entry[:64]==(hashlib.sha256(path.read_bytes()).hexdigest() if path.suffix=='.png' else sha(path)),path
    for loc,h in read('level8/evidence/sealed.json')['code'].items():assert sha(root/loc)==h,loc
    for k in ('rigid','physical','empirical','disjoint','other_people'):
        contains(pct(statistics.mean(float(r[k]) for r in rows('level3/evidence/results.csv'))))
    scores={r['key']:r for r in rows('level5/evidence/scores.csv')}
    for k,field in [('B','own'),('B','wrong'),('map_swap','wrong'),('gain_swap','wrong'),('fixed','own'),('shift','own'),('reverse','own')]:
        contains('| '+' | '.join(pct(scores[d+'_'+k][field]) for d in ['1to2','2to1'])+' |')
    floor={r['person']:pct(r['floor']) for r in rows('level7/evidence/shape.csv') if r['mode']=='positive'}
    assert len(floor)==6
    for x in rows('level7/evidence/limits.csv'):
        k=x['person']
        contains(f"| {k} | {floor[k]} | {float(x['fluid_only_mm_s']):.3f} | {float(x['m1_min_ratio']):.3f} | {float(x['axial_percent']):.4f}% |")
    v=read('level8/evidence/verdict.json')
    g=v['group']
    assert not g['primary_pass'] and g['secondary_pass']
    assert sum(g['primary'].values())==7 and not g['primary']['beats_constant']
    assert sum(z['pairs']*z['cells'] for z in v['rows'])==6890282
    assert sum(z['pairs'] for z in v['rows'])==550
    for row in g['scores'].values():contains(f"| {pct(row['mean'],5)} | {row['positive']} / 3 |")
    for r in v['rows']:
        b=r['beta'];vals=[b]+[r['metrics'][k]['beta'] for k in ['motion','transport','sum']]
        contains('| '+r['person']+' | '+' | '.join(f'{x*1e6:.2f}' for x in vals)+' | '+f'{(b-vals[-1])*1e6:+.2f}'.replace('-','−')+' |')
    contains(pct(1-g['scores']['sum']['mse']/g['scores']['transport']['mse']))
    split=read('level8/evidence/split.json')
    assert split['source']==sha(root/'level8/evidence/verdict.json')
    for k in ['residual','left']:
        s=split['bias'][k]
        contains('| '+' | '.join(f'{s[z]*1e9:.5f}' for z in ('squared_mean','centered','mean_squared'))+' |')
    from build import T,make,groups
    tex=T.read_text(encoding='utf-8')
    assert tex==make()
    assert r'\usepackage[preprint,nonatbib]{neurips_2026}' in tex
    for env,count in [('equation',25),('table',14),('figure',9)]:
        assert tex.count(r'\begin{'+env+'}')==count,env
    assert tex.count(r'\bibitem{')==11 and tex.count(r'\paragraph{Step ')==30
    for name in re.findall(r'\{(figures/vector/[^}]+\.pdf)\}',tex):
        assert (T.parent/name).is_file()
    pdf=PdfReader(doc)
    assert len(pdf.pages)==18 and pdf.metadata.author==pdf.metadata.creator=='Kevin T.N'
    with fitz.open(doc) as d:
        txt='\n'.join(p.get_text() for p in d)
        assert not re.search(r'(?i)([a-z]:[\\/](users|projects|work)|/(?:home|users)/|[\\$]|�)',txt)
        assert 'Kevin T.N' in d[0].get_text() and txt.count('Kevin T.N')==1
        assert re.search(r'Kevin T\.N\s+Epistemologist, Viet Nam\s+Abstract',d[0].get_text())
        assert '??' not in txt and '?.' not in txt
        assert [e[1] for e in d.get_toc() if e[0]==1]==list(groups.values())+[
            'Reproducibility and evidence map','From chemistry to a measurable contrast',
            'Numerical checks and decision rules','References']
        for word,count,mark in [('Table',14,':'),('Figure',9,':'),('Step',30,r'\.')]:
            assert list(map(int,re.findall(word+r' (\d+)'+mark,txt)))==list(range(1,count+1)),word
        assert all(f'({i})' in txt for i in range(1,26))
        assert not any(p.get_images() for p in d)
        assert not any('Type3' in f[2] for p in d for f in p.get_fonts(full=True))
        for p in d:
            for b in p.get_text('blocks'):
                assert b[0]>=106 and b[2]<=506 and b[1]>68 and b[3]<756,(p.number,b[:4])
        links={a['uri'] for p in d for a in p.get_links() if 'uri' in a}
        assert links==set(re.findall(r'\]\((https://[^)]+)\)',md)),links
        print('PDF metadata, layout,',len(links),'links, evidence digests and numeric comparisons passed.')
if __name__=='__main__':check()
