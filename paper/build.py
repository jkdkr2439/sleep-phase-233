"""Typeset the authoritative Markdown with the unmodified NeurIPS 2026 preprint style."""
from pathlib import Path
import re, subprocess, shutil, hashlib, os
P=Path(__file__).resolve().parent
O=P.parent/'output/pdf/sleep-eeg-mri-phase.pdf'
T=P/'sleep-eeg-mri-phase.tex'
style=P/'neurips/neurips_2026.sty'
assert hashlib.sha256(style.read_bytes()).hexdigest()=='c3fc2894e83d2517ca18b66741d6c595986d97957dc08ec08bb2125a7ec4555a'
doc=(P/'manuscript.md').read_text(encoding='utf8').strip()
groups={1:'Introduction',2:'Physical and biological basis of the measurement',
        4:'Timing and the representation of phase',6:'Testing alternative explanations',
        9:'Reconstruction across nights',12:'Physical constraints on alternative sources',
        16:'Held-out predictions',19:'Decomposing the apparent improvement',21:'Discussion'}
caps=[
'Four quantities used to describe agreement.',
'Inputs to the phase calculation and their evidential status.',
'Paired simulations under the reduced observation model.',
'Calibration and generalization on the local contrast.',
'Cross-night reconstruction on six held-out participants (G--L).',
'Three distinct feasibility tests on the development participants.',
'Sequence of the local prediction locks and first reveal.',
'Sampling and eligibility in the final three participants.',
'Voxel-level squared-error reduction relative to zero change.',
'Individual coefficients and prediction errors, in units of $10^{-6}$.',
'Decomposition of the coefficient loss across three people.',
'Claims and their empirical limits.',
'Repository locations of the primary evidence.',
'Conditions fixed before the final reveal.']
widths=[[.23,.38,.39],[.31,.39,.30],[.43,.30,.27],[.40,.19,.41],[.57,.215,.215],
        [.11,.265,.21,.195,.22],[.34,.44,.22],[.11,.16,.17,.13,.20,.23],[.54,.21,.25],
        [.12,.20,.14,.14,.175,.225],[.25,.25,.25,.25],[.46,.54],[.14,.46,.40],[.235,.765]]
def inline(s):
    links=[]
    def stash(m):
        links.append(r'\href{'+m[2]+'}{'+m[1]+'}')
        return '@@'+str(len(links)-1)+'@@'
    s=re.sub(r'\[([^\]]+)\]\((https://[^)]+)\)',stash,s)
    s=s.replace('%',r'\%').replace('_',r'\_').replace('#',r'\#').replace('&',r'\&')
    s=s.replace('“',r'\textquotedblleft{}').replace('”',r'\textquotedblright{}')
    s=s.replace('–','--').replace('—','---')
    for f,t in [('B₀',r'$B_0$'),('z₀',r'$z_0$'),('eᵢ',r'$e_i$'),('Wᵀz',r'$W^{\mathsf{T}}z$'),('QᵀW',r'$Q^{\mathsf{T}}W$'),('°',r'$^{\circ}$'),('−',r'$-$'),('±',r'$\pm$'),('×',r'$\times$'),('µV',r'$\mu$V')]:
        s=s.replace(f,t)
    for key,cmd in zip('βγεηθπφ',['beta','gamma','epsilon','eta','theta','pi','phi']):
        s=s.replace(key,'$\\'+cmd+'$')
    s=re.sub(r'[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+',lambda m:'$^{'+m[0].translate(str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻','0123456789-'))+'}$',s)
    s=re.sub(r'\[(\d+(?:, \d+)*)\]',lambda m:r'\cite{'+m[1].replace(' ','')+'}',s)
    s=re.sub(r'Section (\d+)',lambda m:r'Section~\ref{s'+m[1]+'}',s)
    if s.startswith('Sections 2--5 trace'):
        s=(r'Sections~\ref{s2}--\ref{s5} trace the measurement through time and angle conventions. '
           r'Sections~\ref{s6}--\ref{s11} follow a mechanical alternative from an ideal model to a cross-night test. '
           r'Sections~\ref{s12}--\ref{s15} examine its physical feasibility. Sections~\ref{s16}--\ref{s20} describe the prediction locks, the held-out results and the sources of improvement.')
    for i,l in enumerate(links):s=s.replace('@@'+str(i)+'@@',l)
    return s
def table(t,j,note):
    a=[[u.strip() for u in row.strip('|').split('|')] for row in t.splitlines()]
    aligns=a.pop(1)
    if j==12:
        for row in a[1:]:
            row[0]='--'.join(r'\ref{s'+str(int(x))+'}' for x in re.split('[–-]',row[0]))
    w=widths[j]
    assert len(w)==len(aligns)
    spec='@{}'+('@{\\hspace{7pt}}'.join(
        '>{'+(r'\raggedleft' if k.endswith(':') else r'\raggedright')+r'\arraybackslash}p{'+
        r'\dimexpr '+str(round(v,4))+r'\linewidth-'+str(round(7*(len(w)-1)*v+.08,2))+'pt\\relax}' for k,v in zip(aligns,w)))+'@{}'
    arr=[r'\begin{table}[!htb]',r'\centering\small',r'\caption{'+caps[j]+'}',r'\label{t'+str(j+1)+'}',
         r'\renewcommand{\arraystretch}{1.12}',r'\begin{tabular}{'+spec+'}',r'\toprule']
    for i,row in enumerate(a):
        arr.append(' & '.join((r'\textbf{'+inline(x)+'}' if i==0 else inline(x)) for x in row)+r' \\')
        if i==0:arr.append(r'\midrule')
    arr+= [r'\bottomrule',r'\end{tabular}']
    if note:arr+=[r'\par\smallskip\begin{minipage}{\linewidth}\footnotesize '+inline(note)+r'\end{minipage}']
    arr.append(r'\end{table}')
    return '\n'.join(arr)
def make():
    pieces=doc.split('\n## ')
    intro=pieces[0].split('\n\n')
    title=intro[0][2:]
    author, role = intro[1].split('<br>\n')
    assert author == '**Kevin T.N**' and role == 'Epistemologist, Viet Nam'
    tex=[r"""\documentclass{article}
\usepackage[preprint,nonatbib]{neurips_2026}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb,graphicx,booktabs,array}
\usepackage[hidelinks]{hyperref}
\hypersetup{pdfauthor={Kevin T.N},pdfcreator={Kevin T.N},pdftitle={"""+title+r"""},pdfsubject={"""+intro[2]+r"""}}
\title{"""+title+r"""\\[3pt]\normalfont\normalsize\itshape """+intro[2]+r"""}
\author{Kevin T.N\\[2pt]\normalfont """+inline(role)+r"""}
\date{}
\begin{document}
\maketitle
\begin{abstract}
"""+' '.join(inline(a) for a in intro[4:7])+r"""
\end{abstract}"""]
    j=0
    for part in pieces[1:]:
        first,*blocks=part.split('\n\n')
        num,name=first.split(' | ')
        if num.isdigit():
            n=int(num)
            if n in groups:tex.append(r'\section{'+groups[n]+'}')
            if n in (1,21):tex.append(r'\label{s'+str(n)+'}')
            else:tex.append(r'\subsection{'+inline(name)+r'}\label{s'+str(n)+'}')
            if n==1:blocks[1:1]=[intro[7],intro[8]]
        elif num=='D':
            tex+=[r'\clearpage\phantomsection\pdfbookmark[1]{References}{references}',r'\begin{thebibliography}{99}\raggedright\setlength{\itemsep}{6pt}']
            for b in blocks:
                m=re.match(r'^\[(\d+)\] (.*)',b)
                if m:
                    entry=inline(m[2])
                    entry=re.sub(r'\. (.+?)\. (Journal of [^.]++|Nature Reviews Neuroscience|Science|Magnetic Resonance in Medicine|Claude Conjectures|OpenNeuro|Sciscape)([.,])',
                                 r'. \1. \\emph{\2}\3',entry)
                    tex.append(r'\bibitem{'+m[1]+'} '+entry)
            tex.extend([r'\end{thebibliography}',r'\small '+inline(blocks[-1][2:]).replace('Attribution.',r'\textbf{Attribution.}')])
            continue
        else:
            if num=='A':tex.append(r'\clearpage\appendix')
            tex.append(r'\section{'+name+'}')
        while blocks:
            b=blocks.pop(0).strip()
            if not b:continue
            if b.startswith('### '):
                head=inline(b[4:])
                tex.append(r'\paragraph{'+head+('' if head.endswith(('.','?')) else '.')+'}')
            elif b.startswith('|'):
                note=blocks.pop(0) if blocks and blocks[0][:1] in '¹²³' else ''
                tex.append(table(b,j,note));j+=1
            elif b.startswith('!['):
                m=re.fullmatch(r'!\[Figure (\d+)\. (.+)\]\(figures/(.+)\.png\)',b)
                tex.append(r'\begin{figure}[!htb]\centering'+'\n'+r'\includegraphics[width=\linewidth]{figures/vector/'+m[3]+r'.pdf}'+'\n'+r'\caption{'+inline(m[2])+r'}\label{fig:'+m[3]+r'}\end{figure}')
            elif b.startswith('$$'):
                tex.append(r'\begin{equation}'+'\n'+b[2:-2].strip()+'\n'+r'\end{equation}')
            elif b.startswith('> '):tex.append(inline(b[2:]).replace('Scope.',r'\textbf{Scope.}'))
            else:tex.append(inline(b))
    assert j==len(caps)
    tex.append(r'\end{document}')
    return '\n\n'.join(tex)+'\n'
def build():
    T.write_text(make(),encoding='utf8')
    dest=P/'build'
    dest.mkdir(exist_ok=True)
    shutil.copyfile(style,dest/'neurips_2026.sty')
    args=['pdflatex']
    if 'MiKTeX' in subprocess.check_output(['pdflatex','--version'],text=True):args+=['--disable-installer']
    args+=['-interaction=nonstopmode','-halt-on-error','-no-shell-escape','-output-directory=build',T.name]
    env=dict(os.environ,TEXINPUTS='.'+os.pathsep+'build'+os.pathsep)
    for _ in range(3):
        r=subprocess.run(args,cwd=P,capture_output=True,env=env)
        msg=(r.stdout+r.stderr).decode('utf8','replace')
        if r.returncode:
            print(msg[-1650:])
            raise SystemExit(r.returncode)
    print('\n'.join(z for z in msg.splitlines() if any(t in z for t in ['Overfull','Warning:','Output written','pages,'])))
    O.parent.mkdir(parents=True,exist_ok=True)
    log=(dest/T.with_suffix('.log').name).read_text(encoding='utf8',errors='replace')
    if re.search(r'Overfull |undefined references|multiply defined|undefined on input line',log):
        raise RuntimeError('Inspect layout or reference errors in the final LaTeX log.')
    shutil.copyfile(dest/O.name,O)
    import fitz
    preview=O.parents[1]/'preview'/'first-page.png'
    preview.parent.mkdir(exist_ok=True)
    with fitz.open(O) as pdf:pdf[0].get_pixmap(dpi=160).save(preview)
if __name__=='__main__':build()
