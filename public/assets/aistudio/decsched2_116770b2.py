# decsched2.py — réordonnancement guidé par le modèle frontal IVB (fe2), échanges sûrs seulement (cf. decsched.py).
import sys, re, time, os, importlib.util
def load(n,p):
    sp=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
ds=load('ds','/tmp/rvtools/decsched_lib.py')
import collections
def model(seq0, start):
    idx=[q for q,x in enumerate(seq0) if x.ln>0]; seq=[seq0[q] for q in idx]
    c,ev=_model(seq,start); return c,[idx[k] for k in ev]
def _model(seq, start):
    # seq : liste d'objets I avec .ln ; reprend fe2.run (prédécodage 16 o/5 instr, IQ 20, décodeurs 4, complexes en tête, fusibles pas au 4e)
    n=len(seq); a=start; addr=[]
    for x in seq: addr.append(a); a+=x.ln
    mf=[False]*n
    for i in range(n-1):
        if seq[i].fus and seq[i+1].kind=='B' and getattr(seq[i+1],'mn','').startswith('j') and seq[i+1].mn!='jmp': mf[i+1]=True
    clock=0; i=0; j=0; IQ=collections.deque(); pred=[0]*n; blk=None; partial=None; ev=[]
    while i<n:
        clock+=1
        if len(IQ)+5<=20 and (j<n or partial is not None):
            take=[]
            if partial is not None: take.append(partial); partial=None
            if j<n and blk is None: blk=addr[j]//16
            while j<n and len(take)<5:
                if seq[j].ln==0: pred[j]=clock; IQ.append(j); j+=1; continue
                if addr[j]//16!=blk or (addr[j]+seq[j].ln-1)//16!=blk: break
                take.append(j); j+=1
            if j<n and addr[j]//16==blk and (addr[j]+seq[j].ln-1)//16!=blk:
                if len(take)<5: partial=j; j+=1; blk=None
            elif j<n and addr[j]//16!=blk: blk=None
            for k in take: pred[k]=clock; IQ.append(k)
        nd=0; slots=4
        while IQ:
            k=IQ[0]; c=seq[k]
            if c.ln==0 or mf[k]: IQ.popleft(); i+=1; continue

            if pred[k]+3>clock: break
            cx=c.u>1
            if nd and cx: ev.append(k); break
            if c.fus:
                if nd==3: ev.append(k); break
                if len(IQ)<=1 or pred[IQ[1]]+3>clock: break
            IQ.popleft(); i+=1; nd+=1
            slots = min(slots-1, 2) if cx else slots-1
            br = c.kind=='B' and getattr(c,'mn','').startswith('j')
            if slots<=0 or br or (k+1<n and mf[k+1]): break
    return clock, ev
def optimize(seq, start, look=int(os.environ.get("K71_LOOK","16")), maxit=int(os.environ.get("K71_MAXIT","40")), budget=float(os.environ.get("K71_BUDGET","900"))):
    best,ev=model(seq,start); t0=time.time(); it=0
    while it<maxit and time.time()-t0<budget:
        it+=1; improved=0
        for k in sorted(set(ev)):
            if time.time()-t0>budget: break
            if k>=len(seq): continue
            # essayer : remonter avant k une instr de l'autre flux (k-look..k+look), ou descendre k
            c=seq[k]
            if c.kind in ('B','N'): continue
            done=False
            for j in range(k+1, min(k+look, len(seq))):
                cj=seq[j]
                if cj.kind=='B': break
                if cj.kind in (c.kind,'N'): continue
                if not all(seq[q].kind in (c.kind,'N') for q in range(k,j)): break
                if not ds.movable(cj, seq[k:j]): continue
                for pos in (k, k-1, k-2):
                    if pos<0 or any(seq[q].kind not in (c.kind,'N') for q in range(pos,k)) or not ds.movable(cj, seq[pos:j]): continue
                    trial=seq[:pos]+[cj]+seq[pos:j]+seq[j+1:]
                    cyc,ev2=model(trial,start)
                    if cyc<best: seq=trial; best=cyc; ev=ev2; improved+=1; done=True; break
                if done: break
        if not improved: break
    return seq,best
src,dst=sys.argv[1],sys.argv[2]; dis=sys.argv[3]; fns=sys.argv[4].split(',')
lines=open(src).read().split('\n')
# longueurs d'après le désassemblage de l'original
lens={}; starts={}; cur=None
for l in open(dis):
    m=re.match(r'^([0-9a-f]+) <(\S+)>:',l)
    if m: cur=m.group(2); starts[cur]=int(m.group(1),16); lens[cur]=[]; continue
    m=re.match(r'^\s+([0-9a-f]+):\t([0-9a-f ]+)\t',l)
    if m and cur: lens[cur].append([int(m.group(1),16),None])
for f in lens:
    L=lens[f]
    for q in range(len(L)): L[q][1]=(L[q+1][0]-L[q][0]) if q+1<len(L) else 0
out=[]; cur=None; body=[]
def flush(name):
    if name in fns and body:
        objs=[ds.I(l) for l in body]
        ins=[o for o in objs if not o.barrier or False]
        real=[o for o in objs if not (o.barrier)]
        Ls=[x[1] for x in lens[name]]
        # les lignes d'instruction (non directives/étiquettes) correspondent une à une au désassemblage
        k=0
        for o in objs:
            if o.barrier and not o.line.strip().endswith(':'): o.ln=0
            elif o.barrier: o.ln=0
            else: o.ln=Ls[k]; k+=1
        assert k==len(Ls) or abs(k-len(Ls))<=8, (name,k,len(Ls))
        c0,_=model(objs,starts[name]); seq,c1=optimize(objs,starts[name])
        print(f"{name}: modèle {c0} -> {c1} cycles ({100*(c1-c0)/c0:+.1f} %)", file=sys.stderr)
        out.extend(o.line for o in seq)
    else: out.extend(body)
for l in lines:
    m=re.match(r'^([A-Za-z_][A-Za-z_0-9]*):', l)
    if m and not l.startswith('.'):
        flush(cur); body.clear(); cur=m.group(1); out.append(l); continue
    body.append(l)
flush(cur)
open(dst,'w').write('\n'.join(out))
