# Modèle frontal IVB (règles uiCA) sur code en ligne droite : prédécodage + décodage seuls.
import sys, re, collections
FUS={'add','sub','and','cmp','test','inc','dec'}
def parse(dis, fn):
    L=[]; cur=None
    for line in open(dis):
        m=re.match(r'^[0-9a-f]+ <(\S+)>:',line)
        if m: cur=m.group(1); continue
        if cur!=fn: continue
        m=re.match(r'^\s+([0-9a-f]+):\t([0-9a-f ]+)\t(.*)$',line)
        if m: L.append([int(m.group(1),16),m.group(3).strip()])
    out=[]
    for i,(a,t) in enumerate(L):
        ln=(L[i+1][0]-a) if i+1<len(L) else 4
        out.append((a,ln,t))
    return out
def classify(t):
    p=t.split(None,1); mn=p[0]; ops=p[1] if len(p)>1 else ''
    if mn in ('data16','cs','rex.W'): mn=ops.split(None,1)[0] if ops else mn
    b=mn if mn in ('sbb','sub','shl','sal','mul','imul','sbb','sub') else re.sub(r'[qlwb]$','',mn)
    if mn.startswith('j') or mn in ('ret','call'): return dict(u=1,br=True,fus=False,mn=mn)
    mem='(' in ops
    memdst= mem and ops.rstrip().endswith(')')
    u=1
    if b in ('adc','sbb'):
        u=2
        if mem: u=2
    elif b in ('mul','imul') and ',' not in ops: u=2
    elif mn in ('vpinsrq','vpextrq','pinsrq','vzeroupper'): u=2 if mn!='vzeroupper' else 4
    elif b in ('push','pop'): u=1
    elif memdst and b in ('add','sub','and','or','xor','adc'): u=2
    fus = (b in FUS) and not memdst and not ('rip' in ops) and not (mem and ops.startswith('$'))
    return dict(u=u,br=False,fus=fus,mn=mn)
def run(code, IQW=20, PW=5, verbose=False):
    ins=[(a,ln,classify(t)) for a,ln,t in code]
    # macro-fusion : instr fusible suivie d'un jcc
    mf=[False]*len(ins)
    for i in range(len(ins)-1):
        if ins[i][2]['fus'] and ins[i+1][2]['br'] and ins[i+1][2]['mn'] not in ('jmp',): mf[i+1]=True
    # prédécodage : blocs de 16 o
    clock=0; i=0; n=len(ins); IQ=collections.deque(); pred=[None]*n
    j=0  # prochain à prédécoder
    stats=collections.Counter()
    blk=None; partial=None
    while i<n:
        clock+=1
        # prédécodeur
        if len(IQ)+PW<=IQW and j<n:
            take=[]
            if partial is not None: take.append(partial); partial=None
            if blk is None: blk=ins[j][0]//16
            while j<n and len(take)<PW:
                a,ln,c=ins[j]
                if a//16!=blk: break
                if (a+ln-1)//16!=blk: break
                take.append(j); j+=1
            if j<n and ins[j][0]//16==blk and (ins[j][0]+ins[j][1]-1)//16!=blk:
                if len(take)<PW: partial=j; j+=1; blk=None
            elif j<n and ins[j][0]//16!=blk: blk=None
            for k in take: pred[k]=clock; IQ.append(k)
        # décodeur
        nd=0; slots=4; uops=0
        while IQ:
            k=IQ[0]; c=ins[k][2]
            if mf[k]: IQ.popleft(); i+=1; continue
            if pred[k]+3>clock: break
            cx=c['u']>1
            if nd and cx: stats['cx_pas_premier']+=1; break
            if c['fus']:
                if nd==3: stats['fus_dernier']+=1; break
                if len(IQ)<=1 or pred[IQ[1]]+3>clock: stats['fus_attente']+=1; break
            IQ.popleft(); i+=1; nd+=1; uops+=c['u']
            if cx: slots=min(slots-1, 0 if c['u']>=3 else 2)
            else: slots-=1
            if slots<=0 or c['br'] or (k+1<n and mf[k+1]): break
        stats['dec%d'%nd]+=1
    return clock, stats
if __name__=='__main__':
    dis,fn=sys.argv[1],sys.argv[2]
    code=parse(dis,fn)
    c,s=run(code)
    U=sum(classify(t)['u'] for a,ln,t in code)
    print(f"{fn}: {len(code)} instr, {code[-1][0]+code[-1][1]-code[0][0]} o, uops {U}, cycles frontal {c}, instr/cycle {len(code)/c:.2f}", dict(s))
