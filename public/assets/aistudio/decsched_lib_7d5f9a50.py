# decsched.py — réordonne un noyau fz_*.S (genfz) pour le décodeur d'Ivy Bridge.
# N'échange que des instructions de flux différents : courbe (GPR, sans xmm) <-> hachage (xmm, GPR seulement en base d'adresse),
# jamais à travers une étiquette, une directive, un saut, push/pop, ni deux accès mémoire qui pourraient se recouvrir.
# Règle visée : instruction à 2 uops (mul, adc/sbb toutes formes, vpinsrq...) en tête de groupe de décodage suivie de 2 simples ;
# instruction fusible (add/sub/and/cmp/test/inc/dec) jamais au 4e décodeur.
import sys, re
GPR = r'%(r[a-z0-9]+|e[a-z]{2}|[a-d][lh]|[sd]il|[sb]pl|r\d+[dwb])\b'
def norm(r):
    r=r.lstrip('%')
    m={'eax':'rax','ebx':'rbx','ecx':'rcx','edx':'rdx','esi':'rsi','edi':'rdi','ebp':'rbp','esp':'rsp','al':'rax','bl':'rbx','cl':'rcx','dl':'rdx','ah':'rax','bh':'rbx','ch':'rcx','dh':'rdx','sil':'rsi','dil':'rdi','bpl':'rbp','spl':'rsp'}
    if r in m: return m[r]
    mm=re.match(r'(r\d+)[dwb]$',r)
    return mm.group(1) if mm else r
FUS={'add','sub','and','cmp','test','inc','dec'}
class I:
    def __init__(s, line):
        s.line=line; t=line.strip()
        s.mem=None; s.wr=set(); s.rd_base=set(); s.store=False; s.mn=''
        if (not t) or t.startswith('#'): s.barrier=True; s.kind='N'; s.u=1; s.fus=False; return
        s.barrier = t.startswith('.') or t.endswith(':')
        if s.barrier: s.kind='B'; s.u=1; s.fus=False; return
        p=t.split(None,1); s.mn=p[0]; s.ops=p[1] if len(p)>1 else ''
        ops=s.ops; mn=s.mn
        b=re.sub(r'[qlwb]$','',mn) if mn not in ('sbb','sub','shl','sal','vpsubd','vpsubq','sub') else mn
        s.base=b
        if mn.startswith('j') or mn in ('ret','call','push','pushq','pop','popq','vzeroupper','leave','cltq','cqto','xchg','xchgq') : s.kind='B'
        x = 'xmm' in ops or 'ymm' in ops
        mems = re.findall(r'([\w.+\-]*)\((%[a-z0-9]+)(?:,(%[a-z0-9]+)(?:,\d)?)?\)', ops)
        s.mem = mems[0] if mems else None
        if len(mems)>1: s.kind='B'
        allg = [norm(g) for g in re.findall(GPR, ops)]
        baseg = set()
        if s.mem: baseg = {norm(s.mem[1])} | ({norm(s.mem[2])} if s.mem[2] else set())
        nonbase = [g for g in allg if g not in baseg or ops.count('%'+g)>1]
        if not hasattr(s,'kind'):
            if x and not nonbase: s.kind='H'
            elif not x: s.kind='C'
            else: s.kind='B'
        if s.kind!='B' and 'rip' in ops and s.kind=='C': pass
        # écriture mémoire : opérande mémoire en dernière position (AT&T)
        last = ops.rsplit(',',1)[-1].strip() if ops else ''
        s.store = s.mem is not None and last.endswith(')')
        if mn.startswith('cmp') or mn.startswith('test'): s.store=False
        # registres GPR écrits (courbe)
        s.wr=set()
        if s.kind=='C':
            if last.startswith('%'): s.wr.add(norm(last))
            if b in ('mul','imul') and ',' not in ops: s.wr |= {'rax','rdx'}
            if b in ('div','idiv'): s.kind='B'
            if 'rsp' in s.wr or 'rbp' in s.wr and b!='mov': s.kind='B'
        s.rd_base = baseg
        # largeur d'accès
        if s.mem:
            w = 32 if 'ymm' in ops else 16 if ('xmm' in ops and mn not in ('vmovq','vmovd','vpinsrq','vpextrq','vmovss','vmovsd','vpbroadcastd')) else 8
            if mn.endswith('l') or mn in ('vmovd',): w=4
            d=s.mem[0]
            try: s.disp = int(d,0) if d else 0
            except ValueError:
                s.disp = 0
                if norm(s.mem[1])!='rip': s.kind='B'
            s.w=w; s.mbase=norm(s.mem[1]); s.midx=s.mem[2]
        # uops (décodeur) d'après les tables d'Agner pour IVB
        s.u=1
        if b in ('adc','sbb'): s.u=2
        elif b in ('mul','imul') and ',' not in ops: s.u=2
        elif mn in ('vpinsrq','vpextrq','vpinsrd','vpextrd'): s.u=2
        elif s.store and s.kind=='C' and b in ('add','sub','and','or','xor','adc','sbb','inc','dec'): s.u=2
        s.fus = (b in FUS) and not s.store and 'rip' not in ops and not (s.mem and ops.startswith('$'))
def conflict(a, b):
    # a et b de flux différents : peuvent-ils être échangés ?
    if a.mem and b.mem:
        if not (a.store or b.store): return False
        if a.midx or b.midx: return True
        if a.mbase=='rip' and not a.store or b.mbase=='rip' and not b.store: return False
        if a.mbase!=b.mbase: return True
        return not (a.disp+a.w <= b.disp or b.disp+b.w <= a.disp)
    return False
def movable(j, seg):
    # j (instr) remonte avant toutes les instr de seg (autre flux)
    for k in seg:
        if k.kind=='N': continue
        if conflict(j, k): return False
        if j.kind=='H' and (j.rd_base & k.wr): return False
        if k.kind=='H' and (k.rd_base & j.wr): return False
    return True
def schedule(L, passes=3, look=8):
    moved_total=0
    for _ in range(passes):
        slot=0; i=0; moved=0
        while i<len(L):
            c=L[i]
            if c.kind=='B':
                slot=0 if (c.barrier or c.mn.startswith('j')) else (slot+1)%4; i+=1; continue
            bad=(c.u>1 and slot!=0) or (c.fus and slot==3)
            if bad:
                for j in range(i+1, min(i+look, len(L))):
                    cj=L[j]
                    if cj.kind=='B': break
                    if cj.kind==c.kind: continue
                    if cj.u==1 and not cj.fus and all(L[k].kind==c.kind for k in range(i,j)) and movable(cj, L[i:j]):
                        L.insert(i, L.pop(j)); moved+=1; c=cj; break
            if c.u>1: slot=3 if slot==0 else 0
            else: slot=(slot+1)%4
            i+=1
        moved_total+=moved
        if not moved: break
    return moved_total
