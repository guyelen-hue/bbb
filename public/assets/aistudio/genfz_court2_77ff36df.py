#!/usr/bin/env python3
# genfz_court2.py — v16 « court2 » (2026-12-15) : fusionne, instruction par instruction, la courbe (fz_cA / fz_cB,
# registres entiers + xmm14-15) et le hachage (fz_hA / fz_hB, xmm0-13 + r15 seulement), tous deux
# compilés par gcc avec des registres réservés (voir fz_parts.c). Produit fz_kern.S.
# Usage : python3 -I genfz_court.py fz_courbe.s fz_hash.s fz_kern.S
# Variante « court » (2026-12-15) : MÊMES instructions, dans le même ordre, mais codées sur moins d'octets
# pour soulager le prédécodage d'Ivy Bridge (16 octets/cycle) :
#  1. registres xmm0-13 du hachage renumérotés (permutation) pour que l'opérande « r/m » soit le plus souvent
#     xmm0-7 (préfixe VEX de 2 octets au lieu de 3), et opérandes des opérations commutatives échangés ;
#  2. emplacements de pile les plus utilisés par le hachage déplacés à moins de 128 octets de rsp
#     (déplacement d'1 octet au lieu de 4) ; la courbe est décalée d'un bloc de D octets (multiple de 32).
import re, sys, random, os
LBL = re.compile(r'^(\.L\w+):$')
JMP = re.compile(r'^(j[a-z]+)\s+(\.L\w+)$')

def lines_of(path):
    return open(path).read().splitlines()

def func(L, name):
    a = L.index(name + ':')
    b = next(k for k in range(a, len(L)) if L[k].startswith('\t.size\t' + name))
    return [l.strip() for l in L[a+1:b] if l.strip() and not l.strip().startswith('.p2align')]

def data_and_syms(L, funcs, tag):
    """tout ce qui n'est pas une fonction (données, constantes) ; renomme les symboles locaux"""
    out, skip = [], False
    for l in L:
        m = re.match(r'^([A-Za-z_.][\w.]*):$', l)
        if m and m.group(1) in funcs: skip = True; continue
        if skip:
            if l.startswith('\t.size\t'): skip = False
            continue
        if l.startswith('\t.ident') or 'GNU-stack' in l or l.startswith('\t.file') or l.startswith('\t.text'): continue
        if re.match(r'\t\.(globl|type)\t(fz_\w+)', l): continue
        out.append(l)
    defined = set()
    for l in out:
        m = re.match(r'^([A-Za-z_.][\w.]*):$', l)
        if m: defined.add(m.group(1))
    return out, defined

def renamer(defined, tag):
    names = sorted(defined, key=len, reverse=True)
    if not names: return lambda s: s
    rx = re.compile(r'(?<![\w.])(' + '|'.join(re.escape(n) for n in names) + r')(?![\w.])')
    return lambda s: rx.sub(lambda m: 'fz%s_%s' % (tag, m.group(1).lstrip('.')), s)

def split_curve(body):
    # tête : jusqu'au premier « subq $N, %rsp »
    h = next(k for k, s in enumerate(body) if re.match(r'subq\t\$\d+, %rsp$', s))
    head = body[:h+1]
    N = int(re.match(r'subq\t\$(\d+)', body[h]).group(1))
    npush = sum(1 for s in head if s.startswith('pushq'))
    r = body.index('ret')
    t = r
    while t - 1 > h and re.match(r'(popq\t%\w+|addq\t\$\d+, %rsp|vzeroupper)$', body[t-1]): t -= 1
    hot, tail, cold = body[h+1:t], body[t:r], body[r+1:]
    for s in hot:
        assert not re.match(r'(push|pop|call|ret)', s), s
        assert not re.search(r'%rsp$', s) or '(' in s, s     # aucune modification de rsp
        assert 'r15' not in s and not re.search(r'%[xy]mm([0-9]|1[0-3])\b', s), s
    for s in head + tail + cold: assert 'r15' not in s, s
    return head, hot, tail, cold, 8 * npush + N

def units(hot, cold):
    pos = {}
    for k, s in enumerate(hot):
        m = LBL.match(s)
        if m: pos[m.group(1)] = k
    cpos = {}
    for k, s in enumerate(cold):
        m = LBL.match(s)
        if m: cpos[m.group(1)] = k
    iv = []
    for k, s in enumerate(hot):
        m = JMP.match(s)
        if not m: continue
        t = m.group(2)
        if t in pos:
            iv.append((min(k, pos[t]), max(k, pos[t])))
        else:
            assert t in cpos, s
            ends = []
            for c in cold[cpos[t]+1:]:
                mm = JMP.match(c)
                if mm and mm.group(2) in pos: ends.append(pos[mm.group(2)])
                if c.startswith('jmp\t') or LBL.match(c): break
            assert ends, 'bloc froid sans retour : ' + t
            iv.append((min([k] + ends), max([k] + ends)))
    iv.sort()
    merged = []
    for a, b in iv:
        if merged and a <= merged[-1][1]: merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else: merged.append((a, b))
    out, k, m = [], 0, 0
    while k < len(hot):
        if m < len(merged) and merged[m][0] == k:
            out.append(hot[k:merged[m][1]+1]); k = merged[m][1] + 1; m += 1
        else:
            out.append([hot[k]]); k += 1
    return out

def split_hash(body):
    assert body[0] == 'pushq\t%r15', body[0]
    # Cadre de pile : gcc 13 et 14 réservent toujours un bloc (subq), gcc 15 s'en passe quand
    # tout tient dans la zone rouge (fz_hB : S = 0, pas de subq, pas de addq). On accepte les deux.
    m = re.match(r'subq\t\$(\d+), %rsp$', body[1])
    S = int(m.group(1)) if m else 0
    if S:
        assert body[-3:] == ['addq\t$%d, %%rsp' % S, 'popq\t%r15', 'ret'], body[-3:]
        hb = body[2:-3]
    else:
        assert body[-2:] == ['popq\t%r15', 'ret'], body[-2:]
        hb = body[1:-2]
    for s in hb:
        assert not re.match(r'(j|call|push|pop|ret)', s), s
        t = s.replace('%rsp', '').replace('%rip', '').replace('%r15', '')
        assert not re.search(r'%[re][a-z0-9]+', t), s
        assert not re.search(r'%[xy]mm1[45]\b', s), s
        assert not re.search(r',\s*%rsp$', s), s          # aucune modification de rsp dans le corps
        for m in re.finditer(r'(-?\d*)\(%rsp\)', s):
            assert int(m.group(1) or 0) >= -128, s       # zone rouge de 128 octets au plus
    # Hf = taille du cadre vue par le hachage (retour non compris) ; son rsp après prologue vaut
    # donc (entrée - Hf), et ses emplacements de 16 octets sont alignés pour cette valeur-là.
    # Dans le noyau fusionné, rsp vaut R ≡ 24 (mod 32), imposé par la courbe : on rattrape l'écart
    # d'alignement en décalant TOUT le bloc du hachage de A octets (A = 0 pour gcc 13/14, 8 pour
    # le fz_hB de gcc 15). Vérifié ci-dessous par assertion dans fused().
    Hf = 8 + S
    A = (-Hf) % 16
    return hb, Hf, A

def shift_rsp(s, d):
    return re.sub(r'(-?\d*)\(%rsp\)', lambda m: '%d(%%rsp)' % (int(m.group(1) or 0) + d), s)

XR = re.compile(r'%xmm(\d+)\b')
COMMUT = {'vpxor', 'vpor', 'vpand', 'vpaddd', 'vpaddq', 'vpmuludq', 'vpcmpeqd', 'vxorps', 'vorps', 'vandps', 'vpaddb'}

def ops_of(s):
    """mnémonique et opérandes AT&T (les parenthèses ne contiennent pas d'espace après la virgule)"""
    p = s.split('\t', 1)
    if len(p) < 2: return p[0], []
    return p[0], [o.strip() for o in re.split(r',\s(?![^()]*\))', p[1])]

def vex_cost(lines, perm):
    """nombre d'instructions qui exigeraient un VEX de 3 octets à cause d'un xmm >= 8 en position r/m"""
    c = 0
    for mn, ops in lines:
        if not mn.startswith('v'): continue
        regs = [perm[int(m.group(1))] if (m := XR.fullmatch(o)) else None for o in ops if not o.startswith('$')]
        if any(r is None for r in regs): continue          # opérande mémoire : r/m = mémoire
        if len(regs) == 3:
            rm, vv = regs[0], regs[1]
            if rm >= 8 and not (mn in COMMUT and vv < 8): c += 1
        elif len(regs) == 2:
            if mn.startswith(('vmovdqa', 'vmovdqu', 'vmovaps', 'vmovups')):
                if regs[0] >= 8 and regs[1] >= 8: c += 1
            elif regs[0] >= 8: c += 1                        # décalage immédiat, pshufd... : r/m = source
    return c

def best_perm(body):
    """permutation de xmm0-13 minimisant vex_cost (descente par échanges, départs multiples, graine fixe)"""
    lines = [ops_of(x) for x in body]
    rng = random.Random(71)
    best = list(range(16)); bc = vex_cost(lines, best)
    for start in range(12):
        p = list(range(16))
        if start:
            q = list(range(14)); rng.shuffle(q); p = q + [14, 15]
        c = vex_cost(lines, p); amel = True
        while amel:
            amel = False
            for i in range(14):
                for j in range(i + 1, 14):
                    p[i], p[j] = p[j], p[i]
                    cc = vex_cost(lines, p)
                    if cc < c: c = cc; amel = True
                    else: p[i], p[j] = p[j], p[i]
        if c < bc: best, bc = p[:], c
    return best, vex_cost(lines, list(range(16))), bc

def apply_perm(s, perm):
    s = XR.sub(lambda m: '%%xmm%d' % perm[int(m.group(1))], s)
    mn, ops = ops_of(s)
    if mn in COMMUT and len(ops) == 3 and all(XR.fullmatch(o) for o in ops):
        a, b = int(XR.fullmatch(ops[0]).group(1)), int(XR.fullmatch(ops[1]).group(1))
        if os.environ.get('K71_PERM', '1') == '1' and a >= 8 and b < 8: s = '%s\t%s, %s, %s' % (mn, ops[1], ops[0], ops[2])
    return s

def rsp_offsets(lines):
    out = []
    for s in lines:
        for m in re.finditer(r'(-?\d*)\(%rsp\)', s): out.append(int(m.group(1) or 0))
    return out

def largeur(x):
    if '%ymm' in x: return 32
    if '%xmm' in x: return 16
    return 8

def plan_pile(curve_lines, hash_body, base, rcm):
    """K71_PILE=1 : v1 (courbe décalée de D, hachage sous la courbe).
    K71_PILE=2 : v2, trous de la fenêtre courte entre les accès de la courbe aussi, et (si rcm) copie de la
    constante de réduction fzc_RCM de la courbe dans la fenêtre. Renvoie D, remap hachage, offset RCM ou None."""
    mode = os.environ.get('K71_PILE', '1')
    wc = {}; occ = []
    lea = None
    for x in curve_lines:
        for m in re.finditer(r'(-?\d*)\(%rsp\)', x):
            o = int(m.group(1) or 0); wc[o] = wc.get(o, 0) + 1
            if x.startswith('lea'): lea = o if lea is None else min(lea, o)
            else: occ.append((o, o + largeur(x)))
    wh = {}
    for o in rsp_offsets(hash_body):
        sl = o - ((o + base - 8) % 16)
        wh[sl] = wh.get(sl, 0) + 1
    assert all((sl + base) % 16 == 8 for sl in wh), 'alignement du hachage inattendu'
    nr = sum(1 for x in curve_lines if 'fzc_RCM(%rip)' in x) if rcm else 0
    best = (0, 0, {}, None)
    for D in range(0, 257, 32):
        perte = sum(3 * w for o, w in wc.items() if -128 <= o <= 127 and not -128 <= o + D <= 127)
        gainc = sum(3 * w for o, w in wc.items() if not -128 <= o <= 127 and -128 <= o + D <= 127)
        if mode == '2':
            pris = [(a + D, b + D) for a, b in occ]
            if lea is not None: pris.append((lea + D, 10 ** 9))
            pris.append((base - 128 + D, 10 ** 9))        # zone d'origine du hachage (et pile au-dessus de la courbe)
            libre = lambda a, b: all(b <= u or a >= v for u, v in pris)
        else:
            lim = min(o for o in wc) + D if wc else 10 ** 9
            libre = lambda a, b: b <= lim
        # candidats : (gain en octets, taille, clé)
        cand = [(3 * w, 16, ('h', k)) for k, w in wh.items()]
        if nr: cand.append((2 * nr, 8, ('r', 0)))
        cand.sort(key=lambda c: (-c[0] / c[1], c[2]))
        pris2 = []; m = {}; ro = None; g = 0
        for gn, sz, key in cand:
            res = 8 if sz == 16 else 0
            for st in range(-128, 128 - sz + 1 if sz == 8 else 121):
                if sz == 16 and st % 16 != 8: continue
                if sz == 8 and st % 8: continue
                if not libre(st, st + sz) or any(not (st + sz <= u or st >= v) for u, v in pris2): continue
                pris2.append((st, st + sz)); g += gn
                if key[0] == 'h': m[key[1]] = st
                else: ro = st
                break
        g += gainc - perte
        if g > best[0]: best = (g, D, m, ro)
    return best[1], best[2], best[3], best[0]

def complexe(x):
    mn, ops = ops_of(x.strip())
    if re.match(r'(adc|sbb|mul|imul|cmov|shld|shrd|xchg|push|pop|ret|call)', mn): return True
    if len(ops) == 2 and '(' in ops[1] and not mn.startswith(('mov', 'vmov')): return True   # lecture-modif-écriture
    return False

def fused(name, curve, hashp, argreg):
    o = ['\t.text', '\t.p2align 6', '\t.globl ' + name, '\t.hidden ' + name, '\t.type %s,@function' % name, name + ':',
         '\tpushq\t%rbp', '\tmovq\t%rsp, %rbp', '\tpushq\t%r15']
    R15S = os.environ.get('K71_R15S', '0')
    if hashp and R15S == 'auto':
        offs = [int(m.group(1) or 0) for x in hashp[0] for m in re.finditer(r'(-?\d*)\(%r15\)', x)]
        R15S = max(range(0, 513, 8), key=lambda S: (sum(1 for v in offs if -128 <= v - S <= 127), -S))
        print('%s : r15 décalé de %d, %d accès sur %d en disp8 (avant %d)' % (name, R15S,
              sum(1 for v in offs if -128 <= v - R15S <= 127), len(offs), sum(1 for v in offs if -128 <= v <= 127)), file=sys.stderr)
    R15S = int(R15S) if hashp else 0
    if hashp: o.append(('\tleaq\t%d(%%%s), %%r15' % (R15S, argreg)) if R15S else ('\tmovq\t%%%s, %%r15' % argreg))
    Hf = hashp[1] if hashp else 0
    AH = hashp[2] if hashp else 0                # rattrapage d'alignement du bloc du hachage (0 ou 8)
    RZ = 128 if hashp else 0                     # zone rouge du hachage, sous son rsp virtuel
    X = Hf + AH + RZ + 8
    while X % 32 != 8: X += 8                   # rsp ≡ 24 (mod 32) : comme à l'entrée d'une fonction alignée 32
    # K71_DOFF=N : décale TOUT le bloc de pile du hachage de N octets (multiple de 16) sans rien
    # changer d'autre, pour tester les conflits de banc L1D de SNB/IVB. On réserve 32 octets de
    # plus (multiple de 32, donc rsp garde son alignement) pour que le haut du bloc reste dans le cadre.
    DOFF = int(os.environ.get('K71_DOFF', '0'))
    assert DOFF % 16 == 0, 'K71_DOFF doit être un multiple de 16'
    if DOFF: X += 32
    o += ['\tandq\t$-32, %rsp', '\tsubq\t$%d, %%rsp' % X]
    if curve:
        head, hot, tail, cold, Fc = curve
        o += ['\t' + s for s in head]
        U = units(hot, cold)
    else:
        U, Fc, tail, cold = [], 0, [], []
    D, remap, rcmo = 0, {}, None
    if hashp:
        if os.environ.get('K71_PERM', '1') == '1': perm, c0, c1 = best_perm(hashp[0])
        else: perm = list(range(16)); c0 = c1 = vex_cost([ops_of(x) for x in hashp[0]], perm)
        hb = [apply_perm(x, perm) for x in hashp[0]]
        print('%s : VEX 3 octets dans le hachage %d -> %d (permutation %s)' % (name, c0, c1, perm[:14]), file=sys.stderr)
        if curve and os.environ.get('K71_PILE', '1') != '0':
            D, remap, rcmo, g = plan_pile(hot + cold, hb, Fc + RZ + AH, os.environ.get('K71_RCM') == '1')
            D += DOFF
            print('%s : D = %d, %d emplacements du hachage rapprochés, RCM %s, %d octets gagnés' % (name, D, len(remap), rcmo, g), file=sys.stderr)
        def hmap(x):
            def f(m):
                o = int(m.group(1) or 0); sl = o - ((o + Fc + RZ + AH - 8) % 16)
                if sl in remap: return '%d(%%rsp)' % (remap[sl] + (o - sl))
                return '%d(%%rsp)' % (o + Fc + RZ + AH + D)
            return re.sub(r'(-?\d*)\(%rsp\)', f, x)
        if R15S: hb = [re.sub(r'(-?\d*)\(%r15\)', lambda m: '%d(%%r15)' % (int(m.group(1) or 0) - R15S), x) for x in hb]
        Hl = [[hmap(x)] for x in hb]
        # Contrôle d'alignement : dans le noyau, rsp vaut R - Fc - D au moment où le hachage
        # s'exécute, avec R ≡ 8 (mod 16). Tout accès ALIGNÉ (vmovdqa/vmovaps) à la pile doit
        # retomber sur une adresse multiple de 16, sinon le noyau plante (#GP).
        for xa, xb in zip(hb, [h[0] for h in Hl]):
            if not re.match(r'v(movdqa|movaps|movapd|movntdq|movntps)', xa): continue
            for m in re.finditer(r'(-?\d*)\(%rsp\)', xb):
                assert (8 - Fc - D + int(m.group(1) or 0)) % 16 == 0, \
                    'hachage mal aligné (Hf=%d AH=%d Fc=%d D=%d) : %s -> %s' % (Hf, AH, Fc, D, xa, xb)
    else:
        Hl = []
    if D:
        o.append('\tsubq\t$%d, %%rsp' % D)
        U = [[shift_rsp(x, D) if not LBL.match(x) else x for x in u] for u in U]
        cold = [shift_rsp(x, D) if not LBL.match(x) else x for x in cold]
        tail = ['addq\t$%d, %%rsp' % D] + tail
    if rcmo is not None:
        # xmm0 n'est pas encore vivant ici (le hachage commence plus bas) ; constante de 8 o recopiée dans la fenêtre
        o += ['\tvmovq\tfzc_RCM(%rip), %xmm0', '\tvmovq\t%%xmm0, %d(%%rsp)' % rcmo]
        U = [[x.replace('fzc_RCM(%rip)', '%d(%%rsp)' % rcmo) for x in u] for u in U]
        cold = [x.replace('fzc_RCM(%rip)', '%d(%%rsp)' % rcmo) for x in cold]
    # entrelacement proportionnel, pondéré par le nombre d'instructions (inchangé)
    # options de décodage (hors canevas, à mesurer) :
    #  K71_GRAIN=G : le hachage est émis par paquets de G instructions (G=1 : entrelacement fin d'origine) ;
    #  K71_DEC=1  : une instruction « complexe » de la courbe (adc, sbb, mul...) n'est émise qu'après au moins
    #               3 instructions simples, pour des groupes de décodage [complexe, simple, simple, simple].
    G = int(os.environ.get('K71_GRAIN', '1')); dec = os.environ.get('K71_DEC') == '1'
    nA = sum(len(u) for u in U); nB = len(Hl)
    i = j = ca = cb = 0; depuis = 9
    while i < len(U) or j < len(Hl):
        prendc = j >= len(Hl) or (i < len(U) and ca * nB <= cb * nA)
        if dec and i < len(U) and j < len(Hl):
            cx = complexe(U[i][0])
            if cx and depuis < 3: prendc = False
            elif cx and ca * nB <= (cb + 6) * nA: prendc = True
        if prendc:
            o += ['\t' + s if not LBL.match(s) else s for s in U[i]]; ca += len(U[i])
            for x in U[i]:
                if not LBL.match(x): depuis = 0 if complexe(x) else depuis + 1
            i += 1
        else:
            for _ in range(min(G, len(Hl) - j)):
                o += ['\t' + Hl[j][0]]; cb += 1; j += 1; depuis += 1
    o += ['\t' + s for s in tail]
    o += ['\tleaq\t-8(%rbp), %rsp', '\tpopq\t%r15', '\tpopq\t%rbp', '\tret']
    o += ['\t' + s if not LBL.match(s) else s for s in cold]
    o.append('\t.size\t%s, .-%s' % (name, name))
    return o

def relabel(seq, tag):
    return [re.sub(r'\.L(\w+)', r'.L%s_\1' % tag, s) for s in seq]

LC, LH = lines_of(sys.argv[1]), lines_of(sys.argv[2])
dc, defc = data_and_syms(LC, {'fz_cA', 'fz_cB', 'fz_cF', 'fz_cB2'}, 'c')
dh, defh = data_and_syms(LH, {'fz_hA', 'fz_hB'}, 'h')
rc, rh = renamer(defc, 'c'), renamer(defh, 'h')
cA = [rc(s) for s in func(LC, 'fz_cA')]; cB = [rc(s) for s in func(LC, 'fz_cB')]
cF = [rc(s) for s in func(LC, 'fz_cF')]; cB2 = [rc(s) for s in func(LC, 'fz_cB2')]
hA = [rh(s) for s in func(LH, 'fz_hA')]; hB = [rh(s) for s in func(LH, 'fz_hB')]
HA, HB = split_hash(hA), split_hash(hB)
out = ['# généré par genfz.py (k71 v15 « coupé en 2 ») — ne pas éditer']
for nm, cv, hp, tag, arg in (('fz_A', cA, HA, 'a', 'rdx'), ('fz_B', cB, HB, 'b', 'rdx'),
                             ('fz_cAx', cA, None, 'ca', None), ('fz_cBx', cB, None, 'cb', None),
                             ('fz_hAx', None, HA, 'ha', 'rdi'), ('fz_hBx', None, HB, 'hb', 'rdi'),
                             ('fz_F', cF, HB, 'f', 'rdx'), ('fz_B2', cB2, HB, 'b2', 'rdx'),
                             ('fz_cFx', cF, None, 'cf', None), ('fz_cB2x', cB2, None, 'cb2', None)):
    c = split_curve(relabel(cv, tag)) if cv else None
    out += fused(nm, c, hp, arg)
out += [rc(l) for l in dc] + [rh(l) for l in dh] + ['\t.section\t.note.GNU-stack,"",@progbits']
open(sys.argv[3], 'w').write('\n'.join(out) + '\n')
print('fz_kern.S écrit ; données courbe', len(defc), 'symboles, hachage', len(defh))
