#!/usr/bin/env python3
"""
Itération 13 — Script indépendant d'audit et de reproductibilité scientifique
Vérifie les paramètres secp256k1, les affirmations des itérations 1 à 12,
et les corrections de l'audit critique précédent.

Exécution : python3 research/audit_secp256k1.py
Sortie brute : research/audit_results.json
"""

from __future__ import annotations
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ==============================================================================
# 0. PARAMÈTRES OFFICIELS secp256k1 (SEC 2 v2)
# ==============================================================================
P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
G = (GX, GY)
B_CURVE = 7
LAM = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72
BETA = 0x7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE

BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


# ==============================================================================
# OUTILS ARITHMÉTIQUES, EC, HASH160, STATISTIQUES
# ==============================================================================
def ec_add(p1: Optional[Tuple[int, int]], p2: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % P == 0:
            return None
        s = (3 * x1 * x1 * pow(2 * y1, -1, P)) % P
    else:
        s = ((y2 - y1) * pow(x2 - x1, -1, P)) % P
    x3 = (s * s - x1 - x2) % P
    y3 = (s * (x1 - x3) - y1) % P
    return (x3, y3)


def ec_neg(pt: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    if pt is None:
        return None
    return (pt[0], (P - pt[1]) % P)


def ec_mul(k: int, pt: Optional[Tuple[int, int]] = G) -> Optional[Tuple[int, int]]:
    k %= N
    res = None
    addend = pt
    while k > 0:
        if k & 1:
            res = ec_add(res, addend)
        addend = ec_add(addend, addend)
        k >>= 1
    return res


def ec_batch_add_g(start_pt: Tuple[int, int], count: int) -> List[Tuple[int, int]]:
    """Calcule start_pt, start_pt + G, ..., start_pt + (count-1)G rapidement via inversion groupée."""
    # On utilise des coordonnées jacobiennes -> conversion affine par batch pour la rapidité.
    pts_j: List[Tuple[int, int, int]] = []
    X1, Y1, Z1 = start_pt[0], start_pt[1], 1
    pts_j.append((X1, Y1, Z1))
    for _ in range(count - 1):
        # Mixed addition (X1,Y1,Z1) + (GX, GY, 1)
        Z1Z1 = (Z1 * Z1) % P
        U2 = (GX * Z1Z1) % P
        S2 = (GY * Z1 * Z1Z1) % P
        H = (U2 - X1) % P
        if H == 0:
            # Fallback rare
            aff = (X1 * pow(Z1Z1, -1, P) % P, Y1 * pow(Z1 * Z1Z1, -1, P) % P)
            nxt = ec_add(aff, G)
            if nxt is None:
                raise ValueError("Hit point at infinity in sequential generation")
            X1, Y1, Z1 = nxt[0], nxt[1], 1
        else:
            HH = (H * H) % P
            I = (4 * HH) % P
            J = (H * I) % P
            r = (2 * (S2 - Y1)) % P
            V = (X1 * I) % P
            X3 = (r * r - J - 2 * V) % P
            Y3 = (r * (V - X3) - 2 * Y1 * J) % P
            Z3 = ((Z1 + H) * (Z1 + H) - Z1Z1 - HH) % P
            X1, Y1, Z1 = X3, Y3, Z3
        pts_j.append((X1, Y1, Z1))

    # Inversion de Montgomery sur tous les Z
    prefix = [1] * count
    acc = 1
    for i, (_, _, z) in enumerate(pts_j):
        prefix[i] = acc
        acc = (acc * z) % P
    inv_acc = pow(acc, -1, P)
    out: List[Tuple[int, int]] = []
    for i in range(count - 1, -1, -1):
        x, y, z = pts_j[i]
        iz = (inv_acc * prefix[i]) % P
        inv_acc = (inv_acc * z) % P
        iz2 = (iz * iz) % P
        iz3 = (iz2 * iz) % P
        out.append(((x * iz2) % P, (y * iz3) % P))
    out.reverse()
    return out


def ser_compressed(pt: Tuple[int, int]) -> bytes:
    prefix = b"\x02" if (pt[1] & 1) == 0 else b"\x03"
    return prefix + pt[0].to_bytes(32, "big")


def hash160_bytes(data: bytes) -> bytes:
    sha = hashlib.sha256(data).digest()
    r = hashlib.new("ripemd160")
    r.update(sha)
    return r.digest()


def hash160_pt(pt: Tuple[int, int]) -> bytes:
    return hash160_bytes(ser_compressed(pt))


def base58check_p2pkh(h160: bytes) -> str:
    payload = b"\x00" + h160
    chk = hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4]
    raw = payload + chk
    num = int.from_bytes(raw, "big")
    chars = []
    while num > 0:
        num, rem = divmod(num, 58)
        chars.append(BASE58_ALPHABET[rem])
    pad = 0
    for b in raw:
        if b == 0:
            pad += 1
        else:
            break
    return "1" * pad + "".join(reversed(chars))


def popcount_xor(a: bytes, b: bytes) -> int:
    return (int.from_bytes(a, "big") ^ int.from_bytes(b, "big")).bit_count()


def wilson_ci(k: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    phat = k / total
    denom = 1.0 + z * z / total
    center = (phat + z * z / (2.0 * total)) / denom
    half = z * math.sqrt((phat * (1.0 - phat) + z * z / (4.0 * total)) / total) / denom
    return (center - half, center + half)


def mean_ci95(values: List[float]) -> Tuple[float, float]:
    m = statistics.mean(values)
    sd = statistics.stdev(values)
    half = 1.959963984540054 * sd / math.sqrt(len(values))
    return (m - half, m + half)


def miller_rabin(num: int, rounds: int = 50, seed: int = 1337) -> bool:
    if num < 2:
        return False
    for sp in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47):
        if num == sp:
            return True
        if num % sp == 0:
            return False
    d = num - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    rng = random.Random(seed)
    for _ in range(rounds):
        a = rng.randrange(2, num - 1)
        x = pow(a, d, num)
        if x == 1 or x == num - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % num
            if x == num - 1:
                break
        else:
            return False
    return True


def trial_factor(val: int, bound: int = 1_000_000) -> Tuple[Dict[int, int], int]:
    facs: Dict[int, int] = {}
    rem = val
    d = 2
    while d * d <= rem and d <= bound:
        while rem % d == 0:
            facs[d] = facs.get(d, 0) + 1
            rem //= d
        d += 1 if d == 2 else 2
    return facs, rem


def chi2_p_df1(chi2: float) -> float:
    return math.erfc(math.sqrt(max(0.0, chi2) / 2.0))


def chi2_p_df2(chi2: float) -> float:
    return math.exp(-max(0.0, chi2) / 2.0)


# ==============================================================================
# PHASE 1 : PARAMÈTRES secp256k1 & VECTEUR DE TEST
# ==============================================================================
def verify_params() -> Dict:
    on_curve = (GY * GY - (GX * GX * GX + B_CURVE)) % P == 0
    order_ok = ec_mul(N, G) is None
    end_ok = (LAM * LAM + LAM + 1) % N == 0 and pow(BETA, 3, P) == 1
    lam_g = ec_mul(LAM, G)
    endo_g_ok = lam_g == ((BETA * GX) % P, GY)
    h1 = hash160_pt(G)
    addr1 = base58check_p2pkh(h1)
    return {
        "G_on_curve": on_curve,
        "nG_is_O": order_ok,
        "glv_poly_ok": end_ok,
        "glv_point_ok": endo_g_ok,
        "k1_hash160": h1.hex(),
        "k1_address": addr1,
        "k1_matches_expected": addr1 == "1BgGZ9tcN4rm9KBzDn7KprQz87SZ26SAMH",
        "ripemd160_backend": "hashlib.new('ripemd160')",
    }


# ==============================================================================
# ITÉRATION 1 : I ∩ (-I mod n), PLIAGE CENTRÉ (B), DISTANCE HAMMING P/-P (A)
# ==============================================================================
def audit_iter1(seed: int = 20261301) -> Dict:
    overlaps = {}
    for b in (71, 135, 160, 253, 254, 255, 256):
        A = 1 << (b - 1)
        B = (1 << b) - 1
        if B < N:
            ov = max(0, min(B, N - A) - max(A, N - B) + 1)
            overlaps[f"b={b}"] = {"clamped": False, "overlap": ov, "log2": round(math.log2(ov), 2) if ov else None}
        else:
            ov_clamped = max(0, min(N - 1, N - A) - max(A, 1) + 1)
            wrap_hi = B - N
            ov_unclamped = (N - 1) - max(A, N - wrap_hi) + 1
            overlaps[f"b={b}_clamped_to_n-1"] = {"overlap": ov_clamped}
            overlaps[f"b={b}_unclamped_mod_n"] = {
                "wrapped_hi": str(wrap_hi),
                "overlap": str(ov_unclamped),
                "log2": round(math.log2(ov_unclamped), 2),
            }

    # Test de pliage centré en Régime B : 200 intervalles indépendants, N = 2048
    rng = random.Random(seed)
    N_int = 2048
    folded_evals = []
    exh_evals = []
    for _ in range(200):
        A = rng.randrange(1 << 40, 1 << 70)
        k_secret = rng.randrange(A, A + N_int)
        M = A + N_int // 2
        d_true = k_secret - M
        # Recherche exhaustive depuis A : |k_secret - A| + 1
        exh_evals.append(k_secret - A + 1)
        # Recherche pliée centrée : |d_true| + 1 (0 testé en 1 étape, ±d testé en 1 étape)
        folded_evals.append(abs(d_true) + 1)

    # Régime A : Hamming entre HASH160(comp(P)) et HASH160(comp(-P)) sur 10 000 paires
    n_pairs = 10_000
    base_k = rng.randrange(1 << 70, 1 << 71)
    pts = ec_batch_add_g(ec_mul(base_k, G), n_pairs)
    hammings = []
    same_first_byte = 0
    same_lsb = 0
    for pt in pts:
        x_bytes = pt[0].to_bytes(32, "big")
        p_even = (pt[1] & 1) == 0
        h_pos = hash160_bytes((b"\x02" if p_even else b"\x03") + x_bytes)
        h_neg = hash160_bytes((b"\x03" if p_even else b"\x02") + x_bytes)
        hammings.append(popcount_xor(h_pos, h_neg))
        if h_pos[0] == h_neg[0]:
            same_first_byte += 1
        if (h_pos[-1] & 1) == (h_neg[-1] & 1):
            same_lsb += 1

    # Vérification que 2^256 - 1 - N = exact overlap à b=255
    exact_255_formula = ((1 << 256) - 1 - N) == overlaps["b=255"]["overlap"]

    return {
        "seed": seed,
        "overlaps": overlaps,
        "exact_b255_equals_2p256_minus_1_minus_n": exact_255_formula,
        "regime_B_folded_scan_200_trials_N2048": {
            "exh_mean": round(statistics.mean(exh_evals), 2),
            "folded_mean": round(statistics.mean(folded_evals), 2),
            "folded_ci95": [round(v, 2) for v in mean_ci95(folded_evals)],
            "ratio_exh_over_folded": round(statistics.mean(exh_evals) / statistics.mean(folded_evals), 4),
            "ratio_theo_mean_over_folded": round((N_int / 2) / statistics.mean(folded_evals), 4),
        },
        "regime_A_hash160_P_vs_negP_10000_pairs": {
            "base_k_hex": hex(base_k),
            "mean_hamming": round(statistics.mean(hammings), 4),
            "hamming_ci95": [round(v, 4) for v in mean_ci95(hammings)],
            "same_first_byte": same_first_byte,
            "same_first_byte_expected": round(n_pairs / 256, 2),
            "same_first_byte_ci95": [round(v, 5) for v in wilson_ci(same_first_byte, n_pairs)],
            "same_lsb": same_lsb,
            "same_lsb_ci95": [round(v, 4) for v in wilson_ci(same_lsb, n_pairs)],
        },
    }


# ==============================================================================
# ITÉRATION 2 : RÉSEAU GLV ET COLLISIONS EXACTES DANS I × I
# ==============================================================================
def gauss_reduce(u: Tuple[int, int], v: Tuple[int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1]
    if dot(u, u) > dot(v, v):
        u, v = v, u
    while True:
        num, den = dot(u, v), dot(u, u)
        mu = (num + den // 2) // den if num >= 0 else -((-num + den // 2) // den)
        if mu == 0:
            break
        v = (v[0] - mu * u[0], v[1] - mu * u[1])
        if dot(v, v) < dot(u, u):
            u, v = v, u
    return u, v


def audit_iter2() -> Dict:
    u, v = gauss_reduce((N, 0), (-LAM, 1))
    det = abs(u[0] * v[1] - u[1] * v[0])
    # Vérifier que u et v satisfont x + y*LAM = 0 mod N
    in_lat = ((u[0] + u[1] * LAM) % N == 0) and ((v[0] + v[1] * LAM) % N == 0)
    # Vérifier l'unicité de u (au signe près) comme vecteur minimal
    u_norm2 = u[0] * u[0] + u[1] * u[1]
    v_norm2 = v[0] * v[0] + v[1] * v[1]
    report_u_abs = (64502973549206556628585045361533709077, 303414439467246543595250775667605759171)
    matches_report = (abs(u[0]), abs(u[1])) == report_u_abs

    # Énumération exacte par bornes de Cramer dans le parallélogramme [-B, B]^2
    def enum_collisions(A: int, B: int) -> Tuple[int, Optional[Tuple[int, int, str]]]:
        # Pour (x, y) = c1*u + c2*v dans [-B, B]^2, on borne |c1|, |c2| via matrice inverse
        # c1 = (x*v1 - y*v0)/det_s, c2 = (-x*u1 + y*u0)/det_s
        det_s = u[0] * v[1] - u[1] * v[0]
        c1_max = (B * (abs(v[1]) + abs(v[0])) + abs(det_s) - 1) // abs(det_s) + 1
        c2_max = (B * (abs(u[1]) + abs(u[0])) + abs(det_s) - 1) // abs(det_s) + 1
        count = 0
        sample = None
        for c1 in range(-c1_max, c1_max + 1):
            for c2 in range(-c2_max, c2_max + 1):
                if c1 == 0 and c2 == 0:
                    continue
                x = c1 * u[0] + c2 * v[0]
                y = c1 * u[1] + c2 * v[1]
                ax, ay = abs(x), abs(y)
                if A <= ax <= B and A <= ay <= B:
                    count += 1
                    if sample is None:
                        rel = "k2=lam*k1" if (x * y < 0 and (ax - LAM * ay) % N == 0) else (
                            "k2=lam^2*k1" if x * y < 0 else (
                                "k2=-lam*k1" if (ax + LAM * ay) % N == 0 else "k2=-lam^2*k1"
                            )
                        )
                        sample = (str(ax), str(ay), rel)
        return count, sample

    # Remarque : chaque vecteur (x, y) avec x > 0 donne une paire ordonnée (k1, k2) = (|x|, |y|)
    # sous l'un des 4 multiplicateurs ; (x, y) et (-x, -y) représentent la MÊME paire (|x|, |y|),
    # mais (k1, k2) et (k2, k1) correspondent à lam vs lam^2 (donc 1 vecteur avec signe + sur x = 1 paire ordonnée (k1, k2) -> en divisant par 2 pour l'antipode (-x,-y)).
    dyadic_counts = {}
    for b in (127, 128, 129, 130, 131, 132):
        A, B = 1 << (b - 1), (1 << b) - 1
        cnt_signed, sample = enum_collisions(A, B)
        # Nombre de paires ordonnées distinctes (k1, k2) ∈ I×I telles que k2 ∈ {±λk1, ±λ²k1}
        # Note: cnt_signed compte (x, y) ET (-x, -y), mais pour x, y > 0 vs x, y < 0 :
        # Si x > 0, y < 0 : (x, |y|) vérifie x - λ|y| = 0 ⇒ k1=|y|, k2=x (lam) ET (|y|, x) vérifie |y| - λ²x = 0 (lam²).
        # Donc chaque paire antipodale {(x,y), (-x,-y)} donne 2 paires ordonnées (k1,k2) et (k2,k1) !
        # Par conséquent cnt_signed == nombre exact de paires ordonnées (k1, k2) ∈ I×I !
        n_int = 1 << (b - 1)
        expected = 4.0 * (n_int * n_int) / N
        dyadic_counts[f"b={b}"] = {
            "exact_ordered_pairs_in_IxI": cnt_signed,
            "expected_4N2_over_n": round(expected, 3),
            "sample": sample,
        }

    # Cas [1, 2^128 - 1] (non dyadique)
    full_128_in = (1 <= abs(u[0]) < (1 << 128)) and (1 <= abs(u[1]) < (1 << 128))

    return {
        "u": [str(u[0]), str(u[1])],
        "v": [str(v[0]), str(v[1])],
        "det_equals_n": det == N,
        "basis_in_lattice": in_lat,
        "u_matches_report": matches_report,
        "u_L2_bits": round(math.log2(u_norm2) / 2, 3),
        "v_L2_bits": round(math.log2(v_norm2) / 2, 3),
        "u_is_strictly_shorter_than_v": u_norm2 < v_norm2,
        "collision_in_full_1_to_2p128_minus_1": full_128_in,
        "dyadic_collisions": dyadic_counts,
    }


# ==============================================================================
# ITÉRATION 3 : RÉPLICATION DES INVARIANTS MODULAIRES (50 000 POINTS)
# ==============================================================================
def audit_iter3(seed: int = 20261303) -> Dict:
    rng = random.Random(seed)
    exp_bits = [70, 130, 160, 200, 240]
    per_interval = 10_000
    exp_p = (P - 1) // 2

    # Compteurs globaux : pour parité de k (0=pair, 1=impair) vs propriété binaire / mod 3
    counts_2 = {name: [[0, 0], [0, 0]] for name in ("x_mod2", "y_mod2", "leg_x", "leg_y")}
    counts_3 = [[0, 0, 0], [0, 0, 0]]
    per_interval_leg_x = {}

    for eb in exp_bits:
        start_k = rng.randrange(1 << (eb - 1), 1 << eb)
        pts = ec_batch_add_g(ec_mul(start_k, G), per_interval)
        sub_lx = [[0, 0], [0, 0]]
        for idx, (x, y) in enumerate(pts):
            kp = (start_k + idx) & 1
            xm2 = x & 1
            ym2 = y & 1
            lx = 1 if pow(x, exp_p, P) == 1 else 0
            ly = 1 if pow(y, exp_p, P) == 1 else 0
            counts_2["x_mod2"][kp][xm2] += 1
            counts_2["y_mod2"][kp][ym2] += 1
            counts_2["leg_x"][kp][lx] += 1
            counts_2["leg_y"][kp][ly] += 1
            sub_lx[kp][lx] += 1
            counts_3[(start_k + idx) % 2][x % 3] += 1
        # chi2 2x2 sur leg_x pour cet intervalle
        tot = per_interval
        chi2_i = 0.0
        for r in (0, 1):
            rs = sum(sub_lx[r])
            for c in (0, 1):
                cs = sub_lx[0][c] + sub_lx[1][c]
                ex = rs * cs / tot
                chi2_i += (sub_lx[r][c] - ex) ** 2 / ex
        per_interval_leg_x[f"2^{eb}"] = {"chi2": round(chi2_i, 4), "p": round(chi2_p_df1(chi2_i), 4)}

    stats_2 = {}
    for name, tab in counts_2.items():
        tot = sum(sum(r) for r in tab)
        chi2 = 0.0
        for r in (0, 1):
            rs = sum(tab[r])
            for c in (0, 1):
                cs = tab[0][c] + tab[1][c]
                ex = rs * cs / tot
                chi2 += (tab[r][c] - ex) ** 2 / ex
        p_val = chi2_p_df1(chi2)
        stats_2[name] = {
            "table": tab,
            "chi2_df1": round(chi2, 4),
            "p_value": round(p_val, 5),
            "p_bonferroni_5": round(min(1.0, p_val * 5), 5),
        }

    tot3 = sum(sum(r) for r in counts_3)
    chi2_3 = 0.0
    for r in (0, 1):
        rs = sum(counts_3[r])
        for c in (0, 1, 2):
            cs = counts_3[0][c] + counts_3[1][c]
            ex = rs * cs / tot3
            chi2_3 += (counts_3[r][c] - ex) ** 2 / ex
    p3 = chi2_p_df2(chi2_3)

    return {
        "seed": seed,
        "total_points": len(exp_bits) * per_interval,
        "binary_tests": stats_2,
        "x_mod3_vs_k_mod2": {
            "table": counts_3,
            "chi2_df2": round(chi2_3, 4),
            "p_value": round(p3, 5),
            "p_bonferroni_5": round(min(1.0, p3 * 5), 5),
        },
        "leg_x_per_interval": per_interval_leg_x,
    }


# ==============================================================================
# ITÉRATION 4 : COUVERTURE BSGS PLIÉ + DISTRIBUTION DU RATIO 1,500×
# ==============================================================================
def audit_iter4(seed: int = 20261304) -> Dict:
    # 1. Contre-exemple couverture unilatérale
    N_ex, m_ex = 100, 5
    W_ex = 2 * m_ex + 1
    covered = set()
    for i in range(10):
        for j in range(-m_ex, m_ex + 1):
            d = i * W_ex + j
            if -N_ex // 2 <= d <= N_ex // 2:
                covered.add(d)
    full = set(range(-N_ex // 2, N_ex // 2 + 1))
    missed = sorted(full - covered)

    # 2. Couverture exacte avec décalage Q0 = Q - A*G (d in [0, N-1])
    N_sh, m_sh = 8192, 45
    W_sh = 2 * m_sh + 1
    G_sh = (N_sh + W_sh - 1) // W_sh
    cov_sh = set()
    for i in range(G_sh):
        center = m_sh + i * W_sh
        for j in range(-m_sh, m_sh + 1):
            d = center + j
            if 0 <= d < N_sh:
                cov_sh.add(d)
    shifted_complete = len(cov_sh) == N_sh

    # 3. Monte Carlo (10 000 répétitions de blocs de 10 essais) à N = 32768
    rng = random.Random(seed)
    N_mc = 32768
    m_std_wc = math.isqrt(N_mc)  # 181
    m_std_avg = round(math.sqrt(N_mc / 2))  # 128
    m_fld_wc = math.isqrt(N_mc // 2)  # 128
    m_fld_avg = math.isqrt(N_mc // 4)  # 90

    def sim_block_ratio(m_std: int, m_fld: int, W_f: int, trials: int = 10, reps: int = 10_000) -> Dict:
        ratios = []
        ge_150 = 0
        for _ in range(reps):
            s_sum = 0
            f_sum = 0
            for _ in range(trials):
                d = rng.randrange(N_mc)
                s_sum += m_std + (d // m_std) + 1
                f_sum += m_fld + (d // W_f) + 1
            r = s_sum / f_sum
            ratios.append(r)
            if r >= 1.500:
                ge_150 += 1
        return {
            "mean_ratio": round(statistics.mean(ratios), 4),
            "std_ratio": round(statistics.stdev(ratios), 4),
            "prob_ratio_ge_1.500": round(ge_150 / reps, 4),
            "ratio_p05_p95": [
                round(sorted(ratios)[int(0.05 * reps)], 4),
                round(sorted(ratios)[int(0.95 * reps)], 4),
            ],
        }

    return {
        "seed": seed,
        "one_sided_centered_bug_N100_m5": {
            "total_d": len(full),
            "missed_count": len(missed),
            "missed_range": [missed[0], missed[-1]],
        },
        "shifted_origin_complete_N8192_m45": shifted_complete,
        "monte_carlo_ratio_10trials_N32768": {
            "wc_opt_vs_wc_opt_m181_vs_m128": sim_block_ratio(m_std_wc, m_fld_wc, 2 * m_fld_wc + 1),
            "avg_opt_vs_avg_opt_m128_vs_m90": sim_block_ratio(m_std_avg, m_fld_avg, 2 * m_fld_avg + 1),
            "asym_std_wc_vs_fld_avg_m181_vs_m90": sim_block_ratio(m_std_wc, m_fld_avg, 2 * m_fld_avg + 1),
        },
    }


# ==============================================================================
# ITÉRATIONS 5 & 6 : BIAIS 160 BITS, AVALANCHE & RÉPLICATION LSB (50 000 PAIRES)
# ==============================================================================
def audit_iter5_and_6(seed: int = 20261306) -> Dict:
    rng = random.Random(seed)
    n_seq = 50_000
    base_k = rng.randrange(1 << 70, 1 << 71)
    pts = ec_batch_add_g(ec_mul(base_k, G), n_seq + 1)
    hashes = [hash160_pt(pt) for pt in pts]

    # Itération 5 : biais des 160 bits sur les 8 192 premiers scalaires
    n_bias = 8192
    bit_ones = [0] * 160
    for h in hashes[:n_bias]:
        val = int.from_bytes(h, "big")
        for b in range(160):
            if (val >> b) & 1:
                bit_ones[b] += 1
    z_scores = [(c - n_bias / 2) / math.sqrt(n_bias * 0.25) for c in bit_ones]
    over_196 = sum(1 for z in z_scores if abs(z) > 1.959963984540054)
    # Bonferroni pour 160 tests : |z| > 3.606 (alpha = 0.05/160)
    z_bonf = 3.606
    over_bonf = sum(1 for z in z_scores if abs(z) > z_bonf)

    # Avalanche kG -> (k+1)G sur 4 000 transitions
    aval = [popcount_xor(hashes[i], hashes[i + 1]) for i in range(4000)]

    # Itération 6 : RÉPLICATION LSB sur 50 000 transitions consécutives
    same_lsb_seq = sum(1 for i in range(n_seq) if (hashes[i][-1] & 1) == (hashes[i + 1][-1] & 1))
    z_lsb_seq = (same_lsb_seq - n_seq / 2) / math.sqrt(n_seq * 0.25)
    p_lsb_seq = math.erfc(abs(z_lsb_seq) / math.sqrt(2.0))

    # Homomorphisme approché : 2 000 paires aléatoires (k1, k2)
    n_hom = 2000
    xor_hits = 0
    add_hits = 0
    lsb_hom_hits = 0
    for _ in range(n_hom):
        k1 = rng.randrange(1 << 40, 1 << 70)
        k2 = rng.randrange(1 << 40, 1 << 70)
        h1 = hash160_pt(ec_mul(k1, G))
        h2 = hash160_pt(ec_mul(k2, G))
        h12 = hash160_pt(ec_mul(k1 + k2, G))
        i1 = int.from_bytes(h1, "big")
        i2 = int.from_bytes(h2, "big")
        i12 = int.from_bytes(h12, "big")
        if (i1 ^ i2) == i12:
            xor_hits += 1
        if ((i1 + i2) & ((1 << 160) - 1)) == i12:
            add_hits += 1
        if ((i1 ^ i2) & 1) == (i12 & 1):
            lsb_hom_hits += 1
    z_lsb_hom = (lsb_hom_hits - n_hom / 2) / math.sqrt(n_hom * 0.25)

    # Aussi calculer le z-score exact du chiffre 536 / 1000 du rapport initial
    z_rep_536 = (536 - 500) / math.sqrt(1000 * 0.25)
    p_rep_536 = math.erfc(abs(z_rep_536) / math.sqrt(2.0))

    return {
        "seed": seed,
        "base_k_hex": hex(base_k),
        "iter5_bit_bias_N8192": {
            "mean_abs_z": round(statistics.mean(abs(z) for z in z_scores), 4),
            "min_z": round(min(z_scores), 3),
            "max_z": round(max(z_scores), 3),
            "bits_abs_z_gt_1.96": over_196,
            "expected_uncorrected": 8.0,
            "bits_abs_z_gt_bonferroni_3.606": over_bonf,
        },
        "iter5_avalanche_4000": {
            "mean_hamming": round(statistics.mean(aval), 4),
            "ci95": [round(v, 4) for v in mean_ci95(aval)],
            "min": min(aval),
            "max": max(aval),
        },
        "iter6_reported_536_of_1000": {
            "z": round(z_rep_536, 3),
            "p_two_sided": round(p_rep_536, 4),
        },
        "iter6_replication_lsb_consecutive_50000": {
            "same_lsb": same_lsb_seq,
            "total": n_seq,
            "rate": round(same_lsb_seq / n_seq, 5),
            "ci95_wilson": [round(v, 5) for v in wilson_ci(same_lsb_seq, n_seq)],
            "z": round(z_lsb_seq, 3),
            "p_two_sided": round(p_lsb_seq, 5),
        },
        "iter6_homomorphism_2000_pairs": {
            "xor_hits": xor_hits,
            "add_mod_2p160_hits": add_hits,
            "lsb_xor_hits": lsb_hom_hits,
            "lsb_xor_ci95": [round(v, 4) for v in wilson_ci(lsb_hom_hits, n_hom)],
            "lsb_xor_z": round(z_lsb_hom, 3),
            "lsb_xor_p": round(math.erfc(abs(z_lsb_hom) / math.sqrt(2.0)), 4),
        },
    }


# ==============================================================================
# ITÉRATION 7 : POLYNÔME DE SOMMATION DE SEMAEV S3
# ==============================================================================
def S3(x1: int, x2: int, x3: int) -> int:
    """S3(x1, x2, x3) pour y^2 = x^3 + b (a = 0 sur secp256k1)."""
    return (
        (x1 - x2) ** 2 * x3 * x3
        - 2 * ((x1 + x2) * x1 * x2 + 2 * B_CURVE) * x3
        + (x1 * x2) ** 2
        - 4 * B_CURVE * (x1 + x2)
    ) % P


def tonelli_shanks(n_val: int) -> Optional[int]:
    """Racine carrée mod P. Pour secp256k1, P ≡ 3 (mod 4)."""
    n_val %= P
    if n_val == 0:
        return 0
    if pow(n_val, (P - 1) // 2, P) != 1:
        return None
    return pow(n_val, (P + 1) // 4, P)


def audit_iter7(seed: int = 20261307) -> Dict:
    rng = random.Random(seed)
    zeros_valid = 0
    sym_ok = 0
    roots_match = 0
    fp_rand = 0
    trials = 200
    for _ in range(trials):
        k1 = rng.randrange(1, 1 << 40)
        k2 = rng.randrange(1, 1 << 40)
        P1, P2 = ec_mul(k1, G), ec_mul(k2, G)
        P_sum = ec_add(P1, P2)
        P_diff = ec_add(P1, ec_neg(P2))
        if S3(P1[0], P2[0], P_sum[0]) == 0 and S3(P1[0], P2[0], P_diff[0]) == 0:
            zeros_valid += 1
        if S3(P1[0], P2[0], P_sum[0]) == S3(P_sum[0], P1[0], P2[0]) == S3(P2[0], P_sum[0], P1[0]):
            sym_ok += 1
        # Résolution quadratique en x3
        x1, x2 = P1[0], P2[0]
        A_q = ((x1 - x2) ** 2) % P
        B_q = (-2 * ((x1 + x2) * x1 * x2 + 2 * B_CURVE)) % P
        C_q = ((x1 * x2) ** 2 - 4 * B_CURVE * (x1 + x2)) % P
        disc = (B_q * B_q - 4 * A_q * C_q) % P
        sd = tonelli_shanks(disc)
        if sd is not None and A_q != 0:
            inv2A = pow((2 * A_q) % P, -1, P)
            r1 = ((-B_q + sd) * inv2A) % P
            r2 = ((-B_q - sd) * inv2A) % P
            if {r1, r2} == {P_sum[0], P_diff[0]}:
                roots_match += 1
        rx = rng.randrange(1, P)
        if S3(P1[0], P2[0], rx) == 0 and rx not in (P_sum[0], P_diff[0]):
            fp_rand += 1

    return {
        "seed": seed,
        "formula_a0": "(x1-x2)^2*x3^2 - 2*((x1+x2)*x1*x2 + 2*b)*x3 + (x1*x2)^2 - 4*b*(x1+x2)",
        "deg_each_var": 2,
        "total_deg": 4,
        "trials": trials,
        "zeros_valid_sum_and_diff": zeros_valid,
        "symmetry_ok": sym_ok,
        "quadratic_roots_exact_match": roots_match,
        "false_positives_random": fp_rand,
    }


# ==============================================================================
# ITÉRATION 8 : GÉOMÉTRIE 2D GLV (BABAI)
# ==============================================================================
def audit_iter8(seed: int = 20261308) -> Dict:
    u, v = gauss_reduce((N, 0), (-LAM, 1))
    det = u[0] * v[1] - u[1] * v[0]

    def round_div(num: int, den: int) -> int:
        if den < 0:
            num, den = -num, -den
        return (num + den // 2) // den if num >= 0 else -((-num + den // 2) // den)

    def glv_decomp(k: int) -> Tuple[int, int]:
        c1 = round_div(k * v[1], det)
        c2 = round_div(-k * u[1], det)
        k1 = k - c1 * u[0] - c2 * v[0]
        k2 = -c1 * u[1] - c2 * v[1]
        assert (k1 + k2 * LAM - k) % N == 0
        return k1, k2

    rng = random.Random(seed)
    res = {}
    for b in (71, 128, 130, 135, 140, 160):
        A, B = 1 << (b - 1), (1 << b) - 1
        k1s, k2s = [], []
        for _ in range(1000):
            k1, k2 = glv_decomp(rng.randrange(A, B + 1))
            k1s.append(k1)
            k2s.append(k2)
        w1 = max(1, max(k1s) - min(k1s))
        w2 = max(1, max(k2s) - min(k2s))
        res[f"b={b}"] = {
            "w1_bits": round(math.log2(w1), 2),
            "w2_bits": round(math.log2(w2), 2),
            "box_area_bits": round(math.log2(w1) + math.log2(w2), 2),
            "interval_bits": b - 1,
        }
    return {"seed": seed, "samples_per_b": 1000, "boxes": res}


# ==============================================================================
# ITÉRATION 9 : FACTORISATION INDÉPENDANTE DE p-1, n-1, TWIST, DEGRÉ PLONGEMENT
# ==============================================================================
def audit_iter9() -> Dict:
    t = P + 1 - N
    twist_n = P + 1 + t
    f_pm1, r_pm1 = trial_factor(P - 1, 1_000_000)
    f_nm1, r_nm1 = trial_factor(N - 1, 1_000_000)
    f_pp1, r_pp1 = trial_factor(P + 1, 1_000_000)
    f_np1, r_np1 = trial_factor(N + 1, 1_000_000)
    f_tw, r_tw = trial_factor(twist_n, 1_000_000)
    emb = None
    cur = 1
    for k in range(1, 2001):
        cur = (cur * P) % N
        if cur == 1:
            emb = k
            break

    return {
        "p_is_prime_MR50": miller_rabin(P, 50),
        "n_is_prime_MR50": miller_rabin(N, 50),
        "frobenius_trace_hex": hex(t),
        "p_minus_1_le_1e6": {"factors": f_pm1, "rem_bits": r_pm1.bit_length(), "rem_prime_MR50": miller_rabin(r_pm1, 50)},
        "n_minus_1_le_1e6": {"factors": f_nm1, "rem_bits": r_nm1.bit_length(), "rem_prime_MR50": miller_rabin(r_nm1, 50)},
        "p_plus_1_le_1e6": {"factors": f_pp1, "rem_bits": r_pp1.bit_length(), "rem_prime_MR50": miller_rabin(r_pp1, 50)},
        "n_plus_1_le_1e6": {"factors": f_np1, "rem_bits": r_np1.bit_length(), "rem_prime_MR50": miller_rabin(r_np1, 50)},
        "twist_order_le_1e6": {"factors": f_tw, "rem_bits": r_tw.bit_length(), "rem_prime_MR50": miller_rabin(r_tw, 50)},
        "embedding_degree_le_2000": emb,
    }


# ==============================================================================
# ITÉRATION 10A : CONVENTIONS DE COMPTAGE BSGS PLIÉ À N = 8 192
# ==============================================================================
def audit_iter10() -> Dict:
    N_val = 8192
    sn = math.sqrt(N_val)
    conventions = {}
    for label, m in [("m=64_floor_sqrt_N/2", math.isqrt(N_val // 2)), ("m=45_floor_sqrt_N/4", math.isqrt(N_val // 4))]:
        W_2m1 = 2 * m + 1
        G_2m1 = (N_val + W_2m1 - 1) // W_2m1
        costs_exact = [m + (d // W_2m1) + 1 for d in range(N_val)]
        costs_plus_0G = [m + 1 + (d // W_2m1) + 1 for d in range(N_val)]
        W_2m = 2 * m
        G_2m = (N_val + W_2m - 1) // W_2m
        costs_W2m = [m + (d // W_2m) + 1 for d in range(N_val)]
        # Ceiled m
        m_c = m + 1
        W_c = 2 * m_c + 1
        costs_ceil = [m_c + (d // W_c) + 1 for d in range(N_val)]

        conventions[label] = {
            "exact_m_plus_i_plus_1_W2m1": {
                "W": W_2m1, "G": G_2m1,
                "mean": round(statistics.mean(costs_exact), 3),
                "mean_over_sqrtN": round(statistics.mean(costs_exact) / sn, 4),
                "max": max(costs_exact),
                "max_over_sqrtN": round(max(costs_exact) / sn, 4),
            },
            "count_0G_plus1_W2m1": {
                "mean": round(statistics.mean(costs_plus_0G), 3),
                "max": max(costs_plus_0G),
                "max_over_sqrtN": round(max(costs_plus_0G) / sn, 4),
            },
            "step_W2m_instead_of_2m1": {
                "W": W_2m, "G": G_2m,
                "mean": round(statistics.mean(costs_W2m), 3),
                "max": max(costs_W2m),
                "max_over_sqrtN": round(max(costs_W2m) / sn, 4),
            },
            "m_plus_1_W2m1": {
                "m": m_c, "W": W_c,
                "mean": round(statistics.mean(costs_ceil), 3),
                "max": max(costs_ceil),
            },
            "report_observed": {"mean": 96.4, "max": 130} if m == 64 else {"mean": 90.2, "max": 137},
        }
    return {"N": N_val, "sqrt_N": round(sn, 4), "conventions": conventions}


# ==============================================================================
# ITÉRATION 11 : AUTOCORRÉLATIONS ET STATISTIQUES DE x(kG)/P
# ==============================================================================
def audit_iter11(seed: int = 20261311) -> Dict:
    rng = random.Random(seed)
    n_pts = 4096
    start_k = rng.randrange(1 << 70, 1 << 71)
    pts = ec_batch_add_g(ec_mul(start_k, G), n_pts)
    xs = [pt[0] / P for pt in pts]
    mu = statistics.mean(xs)
    var = statistics.variance(xs)
    denom = sum((x - mu) ** 2 for x in xs)
    lags = {}
    for lag in (1, 2, 3, 4, 5, 16, 64, 256):
        cov = sum((xs[i] - mu) * (xs[i + lag] - mu) for i in range(n_pts - lag))
        r = cov / denom
        lags[f"lag={lag}"] = {"r": round(r, 4), "z_approx": round(r * math.sqrt(n_pts), 2)}
    inc = sum(1 for i in range(n_pts - 1) if xs[i + 1] > xs[i])
    small_jumps = sum(1 for i in range(n_pts - 1) if abs(xs[i + 1] - xs[i]) < 0.001)
    return {
        "seed": seed,
        "start_k_hex": hex(start_k),
        "n_pts": n_pts,
        "mean": round(mu, 4),
        "var": round(var, 4),
        "expected_var": round(1 / 12, 4),
        "lags": lags,
        "increasing_frac": round(inc / (n_pts - 1), 4),
        "small_jumps_lt_0.001": small_jumps,
        "expected_small_jumps": round((n_pts - 1) * (2 * 0.001 - 0.001 ** 2), 2),
    }


# ==============================================================================
# ITÉRATION 12 : KANGOUROU CLASSIQUE vs 3-KANGOUROUS (W+=+W-) vs CLASSES D'ÉQ.
# ==============================================================================
def make_jumps(N_size: int, beta: float, r: int = 32, seed: int = 99) -> Tuple[List[int], List[Tuple[int, int]]]:
    rng = random.Random(seed)
    # Génération de r sauts de moyenne proche de beta (puissances/valeurs variées)
    raw = [max(1, int(rng.uniform(0.1 * beta, 1.9 * beta))) for _ in range(r)]
    scale = beta / statistics.mean(raw)
    steps = [max(1, int(round(s * scale))) for s in raw]
    pts = [ec_mul(s, G) for s in steps]
    return steps, pts


def run_kangaroo_classic(Q: Tuple[int, int], A: int, N_size: int, dp_bits: int, beta: float, seed: int, max_ops: int, jump_data: Optional[Tuple[List[int], List[Tuple[int, int]]]] = None) -> Tuple[Optional[int], int]:
    """1 troupeau apprivoisé (tame) depuis A+N, 1 troupeau sauvage (wild) depuis Q."""
    steps, jump_pts = jump_data if jump_data is not None else make_jumps(N_size, beta, 32, seed)
    r_mask = len(steps) - 1
    dp_mask = (1 << dp_bits) - 1
    dp_table: Dict[int, Tuple[int, int]] = {}  # x -> (herd 0=T,1=W, dist)

    # Tame part du bord supérieur A+N (décalé : Q0 = Q - A*G)
    Q0 = ec_add(Q, ec_neg(ec_mul(A, G)))
    if Q0 is None:
        return A, 1
    T = ec_mul(N_size, G)
    t_dist = N_size
    W = Q0
    w_dist = 0
    ops = 0

    while ops < max_ops:
        # Tame step
        j = T[0] & r_mask
        T_n = ec_add(T, jump_pts[j])
        t_dist += steps[j]
        ops += 1
        if T_n is None:
            T = ec_mul(steps[(j + 1) & r_mask], G)
            continue
        T = T_n
        if (T[0] & dp_mask) == 0:
            prev = dp_table.get(T[0])
            if prev is not None and prev[0] == 1:
                cand = A + (t_dist - prev[1])
                if A <= cand < A + N_size and ec_mul(cand, G) == Q:
                    return cand, ops
            dp_table[T[0]] = (0, t_dist)

        # Wild step
        j = W[0] & r_mask
        W_n = ec_add(W, jump_pts[j])
        w_dist += steps[j]
        ops += 1
        if W_n is None:
            cand = A - w_dist
            if A <= cand < A + N_size and ec_mul(cand, G) == Q:
                return cand, ops
            break
        W = W_n
        if (W[0] & dp_mask) == 0:
            prev = dp_table.get(W[0])
            if prev is not None and prev[0] == 0:
                cand = A + (prev[1] - w_dist)
                if A <= cand < A + N_size and ec_mul(cand, G) == Q:
                    return cand, ops
            dp_table[W[0]] = (1, w_dist)
    return None, ops


def run_kangaroo_3_symmetric(Q: Tuple[int, int], A: int, N_size: int, dp_bits: int, beta: float, seed: int, max_ops: int, jump_data: Optional[Tuple[List[int], List[Tuple[int, int]]]] = None) -> Tuple[Optional[int], int, str]:
    """
    1 troupeau apprivoisé (T depuis M*G) + 2 troupeaux sauvages symétriques (W+ depuis Q', W- depuis -Q').
    Comparaison par abscisse x : exploite T = ±W+, T = ±W- ET W+ = +W- (2d = s_- - s_+ mod n).
    """
    steps, jump_pts = jump_data if jump_data is not None else make_jumps(N_size, beta, 32, seed)
    r_mask = len(steps) - 1
    dp_mask = (1 << dp_bits) - 1
    inv2 = pow(2, -1, N)

    M = A + N_size // 2
    Qp = ec_add(Q, ec_neg(ec_mul(M, G)))
    if Qp is None:
        return M, 1, "Q'=O"
    T = ec_mul(steps[0], G)  # point de départ proche du centre
    t_dist = steps[0]
    Wp = Qp
    wp_dist = 0
    Wm = ec_neg(Qp)
    wm_dist = 0

    # dp_table[x] -> (herd: 'T'/'Wp'/'Wm', dist)
    dp_table: Dict[int, List[Tuple[str, int]]] = {}
    ops = 0

    def check_and_insert(pt: Tuple[int, int], herd: str, dist: int) -> Tuple[Optional[int], str]:
        if (pt[0] & dp_mask) != 0:
            return None, ""
        entries = dp_table.get(pt[0], [])
        for eh, ed in entries:
            if eh == herd:
                continue
            cands = []
            if {herd, eh} == {"T", "Wp"}:
                dt, dw = (dist, ed) if herd == "T" else (ed, dist)
                cands = [(M + (dt - dw), "T=Wp"), (M - (dt + dw), "T=-Wp")]
            elif {herd, eh} == {"T", "Wm"}:
                dt, dw = (dist, ed) if herd == "T" else (ed, dist)
                cands = [(M - (dt - dw), "T=Wm"), (M + (dt + dw), "T=-Wm")]
            elif {herd, eh} == {"Wp", "Wm"}:
                sp, sm = (dist, ed) if herd == "Wp" else (ed, dist)
                d_sol = ((sm - sp) * inv2) % N
                if d_sol > N // 2:
                    d_sol -= N
                cands = [(M + d_sol, "Wp=Wm")]
            for c, tag in cands:
                if A <= c < A + N_size and ec_mul(c, G) == Q:
                    return c, tag
        entries.append((herd, dist))
        dp_table[pt[0]] = entries
        return None, ""

    while ops < max_ops:
        for idx, (pt, dist, hname) in enumerate(((T, t_dist, "T"), (Wp, wp_dist, "Wp"), (Wm, wm_dist, "Wm"))):
            j = pt[0] & r_mask
            npt = ec_add(pt, jump_pts[j])
            ndist = dist + steps[j]
            ops += 1
            if npt is None:
                if hname == "Wp" and A <= M - ndist < A + N_size and ec_mul(M - ndist, G) == Q:
                    return M - ndist, ops, "Wp=O"
                if hname == "Wm" and A <= M + ndist < A + N_size and ec_mul(M + ndist, G) == Q:
                    return M + ndist, ops, "Wm=O"
                # Tame reset
                T, t_dist = ec_mul(steps[1], G), steps[1]
                continue
            if idx == 0:
                T, t_dist = npt, ndist
            elif idx == 1:
                Wp, wp_dist = npt, ndist
            else:
                Wm, wm_dist = npt, ndist
            sol, tag = check_and_insert(npt, hname, ndist)
            if sol is not None:
                return sol, ops, tag
    return None, ops, "timeout"


def run_eq_class_walk(Q: Tuple[int, int], A: int, N_size: int, dp_bits: int, beta: float, seed: int, max_ops: int, jump_data: Optional[Tuple[List[int], List[Tuple[int, int]]]] = None) -> Tuple[Optional[int], int, int]:
    """
    Marche sur classes d'équivalence P ~ -P (canonisation y pair) avec détection et échappement
    des cycles stériles de longueur arbitraire (historique récent + auto-collision DP).
    """
    steps, jump_pts = jump_data if jump_data is not None else make_jumps(N_size, beta, 32, seed)
    r_mask = len(steps) - 1
    dp_mask = (1 << dp_bits) - 1
    M = A + N_size // 2
    Qp = ec_add(Q, ec_neg(ec_mul(M, G)))
    if Qp is None:
        return M, 1, 0

    def canon(pt: Tuple[int, int], s_d: int, off: int) -> Tuple[Tuple[int, int], int, int]:
        if (pt[1] & 1) == 0:
            return pt, s_d, off
        return (pt[0], (P - pt[1]) % P), -s_d, -off

    T, _, t_off = canon(ec_mul(steps[1], G), 0, steps[1])
    W, w_sd, w_off = canon(Qp, 1, 0)
    dp_table: Dict[int, List[Tuple[int, int, int]]] = {}  # x -> list of (is_wild, s_d, off)
    ops = 0
    escapes = 0
    t_hist: List[int] = [T[0]]
    w_hist: List[int] = [W[0]]
    inv2 = pow(2, -1, N)

    def step_pt(pt: Tuple[int, int], s_d: int, off: int, hist: List[int]) -> Tuple[Optional[Tuple[int, int]], int, int, int]:
        nonlocal escapes
        j = pt[0] & r_mask
        raw = ec_add(pt, jump_pts[j])
        if raw is None:
            if s_d != 0:
                return None, s_d, off + steps[j], 1
            escapes += 1
            j2 = (j + 1) & r_mask
            raw2 = ec_add(pt, jump_pts[j2])
            if raw2 is None:
                return None, s_d, off + steps[j2], 2
            npt, nsd, noff = canon(raw2, s_d, off + steps[j2])
            return npt, nsd, noff, 2
        npt, nsd, noff = canon(raw, s_d, off + steps[j])
        if npt[0] in hist:
            # Échappement de tout cycle stérile court (longueur ≤ 12)
            escapes += 1
            j2 = (j + 1 + (npt[0] & 7)) & r_mask
            raw2 = ec_add(npt, jump_pts[j2])
            if raw2 is None:
                return None, nsd, noff + steps[j2], 2
            npt, nsd, noff = canon(raw2, nsd, noff + steps[j2])
            return npt, nsd, noff, 2
        return npt, nsd, noff, 1

    def check_dp(x: int, is_wild: int, s_d: int, off: int) -> Tuple[Optional[int], bool]:
        if (x & dp_mask) != 0:
            return None, False
        entries = dp_table.get(x)
        if entries is None:
            dp_table[x] = [(is_wild, s_d, off)]
            return None, False
        fruitless_self = False
        for ew, esd, eoff in entries:
            if ew == is_wild and esd == s_d and eoff == off:
                fruitless_self = True
                continue
            for sgn in (1, -1):
                coeff = (s_d - sgn * esd) % N
                rhs = (sgn * eoff - off) % N
                if coeff == 0:
                    if ew == is_wild and rhs == 0:
                        fruitless_self = True
                    continue
                if coeff == 1:
                    d_sol = rhs
                elif coeff == N - 1:
                    d_sol = (-rhs) % N
                elif coeff == 2:
                    d_sol = (rhs * inv2) % N
                elif coeff == N - 2:
                    d_sol = ((-rhs) * inv2) % N
                else:
                    d_sol = (rhs * pow(coeff, -1, N)) % N
                if d_sol > N // 2:
                    d_sol -= N
                c = M + d_sol
                if A <= c < A + N_size and ec_mul(c, G) == Q:
                    return c, False
        if not fruitless_self:
            entries.append((is_wild, s_d, off))
        return None, fruitless_self

    while ops < max_ops:
        T_nxt, _, t_off, c_op = step_pt(T, 0, t_off, t_hist)
        ops += c_op
        if T_nxt is None:
            T, _, t_off = canon(ec_mul(steps[2], G), 0, steps[2])
            t_hist = [T[0]]
        else:
            T = T_nxt
            t_hist.append(T[0])
            if len(t_hist) > 12:
                t_hist.pop(0)
            sol, stuck = check_dp(T[0], 0, 0, t_off)
            if sol is not None:
                return sol, ops, escapes
            if stuck:
                escapes += 1
                j_esc = (T[0] + escapes) & r_mask
                raw_esc = ec_add(T, jump_pts[j_esc])
                if raw_esc is not None:
                    T, _, t_off = canon(raw_esc, 0, t_off + steps[j_esc])
                    ops += 1

        W_nxt, w_sd, w_off, c_op = step_pt(W, w_sd, w_off, w_hist)
        ops += c_op
        if W_nxt is None:
            d_sol = (-w_off * w_sd) % N
            if d_sol > N // 2:
                d_sol -= N
            c = M + d_sol
            if A <= c < A + N_size and ec_mul(c, G) == Q:
                return c, ops, escapes
            W, w_sd, w_off = canon(Qp, 1, 0)
            w_hist = [W[0]]
        else:
            W = W_nxt
            w_hist.append(W[0])
            if len(w_hist) > 12:
                w_hist.pop(0)
            sol, stuck = check_dp(W[0], 1, w_sd, w_off)
            if sol is not None:
                return sol, ops, escapes
            if stuck:
                escapes += 1
                j_esc = (W[0] + escapes) & r_mask
                raw_esc = ec_add(W, jump_pts[j_esc])
                if raw_esc is not None:
                    W, w_sd, w_off = canon(raw_esc, w_sd, w_off + steps[j_esc])
                    ops += 1

    return None, ops, escapes


def audit_iter12(seed: int = 20261312) -> Dict:
    rng = random.Random(seed)
    results = {}
    for bits, trials, dp_bits in ((12, 40, 2), (14, 40, 3)):
        N_size = 1 << bits
        sn = math.sqrt(N_size)
        max_ops = int(15 * sn)
        beta_classic = 0.5 * sn
        beta_3k = 0.4 * sn
        beta_eq = 0.35 * sn
        jd_classic = make_jumps(N_size, beta_classic, 32, seed + bits * 10 + 1)
        jd_3k = make_jumps(N_size, beta_3k, 32, seed + bits * 10 + 2)
        jd_eq = make_jumps(N_size, beta_eq, 32, seed + bits * 10 + 3)

        c_ops, k3_ops, eq_ops = [], [], []
        c_ok = k3_ok = eq_ok = 0
        tags: Dict[str, int] = {}
        eq_escapes = []

        for t_idx in range(trials):
            A = rng.randrange(1 << 40, 1 << 60)
            k_sec = rng.randrange(A, A + N_size)
            Q = ec_mul(k_sec, G)
            jseed = seed + bits * 1000 + t_idx

            s1, o1 = run_kangaroo_classic(Q, A, N_size, dp_bits, beta_classic, jseed, max_ops, jd_classic)
            c_ops.append(o1)
            if s1 == k_sec:
                c_ok += 1

            s2, o2, tag = run_kangaroo_3_symmetric(Q, A, N_size, dp_bits, beta_3k, jseed, max_ops, jd_3k)
            k3_ops.append(o2)
            tags[tag] = tags.get(tag, 0) + 1
            if s2 == k_sec:
                k3_ok += 1

            s3, o3, esc = run_eq_class_walk(Q, A, N_size, dp_bits, beta_eq, jseed, max_ops, jd_eq)
            eq_ops.append(o3)
            eq_escapes.append(esc)
            if s3 == k_sec:
                eq_ok += 1

        results[f"N=2^{bits}"] = {
            "trials": trials,
            "dp_bits": dp_bits,
            "sqrt_N": round(sn, 2),
            "classic": {
                "success": f"{c_ok}/{trials}",
                "mean_ops": round(statistics.mean(c_ops), 2),
                "mean_over_sqrtN": round(statistics.mean(c_ops) / sn, 3),
                "ci95_over_sqrtN": [round(v / sn, 3) for v in mean_ci95(c_ops)],
            },
            "kangaroo_3_sym": {
                "success": f"{k3_ok}/{trials}",
                "mean_ops": round(statistics.mean(k3_ops), 2),
                "mean_over_sqrtN": round(statistics.mean(k3_ops) / sn, 3),
                "ci95_over_sqrtN": [round(v / sn, 3) for v in mean_ci95(k3_ops)],
                "collision_types": tags,
                "gain_vs_classic": round(statistics.mean(c_ops) / statistics.mean(k3_ops), 3),
            },
            "eq_class_walk": {
                "success": f"{eq_ok}/{trials}",
                "mean_ops": round(statistics.mean(eq_ops), 2),
                "mean_over_sqrtN": round(statistics.mean(eq_ops) / sn, 3),
                "ci95_over_sqrtN": [round(v / sn, 3) for v in mean_ci95(eq_ops)],
                "mean_cycle_escapes": round(statistics.mean(eq_escapes), 2),
                "gain_vs_classic": round(statistics.mean(c_ops) / statistics.mean(eq_ops), 3),
            },
        }
    return {
        "seed": seed,
        "theoretical_ratios_from_2sqrtN": {
            "3_kangaroo_1.818": round(2 / 1.818, 4),
            "4_kangaroo_1.714": round(2 / 1.714, 4),
            "eq_class_1.36": round(2 / 1.36, 4),
            "sqrt2_ref": round(math.sqrt(2), 4),
        },
        "benchmarks": results,
    }


def main() -> None:
    t0 = time.time()
    out = {
        "phase1_params": verify_params(),
        "iter1": audit_iter1(),
        "iter2": audit_iter2(),
        "iter3": audit_iter3(),
        "iter4": audit_iter4(),
        "iter5_and_6": audit_iter5_and_6(),
        "iter7": audit_iter7(),
        "iter8": audit_iter8(),
        "iter9": audit_iter9(),
        "iter10": audit_iter10(),
        "iter11": audit_iter11(),
        "iter12": audit_iter12(),
    }
    out["runtime_seconds"] = round(time.time() - t0, 2)
    out_path = Path("research/audit_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Audit completed in {out['runtime_seconds']}s -> {out_path}")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
