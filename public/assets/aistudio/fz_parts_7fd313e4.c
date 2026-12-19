/* fz_parts.c — morceaux compilés à part (registres réservés) puis fusionnés par genfz.py */
/*
 * k71 — solveur CPU du puzzle Bitcoin 71 (noyau C, multi-thread).
 *
 * Cible : Xeon E5-1650 v2 (Ivy Bridge) : SSE4.1/SSSE3, pas d'AVX2, pas de SHA-NI, pas de BMI2/ADX.
 * Compilation (v10) : gcc -O3 -march=native -mtune-ctrl=^inter_unit_moves_to_vec \
 *                         -mprefer-vector-width=128 -pthread -o k71 k71.c
 *   (les deux options ne changent que la génération de code, voir la note v10 ci-dessous ;
 *    sans elles le programme reste juste, il est seulement plus lent)
 * v2 : arithmétique modulo p en asm x86-64 (mul/adc, carré dédié, add/sub sans branchement),
 *      inversion par chaîne d'addition.
 * v5 : parallélisme d'instructions sur l'arithmétique de corps. fe_mul2/fe_sqr2 traitent
 *      deux produits indépendants dans un seul bloc asm, entrelacés groupe par groupe, de
 *      façon à recouvrir les chaînes de retenue (sur Ivy Bridge, sans ADX, add/adc coûtent
 *      2 cycles de latence sur les flags et un fe_mul est une chaîne sérielle d'environ
 *      115 cycles pour seulement ~130 uops : le silicium attend).
 *      Trois endroits appariés : les deux branches C+iG / C-iG d'un même indice (elles
 *      partagent inv[i] et sont indépendantes), les deux produits de chaque pas de la passe
 *      arrière de l'inversion par lot, et la passe avant, coupée en deux chaînes ([0,H[ et
 *      [H,M]) pour un seul fe_mul de plus. Hachage, CLI et format d'état inchangés :
 *      k71_state.json reste interchangeable avec la v2.
 *      Compiler avec -DFE_ILP=0 redonne exactement le chemin v2 (pour comparer au bench).
 *
 * v8 : fe_mul2/fe_sqr2 réécrits en produit par lignes (operand scanning) au lieu de Comba.
 *      Sans ADX, adc registre-registre coûte 2 uops sur Ivy Bridge alors que adc $0 n'en coûte
 *      qu'une : les lignes n'ajoutent chaque produit partiel qu'avec add + adc $0, et le carré
 *      double ses produits croisés par shld (1 uop, sans chaîne de retenue). Comptage dynamique
 *      (callgrind x coûts uops.info IVB) : -37 uops par fe_mul2, -69 par fe_sqr2.
 *      Entrées copiées dans buf[] : un seul registre de base, 2 x 5 registres de travail.
 *      -DFE_ROWS=0 redonne exactement le code v7. Hachage, CLI et état inchangés.
 *
 * v11 : hachage. K71_HV=11 : trois réécritures en C qui retirent des opérations sans changer
 *      le résultat : maj(a,b,c) = ((a^b)&(b^c))^b en 3 ops (b^c reporté du tour précédent),
 *      f2/f4 de RIPEMD calculés comme NON g (NON v = -v-1, absorbé par K-1 et une soustraction),
 *      rotations de 8 de RIPEMD par vpshufb (1 uop hors port 0 au lieu de 3 dont 2 sur le port 0).
 *      Comptage callgrind par clé : -37 instructions, -8 uops port 0, -186 octets décodés.
 *      K71_HV=12 (défaut) : 11 + les 64 tours de SHA-256 en assembleur écrit à la main, en boucle
 *      de 8 tours qui tient dans le cache de micro-opérations (voir k71_sha_rounds).
 *      -DK71_HV=10 redonne exactement le hachage v10.
 *
 * v10 : circulation des données entre registres et mémoire, sans toucher aux calculs.
 *      1) gcc 13 fabrique chaque constante vectorielle répétée (SET1 : constantes K de SHA-256,
 *         constantes de RIPEMD, état initial) par mov imm + vmovd + vpshufd, soit 3 uops sur les
 *         ports de calcul déjà saturés, au lieu de la lire en mémoire comme opérande de vpaddd
 *         (0 uop de calcul : le port de chargement est libre). -mtune-ctrl=^inter_unit_moves_to_vec
 *         rétablit la lecture en mémoire. Comptage dynamique : -96 uops de calcul par clé.
 *      2) fe_mul2/fe_sqr2 forcés en ligne (K71_INL=1) : plus d'appel, plus de vzeroupper ni
 *         d'empaquetage des opérandes ; -mprefer-vector-width=128 évite les copies en ymm.
 *         Ensemble : environ -130 uops de calcul par clé sur ~2 035 (modèle IVB). Gain réel
 *         à mesurer au `scan` sur le Xeon. -DK71_INL=0 sans les options = exactement la v9.
 *
 * v9 : lot de 4 097 clés (M=2048) au lieu de 2 049 : l'inversion du lot est amortie sur deux
 *      fois plus de clés. Mesuré au `scan` sur le Xeon : +0,6 % sur 1 cœur, +0,5 % sur 12.
 *      -DK71_M=1024 redonne exactement le chemin v8. Hachage, CLI et état inchangés :
 *      k71_state.json reste interchangeable avec la v8 (les offsets comptent des clés).
 *
 * Principe :
 *  - la plage [min, max] est découpée en sous-plages de 2^sub_bits clés ;
 *  - les indices de sous-plage sont parcourus dans un ordre pseudo-aléatoire par une permutation
 *    de Feistel à clé fixe (tirée une fois, gardée dans l'état) : aucune sous-plage n'est faite deux fois ;
 *  - l'état (prochain indice + sous-plages entamées avec leur avancement) est écrit de façon atomique
 *    toutes les 60 s et à l'arrêt : chaque relance cron reprend exactement où la précédente s'est arrêtée.
 *
 * Utilisation (défauts : puzzle 71, 12 threads = tous les CPU, TIME_LIMIT 3540 s) :
 *   ./k71                         recherche avec reprise (k71_state.json, winner.txt)
 *   ./k71 --threads 6 --time-limit 0 --state f.json --winner w.txt --sub-bits 28
 *   ./k71 --address 1xxx --min 0x.. --max 0x..   autre puzzle
 *   ./k71 selftest                retrouve les puzzles 15, 20, 25 et 30 avec le moteur complet
 *   ./k71 bench [s]               débit sur 1 cœur
 *   ./k71 h160 <clé_hex>          hash160 de la clé publique compressée (tests)
 *   ./k71 scan <début_hex> <nb> <h160_hex>   recherche mono-thread sans état (tests)
 *   ./k71 test-perm               vérifie que la permutation est une bijection
 *   ./k71 fe2test                 compare fe_mul2/fe_sqr2 à fe_mul/fe_sqr (cas limites, aléatoire, recouvrements)
 *   ./k71 fe2bench [s]            débit comparé des routines 1 voie et 2 voies
 *   ./k71 postest                 retrouve une clé connue à 19 positions du lot
 *   ./k71 blockhash [n] [début]   empreinte des n lots produits : doit être identique avec -DFE_ILP=0
 *   ./k71 edgetest                cible placée sur les premières et dernières clés de plage et de sous-plage
 *   ./k71 keydump [n] [début]     liste exhaustive clé/x/parité de n lots (à comparer par diff)
 *   ./k71 h0test [n]              1er mot du hash160 rapide (v7) = celui du hash complet, n lots aléatoires
 *
 * v7 : expansion SHA-256 déroulée (mots de remplissage constants repliés) et RIPEMD-160 arrêté
 *      dès que le 1er mot de sortie (seul utilisé par le filtre) est connu ; hash complet
 *      recalculé seulement quand ce mot correspond. Balayage et état inchangés.
 *
 * Cron (relance chaque heure, s'arrête seul après 3540 s) :
 *   0 * * * * cd /home/ubuntu/k71 && ./k71 >> k71.log 2>&1
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <unistd.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <immintrin.h>

/* FE_ILP : 1 = arithmetique 2 voies entrelacee (v5), 0 = chemin v2 pour comparaison */
#ifndef FE_ILP
#define FE_ILP 1
#endif

/* FE_ROWS : 1 = produits 2 voies par lignes (v8), 0 = Comba v7 pour comparaison */
#ifndef FE_ROWS
#define FE_ROWS 1
#endif

/* K71_INL : 1 = fe_mul2/fe_sqr2 toujours en ligne (v10), 0 = laissé à gcc (v9), 2 = jamais (v13 compacte) */
#ifndef K71_INL
#define K71_INL 1
#endif
#if K71_INL == 2
/* v13 « compacte » : un seul exemplaire de fe_mul2/fe_sqr2, appelé, pour que la boucle courbe tienne
 * dans le cache d'uops d'Ivy Bridge (à compiler avec -mmove-max=128 -mstore-max=128 : pas de ymm,
 * donc pas de vzeroupper aux appels) */
#define FE2_INLINE static __attribute__((noinline))
#elif K71_INL
#define FE2_INLINE static inline __attribute__((always_inline))
#else
#define FE2_INLINE static inline
#endif

/* K71_HV : version du hachage. 11 = astuces de comptage (maj, NON replié, rotation de 8 par
 * pshufb), 12 = 11 + tours SHA en asm en boucle (défaut), 10 = code v10 à l'identique */
#ifndef K71_HV
#define K71_HV 11
#endif

/* K71_CP : 1 = résultats et copies de 256 bits rangés mot par mot depuis l'asm (v12), 0 = c11 */
#ifndef K71_CP
#define K71_CP 1
#endif

typedef unsigned __int128 u128;
typedef uint64_t fe[4];            /* élément de F_p, 4 mots de 64 bits, petit-boutiste */

/* demi-lot : chaque lot couvre 2*M+1 clés (4097 par défaut depuis la v9). Réglable à la compilation
 * par -DK71_M=512 (etc.) pour mesurer l'effet de la taille du lot sur les caches. */
#ifndef K71_M
#define K71_M 2048
#endif
#if K71_M < 16 || K71_M > 8192
#error "K71_M hors limites (16..8192)"
#endif
#define M K71_M
#define STEP (2 * M + 1)
#define RC 0x1000003D1ULL          /* 2^256 ≡ RC (mod p) */

static const fe FE_P = {0xFFFFFFFEFFFFFC2FULL, ~0ULL, ~0ULL, ~0ULL};
static const fe GXc = {0x59F2815B16F81798ULL, 0x029BFCDB2DCE28D9ULL, 0x55A06295CE870B07ULL, 0x79BE667EF9DCBBACULL};
static const fe GYc = {0x9C47D08FFB10D4B8ULL, 0xFD17B448A6855419ULL, 0x5DA4FBFC0E1108A8ULL, 0x483ADA7726A3C465ULL};

/* ===================== Arithmétique modulo p ===================== */

/* réduction finale : r < 2^256 → r mod p (au plus une soustraction ; branche quasi jamais prise) */
static inline void fe_norm(fe r) {
    if (__builtin_expect(r[3] == ~0ULL && r[2] == ~0ULL && r[1] == ~0ULL && r[0] >= FE_P[0], 0)) {
        r[0] -= FE_P[0]; r[1] = r[2] = r[3] = 0;
    }
}

/* Les routines asm ci-dessous n'utilisent que mul/add/adc/sub/sbb (x86-64 de base) :
 * pas de mulx/adcx/adox (BMI2/ADX absents sur Ivy Bridge). */

/* r = a + b mod p (a, b < p) */
static inline void fe_add(fe r, const fe a, const fe b) {
    uint64_t r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3], m;
    __asm__("addq %[b0], %[r0]\n\t"
            "adcq %[b1], %[r1]\n\t"
            "adcq %[b2], %[r2]\n\t"
            "adcq %[b3], %[r3]\n\t"
            "sbbq %[m], %[m]\n\t"          /* m = -retenue */
            "andq %[rc], %[m]\n\t"         /* dépassement de 2^256 : on ajoute RC */
            "addq %[m], %[r0]\n\t"
            "adcq $0, %[r1]\n\t"
            "adcq $0, %[r2]\n\t"
            "adcq $0, %[r3]\n\t"

#if K71_CP
            "movq %[r0], 0(%[rp])\n\t"
            "movq %[r1], 8(%[rp])\n\t"
            "movq %[r2], 16(%[rp])\n\t"
            "movq %[r3], 24(%[rp])\n\t"
#endif
            : [r0] "+&r"(r0), [r1] "+&r"(r1), [r2] "+&r"(r2), [r3] "+&r"(r3), [m] "=&r"(m)
#if K71_CP
              , "=m"(*(uint64_t(*)[4])r)
#endif
            : [b0] "rm"(b[0]), [b1] "rm"(b[1]), [b2] "rm"(b[2]), [b3] "rm"(b[3]), [rc] "r"(RC)
#if K71_CP
              , [rp] "r"(r)
#endif
            : "cc");
#if !K71_CP
    r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3;
#else
    (void)r0; (void)r1; (void)r2; (void)r3;
#endif
    fe_norm(r);
}

/* r = a - b mod p (a, b < p) */
static inline void fe_sub(fe r, const fe a, const fe b) {
    uint64_t r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3], m;
    __asm__("subq %[b0], %[r0]\n\t"
            "sbbq %[b1], %[r1]\n\t"
            "sbbq %[b2], %[r2]\n\t"
            "sbbq %[b3], %[r3]\n\t"
            "sbbq %[m], %[m]\n\t"          /* m = -emprunt */
            "andq %[rc], %[m]\n\t"         /* négatif : + p, soit - RC modulo 2^256 */
            "subq %[m], %[r0]\n\t"
            "sbbq $0, %[r1]\n\t"
            "sbbq $0, %[r2]\n\t"
            "sbbq $0, %[r3]\n\t"

#if K71_CP
            "movq %[r0], 0(%[rp])\n\t"
            "movq %[r1], 8(%[rp])\n\t"
            "movq %[r2], 16(%[rp])\n\t"
            "movq %[r3], 24(%[rp])\n\t"
#endif
            : [r0] "+&r"(r0), [r1] "+&r"(r1), [r2] "+&r"(r2), [r3] "+&r"(r3), [m] "=&r"(m)
#if K71_CP
              , "=m"(*(uint64_t(*)[4])r)
#endif
            : [b0] "rm"(b[0]), [b1] "rm"(b[1]), [b2] "rm"(b[2]), [b3] "rm"(b[3]), [rc] "r"(RC)
#if K71_CP
              , [rp] "r"(r)
#endif
            : "cc");
#if !K71_CP
    r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3;
#else
    (void)r0; (void)r1; (void)r2; (void)r3;
#endif
}

/*
 * r = a*b mod p : produit 512 bits par colonnes (accumulateur 3 mots), résultat l0..l7 dans r8..r15,
 * puis repliement l0..3 + l4..7*RC, second repliement de la retenue (< 2^34), dernier +RC sans branchement.
 * r peut être a ou b : toutes les lectures précèdent les écritures.
 */
#define FE_MUL_ASM \
    "movq 0(%[a]), %%rax\n\t" \
    "mulq 0(%[b])\n\t" \
    "movq %%rax, %%r8\n\t" \
    "movq %%rdx, %%r9\n\t" \
    "xorl %%r10d, %%r10d\n\t" \
    "xorl %%r11d, %%r11d\n\t" \
    "movq 0(%[a]), %%rax\n\t" \
    "mulq 8(%[b])\n\t" \
    "addq %%rax, %%r9\n\t" \
    "adcq %%rdx, %%r10\n\t" \
    "adcq $0, %%r11\n\t" \
    "movq 8(%[a]), %%rax\n\t" \
    "mulq 0(%[b])\n\t" \
    "addq %%rax, %%r9\n\t" \
    "adcq %%rdx, %%r10\n\t" \
    "adcq $0, %%r11\n\t" \
    "xorl %%r12d, %%r12d\n\t" \
    "movq 0(%[a]), %%rax\n\t" \
    "mulq 16(%[b])\n\t" \
    "addq %%rax, %%r10\n\t" \
    "adcq %%rdx, %%r11\n\t" \
    "adcq $0, %%r12\n\t" \
    "movq 8(%[a]), %%rax\n\t" \
    "mulq 8(%[b])\n\t" \
    "addq %%rax, %%r10\n\t" \
    "adcq %%rdx, %%r11\n\t" \
    "adcq $0, %%r12\n\t" \
    "movq 16(%[a]), %%rax\n\t" \
    "mulq 0(%[b])\n\t" \
    "addq %%rax, %%r10\n\t" \
    "adcq %%rdx, %%r11\n\t" \
    "adcq $0, %%r12\n\t" \
    "xorl %%r13d, %%r13d\n\t" \
    "movq 0(%[a]), %%rax\n\t" \
    "mulq 24(%[b])\n\t" \
    "addq %%rax, %%r11\n\t" \
    "adcq %%rdx, %%r12\n\t" \
    "adcq $0, %%r13\n\t" \
    "movq 8(%[a]), %%rax\n\t" \
    "mulq 16(%[b])\n\t" \
    "addq %%rax, %%r11\n\t" \
    "adcq %%rdx, %%r12\n\t" \
    "adcq $0, %%r13\n\t" \
    "movq 16(%[a]), %%rax\n\t" \
    "mulq 8(%[b])\n\t" \
    "addq %%rax, %%r11\n\t" \
    "adcq %%rdx, %%r12\n\t" \
    "adcq $0, %%r13\n\t" \
    "movq 24(%[a]), %%rax\n\t" \
    "mulq 0(%[b])\n\t" \
    "addq %%rax, %%r11\n\t" \
    "adcq %%rdx, %%r12\n\t" \
    "adcq $0, %%r13\n\t" \
    "xorl %%r14d, %%r14d\n\t" \
    "movq 8(%[a]), %%rax\n\t" \
    "mulq 24(%[b])\n\t" \
    "addq %%rax, %%r12\n\t" \
    "adcq %%rdx, %%r13\n\t" \
    "adcq $0, %%r14\n\t" \
    "movq 16(%[a]), %%rax\n\t" \
    "mulq 16(%[b])\n\t" \
    "addq %%rax, %%r12\n\t" \
    "adcq %%rdx, %%r13\n\t" \
    "adcq $0, %%r14\n\t" \
    "movq 24(%[a]), %%rax\n\t" \
    "mulq 8(%[b])\n\t" \
    "addq %%rax, %%r12\n\t" \
    "adcq %%rdx, %%r13\n\t" \
    "adcq $0, %%r14\n\t" \
    "xorl %%r15d, %%r15d\n\t" \
    "movq 16(%[a]), %%rax\n\t" \
    "mulq 24(%[b])\n\t" \
    "addq %%rax, %%r13\n\t" \
    "adcq %%rdx, %%r14\n\t" \
    "adcq $0, %%r15\n\t" \
    "movq 24(%[a]), %%rax\n\t" \
    "mulq 16(%[b])\n\t" \
    "addq %%rax, %%r13\n\t" \
    "adcq %%rdx, %%r14\n\t" \
    "adcq $0, %%r15\n\t" \
    "movq 24(%[a]), %%rax\n\t" \
    "mulq 24(%[b])\n\t" \
    "addq %%rax, %%r14\n\t" \
    "adcq %%rdx, %%r15\n\t" \
    "movq %%r12, %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %%r8\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %%r12\n\t" \
    "movq %%r13, %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %%r9\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %%r12, %%r9\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %%r13\n\t" \
    "movq %%r14, %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %%r10\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %%r13, %%r10\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %%r14\n\t" \
    "movq %%r15, %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %%r11\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %%r14, %%r11\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %%r15\n\t" \
    "movq %%r15, %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %%r8\n\t" \
    "adcq %%rdx, %%r9\n\t" \
    "adcq $0, %%r10\n\t" \
    "adcq $0, %%r11\n\t" \
    "sbbq %%rax, %%rax\n\t" \
    "andq %[rc], %%rax\n\t" \
    "addq %%rax, %%r8\n\t" \
    "adcq $0, %%r9\n\t" \
    "adcq $0, %%r10\n\t" \
    "adcq $0, %%r11\n\t" \
    "movq %%r8, 0(%[r])\n\t" \
    "movq %%r9, 8(%[r])\n\t" \
    "movq %%r10, 16(%[r])\n\t" \
    "movq %%r11, 24(%[r])\n\t"

#define FE_SQR_ASM \
    "movq 0(%[a]), %%rax\n\t" \
    "mulq 0(%[a])\n\t" \
    "movq %%rax, %%r8\n\t" \
    "movq %%rdx, %%r9\n\t" \
    "xorl %%r10d, %%r10d\n\t" \
    "xorl %%r11d, %%r11d\n\t" \
    "movq 0(%[a]), %%rax\n\t" \
    "mulq 8(%[a])\n\t" \
    "addq %%rax, %%r9\n\t" \
    "adcq %%rdx, %%r10\n\t" \
    "adcq $0, %%r11\n\t" \
    "addq %%rax, %%r9\n\t" \
    "adcq %%rdx, %%r10\n\t" \
    "adcq $0, %%r11\n\t" \
    "xorl %%r12d, %%r12d\n\t" \
    "movq 0(%[a]), %%rax\n\t" \
    "mulq 16(%[a])\n\t" \
    "addq %%rax, %%r10\n\t" \
    "adcq %%rdx, %%r11\n\t" \
    "adcq $0, %%r12\n\t" \
    "addq %%rax, %%r10\n\t" \
    "adcq %%rdx, %%r11\n\t" \
    "adcq $0, %%r12\n\t" \
    "movq 8(%[a]), %%rax\n\t" \
    "mulq 8(%[a])\n\t" \
    "addq %%rax, %%r10\n\t" \
    "adcq %%rdx, %%r11\n\t" \
    "adcq $0, %%r12\n\t" \
    "xorl %%r13d, %%r13d\n\t" \
    "movq 0(%[a]), %%rax\n\t" \
    "mulq 24(%[a])\n\t" \
    "addq %%rax, %%r11\n\t" \
    "adcq %%rdx, %%r12\n\t" \
    "adcq $0, %%r13\n\t" \
    "addq %%rax, %%r11\n\t" \
    "adcq %%rdx, %%r12\n\t" \
    "adcq $0, %%r13\n\t" \
    "movq 8(%[a]), %%rax\n\t" \
    "mulq 16(%[a])\n\t" \
    "addq %%rax, %%r11\n\t" \
    "adcq %%rdx, %%r12\n\t" \
    "adcq $0, %%r13\n\t" \
    "addq %%rax, %%r11\n\t" \
    "adcq %%rdx, %%r12\n\t" \
    "adcq $0, %%r13\n\t" \
    "xorl %%r14d, %%r14d\n\t" \
    "movq 8(%[a]), %%rax\n\t" \
    "mulq 24(%[a])\n\t" \
    "addq %%rax, %%r12\n\t" \
    "adcq %%rdx, %%r13\n\t" \
    "adcq $0, %%r14\n\t" \
    "addq %%rax, %%r12\n\t" \
    "adcq %%rdx, %%r13\n\t" \
    "adcq $0, %%r14\n\t" \
    "movq 16(%[a]), %%rax\n\t" \
    "mulq 16(%[a])\n\t" \
    "addq %%rax, %%r12\n\t" \
    "adcq %%rdx, %%r13\n\t" \
    "adcq $0, %%r14\n\t" \
    "xorl %%r15d, %%r15d\n\t" \
    "movq 16(%[a]), %%rax\n\t" \
    "mulq 24(%[a])\n\t" \
    "addq %%rax, %%r13\n\t" \
    "adcq %%rdx, %%r14\n\t" \
    "adcq $0, %%r15\n\t" \
    "addq %%rax, %%r13\n\t" \
    "adcq %%rdx, %%r14\n\t" \
    "adcq $0, %%r15\n\t" \
    "movq 24(%[a]), %%rax\n\t" \
    "mulq 24(%[a])\n\t" \
    "addq %%rax, %%r14\n\t" \
    "adcq %%rdx, %%r15\n\t" \
    "movq %%r12, %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %%r8\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %%r12\n\t" \
    "movq %%r13, %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %%r9\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %%r12, %%r9\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %%r13\n\t" \
    "movq %%r14, %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %%r10\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %%r13, %%r10\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %%r14\n\t" \
    "movq %%r15, %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %%r11\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %%r14, %%r11\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %%r15\n\t" \
    "movq %%r15, %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %%r8\n\t" \
    "adcq %%rdx, %%r9\n\t" \
    "adcq $0, %%r10\n\t" \
    "adcq $0, %%r11\n\t" \
    "sbbq %%rax, %%rax\n\t" \
    "andq %[rc], %%rax\n\t" \
    "addq %%rax, %%r8\n\t" \
    "adcq $0, %%r9\n\t" \
    "adcq $0, %%r10\n\t" \
    "adcq $0, %%r11\n\t" \
    "movq %%r8, 0(%[r])\n\t" \
    "movq %%r9, 8(%[r])\n\t" \
    "movq %%r10, 16(%[r])\n\t" \
    "movq %%r11, 24(%[r])\n\t"


/* ---- genere par gen2.py : ne pas editer a la main ---- */

#define FE_MUL2_ASM \
    "xorl %k[c0a], %k[c0a]\n\t" \
    "xorl %k[c1a], %k[c1a]\n\t" \
    "xorl %k[c2a], %k[c2a]\n\t" \
    "xorl %k[c0b], %k[c0b]\n\t" \
    "xorl %k[c1b], %k[c1b]\n\t" \
    "xorl %k[c2b], %k[c2b]\n\t" \
    "movq 0(%[pa1]), %%rax\n\t" \
    "mulq 0(%[pb1])\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq %%rdx, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "movq 0(%[pa2]), %%rax\n\t" \
    "mulq 0(%[pb2])\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq %%rdx, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "movq %[c0a], 0(%[buf])\n\t" \
    "xorl %k[c0a], %k[c0a]\n\t" \
    "movq %[c0b], 64(%[buf])\n\t" \
    "xorl %k[c0b], %k[c0b]\n\t" \
    "movq 0(%[pa1]), %%rax\n\t" \
    "mulq 8(%[pb1])\n\t" \
    "addq %%rax, %[c1a]\n\t" \
    "adcq %%rdx, %[c2a]\n\t" \
    "adcq $0, %[c0a]\n\t" \
    "movq 0(%[pa2]), %%rax\n\t" \
    "mulq 8(%[pb2])\n\t" \
    "addq %%rax, %[c1b]\n\t" \
    "adcq %%rdx, %[c2b]\n\t" \
    "adcq $0, %[c0b]\n\t" \
    "movq 8(%[pa1]), %%rax\n\t" \
    "mulq 0(%[pb1])\n\t" \
    "addq %%rax, %[c1a]\n\t" \
    "adcq %%rdx, %[c2a]\n\t" \
    "adcq $0, %[c0a]\n\t" \
    "movq 8(%[pa2]), %%rax\n\t" \
    "mulq 0(%[pb2])\n\t" \
    "addq %%rax, %[c1b]\n\t" \
    "adcq %%rdx, %[c2b]\n\t" \
    "adcq $0, %[c0b]\n\t" \
    "movq %[c1a], 8(%[buf])\n\t" \
    "xorl %k[c1a], %k[c1a]\n\t" \
    "movq %[c1b], 72(%[buf])\n\t" \
    "xorl %k[c1b], %k[c1b]\n\t" \
    "movq 0(%[pa1]), %%rax\n\t" \
    "mulq 16(%[pb1])\n\t" \
    "addq %%rax, %[c2a]\n\t" \
    "adcq %%rdx, %[c0a]\n\t" \
    "adcq $0, %[c1a]\n\t" \
    "movq 0(%[pa2]), %%rax\n\t" \
    "mulq 16(%[pb2])\n\t" \
    "addq %%rax, %[c2b]\n\t" \
    "adcq %%rdx, %[c0b]\n\t" \
    "adcq $0, %[c1b]\n\t" \
    "movq 8(%[pa1]), %%rax\n\t" \
    "mulq 8(%[pb1])\n\t" \
    "addq %%rax, %[c2a]\n\t" \
    "adcq %%rdx, %[c0a]\n\t" \
    "adcq $0, %[c1a]\n\t" \
    "movq 8(%[pa2]), %%rax\n\t" \
    "mulq 8(%[pb2])\n\t" \
    "addq %%rax, %[c2b]\n\t" \
    "adcq %%rdx, %[c0b]\n\t" \
    "adcq $0, %[c1b]\n\t" \
    "movq 16(%[pa1]), %%rax\n\t" \
    "mulq 0(%[pb1])\n\t" \
    "addq %%rax, %[c2a]\n\t" \
    "adcq %%rdx, %[c0a]\n\t" \
    "adcq $0, %[c1a]\n\t" \
    "movq 16(%[pa2]), %%rax\n\t" \
    "mulq 0(%[pb2])\n\t" \
    "addq %%rax, %[c2b]\n\t" \
    "adcq %%rdx, %[c0b]\n\t" \
    "adcq $0, %[c1b]\n\t" \
    "movq %[c2a], 16(%[buf])\n\t" \
    "xorl %k[c2a], %k[c2a]\n\t" \
    "movq %[c2b], 80(%[buf])\n\t" \
    "xorl %k[c2b], %k[c2b]\n\t" \
    "movq 0(%[pa1]), %%rax\n\t" \
    "mulq 24(%[pb1])\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq %%rdx, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "movq 0(%[pa2]), %%rax\n\t" \
    "mulq 24(%[pb2])\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq %%rdx, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "movq 8(%[pa1]), %%rax\n\t" \
    "mulq 16(%[pb1])\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq %%rdx, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "movq 8(%[pa2]), %%rax\n\t" \
    "mulq 16(%[pb2])\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq %%rdx, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "movq 16(%[pa1]), %%rax\n\t" \
    "mulq 8(%[pb1])\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq %%rdx, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "movq 16(%[pa2]), %%rax\n\t" \
    "mulq 8(%[pb2])\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq %%rdx, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "movq 24(%[pa1]), %%rax\n\t" \
    "mulq 0(%[pb1])\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq %%rdx, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "movq 24(%[pa2]), %%rax\n\t" \
    "mulq 0(%[pb2])\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq %%rdx, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "movq %[c0a], 24(%[buf])\n\t" \
    "xorl %k[c0a], %k[c0a]\n\t" \
    "movq %[c0b], 88(%[buf])\n\t" \
    "xorl %k[c0b], %k[c0b]\n\t" \
    "movq 8(%[pa1]), %%rax\n\t" \
    "mulq 24(%[pb1])\n\t" \
    "addq %%rax, %[c1a]\n\t" \
    "adcq %%rdx, %[c2a]\n\t" \
    "adcq $0, %[c0a]\n\t" \
    "movq 8(%[pa2]), %%rax\n\t" \
    "mulq 24(%[pb2])\n\t" \
    "addq %%rax, %[c1b]\n\t" \
    "adcq %%rdx, %[c2b]\n\t" \
    "adcq $0, %[c0b]\n\t" \
    "movq 16(%[pa1]), %%rax\n\t" \
    "mulq 16(%[pb1])\n\t" \
    "addq %%rax, %[c1a]\n\t" \
    "adcq %%rdx, %[c2a]\n\t" \
    "adcq $0, %[c0a]\n\t" \
    "movq 16(%[pa2]), %%rax\n\t" \
    "mulq 16(%[pb2])\n\t" \
    "addq %%rax, %[c1b]\n\t" \
    "adcq %%rdx, %[c2b]\n\t" \
    "adcq $0, %[c0b]\n\t" \
    "movq 24(%[pa1]), %%rax\n\t" \
    "mulq 8(%[pb1])\n\t" \
    "addq %%rax, %[c1a]\n\t" \
    "adcq %%rdx, %[c2a]\n\t" \
    "adcq $0, %[c0a]\n\t" \
    "movq 24(%[pa2]), %%rax\n\t" \
    "mulq 8(%[pb2])\n\t" \
    "addq %%rax, %[c1b]\n\t" \
    "adcq %%rdx, %[c2b]\n\t" \
    "adcq $0, %[c0b]\n\t" \
    "movq %[c1a], 32(%[buf])\n\t" \
    "xorl %k[c1a], %k[c1a]\n\t" \
    "movq %[c1b], 96(%[buf])\n\t" \
    "xorl %k[c1b], %k[c1b]\n\t" \
    "movq 16(%[pa1]), %%rax\n\t" \
    "mulq 24(%[pb1])\n\t" \
    "addq %%rax, %[c2a]\n\t" \
    "adcq %%rdx, %[c0a]\n\t" \
    "adcq $0, %[c1a]\n\t" \
    "movq 16(%[pa2]), %%rax\n\t" \
    "mulq 24(%[pb2])\n\t" \
    "addq %%rax, %[c2b]\n\t" \
    "adcq %%rdx, %[c0b]\n\t" \
    "adcq $0, %[c1b]\n\t" \
    "movq 24(%[pa1]), %%rax\n\t" \
    "mulq 16(%[pb1])\n\t" \
    "addq %%rax, %[c2a]\n\t" \
    "adcq %%rdx, %[c0a]\n\t" \
    "adcq $0, %[c1a]\n\t" \
    "movq 24(%[pa2]), %%rax\n\t" \
    "mulq 16(%[pb2])\n\t" \
    "addq %%rax, %[c2b]\n\t" \
    "adcq %%rdx, %[c0b]\n\t" \
    "adcq $0, %[c1b]\n\t" \
    "movq %[c2a], 40(%[buf])\n\t" \
    "xorl %k[c2a], %k[c2a]\n\t" \
    "movq %[c2b], 104(%[buf])\n\t" \
    "xorl %k[c2b], %k[c2b]\n\t" \
    "movq 24(%[pa1]), %%rax\n\t" \
    "mulq 24(%[pb1])\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq %%rdx, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "movq 24(%[pa2]), %%rax\n\t" \
    "mulq 24(%[pb2])\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq %%rdx, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "movq %[c0a], 48(%[buf])\n\t" \
    "xorl %k[c0a], %k[c0a]\n\t" \
    "movq %[c0b], 112(%[buf])\n\t" \
    "xorl %k[c0b], %k[c0b]\n\t" \
    "movq %[c1a], 56(%[buf])\n\t" \
    "movq %[c1b], 120(%[buf])\n\t" \
    "movq 0(%[buf]), %[c0a]\n\t" \
    "movq 8(%[buf]), %[c1a]\n\t" \
    "movq 16(%[buf]), %[c2a]\n\t" \
    "movq 24(%[buf]), %[pa1]\n\t" \
    "movq 64(%[buf]), %[c0b]\n\t" \
    "movq 72(%[buf]), %[c1b]\n\t" \
    "movq 80(%[buf]), %[c2b]\n\t" \
    "movq 88(%[buf]), %[pa2]\n\t" \
    "movq 32(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb1]\n\t" \
    "movq 96(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb2]\n\t" \
    "movq 40(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c1a]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[pb1], %[c1a]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb1]\n\t" \
    "movq 104(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c1b]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[pb2], %[c1b]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb2]\n\t" \
    "movq 48(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c2a]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[pb1], %[c2a]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb1]\n\t" \
    "movq 112(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c2b]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[pb2], %[c2b]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb2]\n\t" \
    "movq 56(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[pa1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[pb1], %[pa1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb1]\n\t" \
    "movq 120(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[pa2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[pb2], %[pa2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb2]\n\t" \
    "movq %[pb1], %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq %%rdx, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "adcq $0, %[pa1]\n\t" \
    "sbbq %%rax, %%rax\n\t" \
    "andq %[rc], %%rax\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq $0, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "adcq $0, %[pa1]\n\t" \
    "movq %[pb2], %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq %%rdx, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "adcq $0, %[pa2]\n\t" \
    "sbbq %%rax, %%rax\n\t" \
    "andq %[rc], %%rax\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq $0, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "adcq $0, %[pa2]\n\t" \
    "movq %[c0a], 0(%[buf])\n\t" \
    "movq %[c1a], 8(%[buf])\n\t" \
    "movq %[c2a], 16(%[buf])\n\t" \
    "movq %[pa1], 24(%[buf])\n\t" \
    "movq %[c0b], 64(%[buf])\n\t" \
    "movq %[c1b], 72(%[buf])\n\t" \
    "movq %[c2b], 80(%[buf])\n\t" \
    "movq %[pa2], 88(%[buf])\n\t"

#define FE_SQR2_ASM \
    "xorl %k[c0a], %k[c0a]\n\t" \
    "xorl %k[c1a], %k[c1a]\n\t" \
    "xorl %k[c2a], %k[c2a]\n\t" \
    "xorl %k[c0b], %k[c0b]\n\t" \
    "xorl %k[c1b], %k[c1b]\n\t" \
    "xorl %k[c2b], %k[c2b]\n\t" \
    "movq 0(%[pa1]), %%rax\n\t" \
    "mulq 0(%[pa1])\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq %%rdx, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "movq 0(%[pa2]), %%rax\n\t" \
    "mulq 0(%[pa2])\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq %%rdx, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "movq %[c0a], 0(%[buf])\n\t" \
    "xorl %k[c0a], %k[c0a]\n\t" \
    "movq %[c0b], 64(%[buf])\n\t" \
    "xorl %k[c0b], %k[c0b]\n\t" \
    "movq 0(%[pa1]), %%rax\n\t" \
    "mulq 8(%[pa1])\n\t" \
    "addq %%rax, %[c1a]\n\t" \
    "adcq %%rdx, %[c2a]\n\t" \
    "adcq $0, %[c0a]\n\t" \
    "addq %%rax, %[c1a]\n\t" \
    "adcq %%rdx, %[c2a]\n\t" \
    "adcq $0, %[c0a]\n\t" \
    "movq 0(%[pa2]), %%rax\n\t" \
    "mulq 8(%[pa2])\n\t" \
    "addq %%rax, %[c1b]\n\t" \
    "adcq %%rdx, %[c2b]\n\t" \
    "adcq $0, %[c0b]\n\t" \
    "addq %%rax, %[c1b]\n\t" \
    "adcq %%rdx, %[c2b]\n\t" \
    "adcq $0, %[c0b]\n\t" \
    "movq %[c1a], 8(%[buf])\n\t" \
    "xorl %k[c1a], %k[c1a]\n\t" \
    "movq %[c1b], 72(%[buf])\n\t" \
    "xorl %k[c1b], %k[c1b]\n\t" \
    "movq 0(%[pa1]), %%rax\n\t" \
    "mulq 16(%[pa1])\n\t" \
    "addq %%rax, %[c2a]\n\t" \
    "adcq %%rdx, %[c0a]\n\t" \
    "adcq $0, %[c1a]\n\t" \
    "addq %%rax, %[c2a]\n\t" \
    "adcq %%rdx, %[c0a]\n\t" \
    "adcq $0, %[c1a]\n\t" \
    "movq 0(%[pa2]), %%rax\n\t" \
    "mulq 16(%[pa2])\n\t" \
    "addq %%rax, %[c2b]\n\t" \
    "adcq %%rdx, %[c0b]\n\t" \
    "adcq $0, %[c1b]\n\t" \
    "addq %%rax, %[c2b]\n\t" \
    "adcq %%rdx, %[c0b]\n\t" \
    "adcq $0, %[c1b]\n\t" \
    "movq 8(%[pa1]), %%rax\n\t" \
    "mulq 8(%[pa1])\n\t" \
    "addq %%rax, %[c2a]\n\t" \
    "adcq %%rdx, %[c0a]\n\t" \
    "adcq $0, %[c1a]\n\t" \
    "movq 8(%[pa2]), %%rax\n\t" \
    "mulq 8(%[pa2])\n\t" \
    "addq %%rax, %[c2b]\n\t" \
    "adcq %%rdx, %[c0b]\n\t" \
    "adcq $0, %[c1b]\n\t" \
    "movq %[c2a], 16(%[buf])\n\t" \
    "xorl %k[c2a], %k[c2a]\n\t" \
    "movq %[c2b], 80(%[buf])\n\t" \
    "xorl %k[c2b], %k[c2b]\n\t" \
    "movq 0(%[pa1]), %%rax\n\t" \
    "mulq 24(%[pa1])\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq %%rdx, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq %%rdx, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "movq 0(%[pa2]), %%rax\n\t" \
    "mulq 24(%[pa2])\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq %%rdx, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq %%rdx, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "movq 8(%[pa1]), %%rax\n\t" \
    "mulq 16(%[pa1])\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq %%rdx, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq %%rdx, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "movq 8(%[pa2]), %%rax\n\t" \
    "mulq 16(%[pa2])\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq %%rdx, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq %%rdx, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "movq %[c0a], 24(%[buf])\n\t" \
    "xorl %k[c0a], %k[c0a]\n\t" \
    "movq %[c0b], 88(%[buf])\n\t" \
    "xorl %k[c0b], %k[c0b]\n\t" \
    "movq 8(%[pa1]), %%rax\n\t" \
    "mulq 24(%[pa1])\n\t" \
    "addq %%rax, %[c1a]\n\t" \
    "adcq %%rdx, %[c2a]\n\t" \
    "adcq $0, %[c0a]\n\t" \
    "addq %%rax, %[c1a]\n\t" \
    "adcq %%rdx, %[c2a]\n\t" \
    "adcq $0, %[c0a]\n\t" \
    "movq 8(%[pa2]), %%rax\n\t" \
    "mulq 24(%[pa2])\n\t" \
    "addq %%rax, %[c1b]\n\t" \
    "adcq %%rdx, %[c2b]\n\t" \
    "adcq $0, %[c0b]\n\t" \
    "addq %%rax, %[c1b]\n\t" \
    "adcq %%rdx, %[c2b]\n\t" \
    "adcq $0, %[c0b]\n\t" \
    "movq 16(%[pa1]), %%rax\n\t" \
    "mulq 16(%[pa1])\n\t" \
    "addq %%rax, %[c1a]\n\t" \
    "adcq %%rdx, %[c2a]\n\t" \
    "adcq $0, %[c0a]\n\t" \
    "movq 16(%[pa2]), %%rax\n\t" \
    "mulq 16(%[pa2])\n\t" \
    "addq %%rax, %[c1b]\n\t" \
    "adcq %%rdx, %[c2b]\n\t" \
    "adcq $0, %[c0b]\n\t" \
    "movq %[c1a], 32(%[buf])\n\t" \
    "xorl %k[c1a], %k[c1a]\n\t" \
    "movq %[c1b], 96(%[buf])\n\t" \
    "xorl %k[c1b], %k[c1b]\n\t" \
    "movq 16(%[pa1]), %%rax\n\t" \
    "mulq 24(%[pa1])\n\t" \
    "addq %%rax, %[c2a]\n\t" \
    "adcq %%rdx, %[c0a]\n\t" \
    "adcq $0, %[c1a]\n\t" \
    "addq %%rax, %[c2a]\n\t" \
    "adcq %%rdx, %[c0a]\n\t" \
    "adcq $0, %[c1a]\n\t" \
    "movq 16(%[pa2]), %%rax\n\t" \
    "mulq 24(%[pa2])\n\t" \
    "addq %%rax, %[c2b]\n\t" \
    "adcq %%rdx, %[c0b]\n\t" \
    "adcq $0, %[c1b]\n\t" \
    "addq %%rax, %[c2b]\n\t" \
    "adcq %%rdx, %[c0b]\n\t" \
    "adcq $0, %[c1b]\n\t" \
    "movq %[c2a], 40(%[buf])\n\t" \
    "xorl %k[c2a], %k[c2a]\n\t" \
    "movq %[c2b], 104(%[buf])\n\t" \
    "xorl %k[c2b], %k[c2b]\n\t" \
    "movq 24(%[pa1]), %%rax\n\t" \
    "mulq 24(%[pa1])\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq %%rdx, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "movq 24(%[pa2]), %%rax\n\t" \
    "mulq 24(%[pa2])\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq %%rdx, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "movq %[c0a], 48(%[buf])\n\t" \
    "xorl %k[c0a], %k[c0a]\n\t" \
    "movq %[c0b], 112(%[buf])\n\t" \
    "xorl %k[c0b], %k[c0b]\n\t" \
    "movq %[c1a], 56(%[buf])\n\t" \
    "movq %[c1b], 120(%[buf])\n\t" \
    "movq 0(%[buf]), %[c0a]\n\t" \
    "movq 8(%[buf]), %[c1a]\n\t" \
    "movq 16(%[buf]), %[c2a]\n\t" \
    "movq 24(%[buf]), %[pa1]\n\t" \
    "movq 64(%[buf]), %[c0b]\n\t" \
    "movq 72(%[buf]), %[c1b]\n\t" \
    "movq 80(%[buf]), %[c2b]\n\t" \
    "movq 88(%[buf]), %[pa2]\n\t" \
    "movq 32(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb1]\n\t" \
    "movq 96(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb2]\n\t" \
    "movq 40(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c1a]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[pb1], %[c1a]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb1]\n\t" \
    "movq 104(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c1b]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[pb2], %[c1b]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb2]\n\t" \
    "movq 48(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c2a]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[pb1], %[c2a]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb1]\n\t" \
    "movq 112(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c2b]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[pb2], %[c2b]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb2]\n\t" \
    "movq 56(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[pa1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[pb1], %[pa1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb1]\n\t" \
    "movq 120(%[buf]), %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[pa2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[pb2], %[pa2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[pb2]\n\t" \
    "movq %[pb1], %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq %%rdx, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "adcq $0, %[pa1]\n\t" \
    "sbbq %%rax, %%rax\n\t" \
    "andq %[rc], %%rax\n\t" \
    "addq %%rax, %[c0a]\n\t" \
    "adcq $0, %[c1a]\n\t" \
    "adcq $0, %[c2a]\n\t" \
    "adcq $0, %[pa1]\n\t" \
    "movq %[pb2], %%rax\n\t" \
    "mulq %[rc]\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq %%rdx, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "adcq $0, %[pa2]\n\t" \
    "sbbq %%rax, %%rax\n\t" \
    "andq %[rc], %%rax\n\t" \
    "addq %%rax, %[c0b]\n\t" \
    "adcq $0, %[c1b]\n\t" \
    "adcq $0, %[c2b]\n\t" \
    "adcq $0, %[pa2]\n\t" \
    "movq %[c0a], 0(%[buf])\n\t" \
    "movq %[c1a], 8(%[buf])\n\t" \
    "movq %[c2a], 16(%[buf])\n\t" \
    "movq %[pa1], 24(%[buf])\n\t" \
    "movq %[c0b], 64(%[buf])\n\t" \
    "movq %[c1b], 72(%[buf])\n\t" \
    "movq %[c2b], 80(%[buf])\n\t" \
    "movq %[pa2], 88(%[buf])\n\t"


#if K71_INL == 2
#define FE1_ATTR static __attribute__((noinline))
#else
#define FE1_ATTR static inline
#endif
static const uint64_t RCM = RC;           /* RC en mémoire (adressage RIP) : économise un registre */
FE1_ATTR void fe_mul(fe r, const fe a, const fe b) {
    __asm__ volatile(FE_MUL_ASM
            :
            : [r] "r"(r), [a] "r"(a), [b] "r"(b), [rc] "m"(RCM)
            : "rax", "rdx", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "cc", "memory");
    fe_norm(r);
}

/* r = a² mod p : 10 produits au lieu de 16 (produits croisés ajoutés deux fois) */
FE1_ATTR void fe_sqr(fe r, const fe a) {
    __asm__ volatile(FE_SQR_ASM
            :
            : [r] "r"(r), [a] "r"(a), [rc] "m"(RCM)
            : "rax", "rdx", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "cc", "memory");
    fe_norm(r);
}

/*
 * Versions 2 voies : deux produits (ou deux carrés) indépendants dans un seul bloc asm,
 * entrelacés groupe par groupe. Objectif : recouvrir les chaînes de retenue.
 * Sur Ivy Bridge, add/adc coûtent 2 cycles de latence sur les flags et un fe_mul est
 * une chaîne sérielle d'une centaine de cycles pour seulement ~130 uops ; deux chaînes
 * indépendantes tiennent dans le même temps. L'accumulateur n'a que 3 mots par produit
 * (Comba avec rotation de registres) pour que les deux tiennent dans les 15 registres.
 * Les 8 mots intermédiaires passent par buf[] (pile, L1) ; le repliement mod p est
 * lui aussi entrelacé et réécrit son résultat dans buf[].
 * Recouvrement des sorties et des entrées autorisé : tout est lu avant d'être écrit.
 */
/* ---- généré par gen2r.py : produit par lignes, 2 voies ---- */
#define FE_MUL2R_ASM \
    "movq 0(%[buf]), %%rax\n\t" \
    "mulq 32(%[buf])\n\t" \
    "movq %%rax, 128(%[buf])\n\t" \
    "movq %%rdx, %[x0]\n\t" \
    "movq 64(%[buf]), %%rax\n\t" \
    "mulq 96(%[buf])\n\t" \
    "movq %%rax, 192(%[buf])\n\t" \
    "movq %%rdx, %[y0]\n\t" \
    "movq 0(%[buf]), %%rax\n\t" \
    "mulq 40(%[buf])\n\t" \
    "addq %%rax, %[x0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x1]\n\t" \
    "movq 64(%[buf]), %%rax\n\t" \
    "mulq 104(%[buf])\n\t" \
    "addq %%rax, %[y0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y1]\n\t" \
    "movq 0(%[buf]), %%rax\n\t" \
    "mulq 48(%[buf])\n\t" \
    "addq %%rax, %[x1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x2]\n\t" \
    "movq 64(%[buf]), %%rax\n\t" \
    "mulq 112(%[buf])\n\t" \
    "addq %%rax, %[y1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y2]\n\t" \
    "movq 0(%[buf]), %%rax\n\t" \
    "mulq 56(%[buf])\n\t" \
    "addq %%rax, %[x2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x3]\n\t" \
    "movq 64(%[buf]), %%rax\n\t" \
    "mulq 120(%[buf])\n\t" \
    "addq %%rax, %[y2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y3]\n\t" \
    "movq 8(%[buf]), %%rax\n\t" \
    "mulq 32(%[buf])\n\t" \
    "addq %%rax, %[x0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %[x0], 136(%[buf])\n\t" \
    "movq %%rdx, %[x0]\n\t" \
    "movq 72(%[buf]), %%rax\n\t" \
    "mulq 96(%[buf])\n\t" \
    "addq %%rax, %[y0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %[y0], 200(%[buf])\n\t" \
    "movq %%rdx, %[y0]\n\t" \
    "movq 8(%[buf]), %%rax\n\t" \
    "mulq 40(%[buf])\n\t" \
    "addq %%rax, %[x1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x0], %[x1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x0]\n\t" \
    "movq 72(%[buf]), %%rax\n\t" \
    "mulq 104(%[buf])\n\t" \
    "addq %%rax, %[y1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y0], %[y1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y0]\n\t" \
    "movq 8(%[buf]), %%rax\n\t" \
    "mulq 48(%[buf])\n\t" \
    "addq %%rax, %[x2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x0], %[x2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x0]\n\t" \
    "movq 72(%[buf]), %%rax\n\t" \
    "mulq 112(%[buf])\n\t" \
    "addq %%rax, %[y2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y0], %[y2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y0]\n\t" \
    "movq 8(%[buf]), %%rax\n\t" \
    "mulq 56(%[buf])\n\t" \
    "addq %%rax, %[x3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x0], %[x3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x0]\n\t" \
    "movq 72(%[buf]), %%rax\n\t" \
    "mulq 120(%[buf])\n\t" \
    "addq %%rax, %[y3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y0], %[y3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y0]\n\t" \
    "movq 16(%[buf]), %%rax\n\t" \
    "mulq 32(%[buf])\n\t" \
    "addq %%rax, %[x1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %[x1], 144(%[buf])\n\t" \
    "movq %%rdx, %[x1]\n\t" \
    "movq 80(%[buf]), %%rax\n\t" \
    "mulq 96(%[buf])\n\t" \
    "addq %%rax, %[y1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %[y1], 208(%[buf])\n\t" \
    "movq %%rdx, %[y1]\n\t" \
    "movq 16(%[buf]), %%rax\n\t" \
    "mulq 40(%[buf])\n\t" \
    "addq %%rax, %[x2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x1], %[x2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x1]\n\t" \
    "movq 80(%[buf]), %%rax\n\t" \
    "mulq 104(%[buf])\n\t" \
    "addq %%rax, %[y2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y1], %[y2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y1]\n\t" \
    "movq 16(%[buf]), %%rax\n\t" \
    "mulq 48(%[buf])\n\t" \
    "addq %%rax, %[x3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x1], %[x3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x1]\n\t" \
    "movq 80(%[buf]), %%rax\n\t" \
    "mulq 112(%[buf])\n\t" \
    "addq %%rax, %[y3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y1], %[y3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y1]\n\t" \
    "movq 16(%[buf]), %%rax\n\t" \
    "mulq 56(%[buf])\n\t" \
    "addq %%rax, %[x0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x1], %[x0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x1]\n\t" \
    "movq 80(%[buf]), %%rax\n\t" \
    "mulq 120(%[buf])\n\t" \
    "addq %%rax, %[y0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y1], %[y0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y1]\n\t" \
    "movq 24(%[buf]), %%rax\n\t" \
    "mulq 32(%[buf])\n\t" \
    "addq %%rax, %[x2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %[x2], 152(%[buf])\n\t" \
    "movq %%rdx, %[x2]\n\t" \
    "movq 88(%[buf]), %%rax\n\t" \
    "mulq 96(%[buf])\n\t" \
    "addq %%rax, %[y2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %[y2], 216(%[buf])\n\t" \
    "movq %%rdx, %[y2]\n\t" \
    "movq 24(%[buf]), %%rax\n\t" \
    "mulq 40(%[buf])\n\t" \
    "addq %%rax, %[x3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x2], %[x3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x2]\n\t" \
    "movq 88(%[buf]), %%rax\n\t" \
    "mulq 104(%[buf])\n\t" \
    "addq %%rax, %[y3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y2], %[y3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y2]\n\t" \
    "movq 24(%[buf]), %%rax\n\t" \
    "mulq 48(%[buf])\n\t" \
    "addq %%rax, %[x0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x2], %[x0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x2]\n\t" \
    "movq 88(%[buf]), %%rax\n\t" \
    "mulq 112(%[buf])\n\t" \
    "addq %%rax, %[y0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y2], %[y0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y2]\n\t" \
    "movq 24(%[buf]), %%rax\n\t" \
    "mulq 56(%[buf])\n\t" \
    "addq %%rax, %[x1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x2], %[x1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x2]\n\t" \
    "movq 88(%[buf]), %%rax\n\t" \
    "mulq 120(%[buf])\n\t" \
    "addq %%rax, %[y1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y2], %[y1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y2]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[x3]\n\t" \
    "movq 128(%[buf]), %[x3]\n\t" \
    "addq %%rax, %[x3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[y3]\n\t" \
    "movq 192(%[buf]), %[y3]\n\t" \
    "addq %%rax, %[y3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[x0]\n\t" \
    "movq 136(%[buf]), %[x0]\n\t" \
    "addq %%rax, %[x0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x4], %[x0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[y0]\n\t" \
    "movq 200(%[buf]), %[y0]\n\t" \
    "addq %%rax, %[y0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y4], %[y0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[x1]\n\t" \
    "movq 144(%[buf]), %[x1]\n\t" \
    "addq %%rax, %[x1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x4], %[x1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[y1]\n\t" \
    "movq 208(%[buf]), %[y1]\n\t" \
    "addq %%rax, %[y1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y4], %[y1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[x2]\n\t" \
    "movq 152(%[buf]), %[x2]\n\t" \
    "addq %%rax, %[x2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x4], %[x2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[y2]\n\t" \
    "movq 216(%[buf]), %[y2]\n\t" \
    "addq %%rax, %[y2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y4], %[y2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[x4]\n\t" \
    "addq %%rax, %[x3]\n\t" \
    "adcq %%rdx, %[x0]\n\t" \
    "adcq $0, %[x1]\n\t" \
    "adcq $0, %[x2]\n\t" \
    "sbbq %%rax, %%rax\n\t" \
    "andq %[rc], %%rax\n\t" \
    "addq %%rax, %[x3]\n\t" \
    "adcq $0, %[x0]\n\t" \
    "adcq $0, %[x1]\n\t" \
    "adcq $0, %[x2]\n\t" \
    "movq %[x3], 128(%[buf])\n\t" \
    "movq %[x0], 136(%[buf])\n\t" \
    "movq %[x1], 144(%[buf])\n\t" \
    "movq %[x2], 152(%[buf])\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[y4]\n\t" \
    "addq %%rax, %[y3]\n\t" \
    "adcq %%rdx, %[y0]\n\t" \
    "adcq $0, %[y1]\n\t" \
    "adcq $0, %[y2]\n\t" \
    "sbbq %%rax, %%rax\n\t" \
    "andq %[rc], %%rax\n\t" \
    "addq %%rax, %[y3]\n\t" \
    "adcq $0, %[y0]\n\t" \
    "adcq $0, %[y1]\n\t" \
    "adcq $0, %[y2]\n\t" \
    "movq %[y3], 192(%[buf])\n\t" \
    "movq %[y0], 200(%[buf])\n\t" \
    "movq %[y1], 208(%[buf])\n\t" \
    "movq %[y2], 216(%[buf])\n\t" \

#define FE_SQR2R_ASM \
    "movq 0(%[buf]), %%rax\n\t" \
    "mulq 8(%[buf])\n\t" \
    "movq %%rax, 136(%[buf])\n\t" \
    "movq %%rdx, %[x0]\n\t" \
    "movq 64(%[buf]), %%rax\n\t" \
    "mulq 72(%[buf])\n\t" \
    "movq %%rax, 200(%[buf])\n\t" \
    "movq %%rdx, %[y0]\n\t" \
    "movq 0(%[buf]), %%rax\n\t" \
    "mulq 16(%[buf])\n\t" \
    "addq %%rax, %[x0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x1]\n\t" \
    "movq %[x0], 144(%[buf])\n\t" \
    "movq 64(%[buf]), %%rax\n\t" \
    "mulq 80(%[buf])\n\t" \
    "addq %%rax, %[y0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y1]\n\t" \
    "movq %[y0], 208(%[buf])\n\t" \
    "movq 0(%[buf]), %%rax\n\t" \
    "mulq 24(%[buf])\n\t" \
    "addq %%rax, %[x1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x0]\n\t" \
    "movq 64(%[buf]), %%rax\n\t" \
    "mulq 88(%[buf])\n\t" \
    "addq %%rax, %[y1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y0]\n\t" \
    "movq 8(%[buf]), %%rax\n\t" \
    "mulq 16(%[buf])\n\t" \
    "addq %%rax, %[x1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x2]\n\t" \
    "movq %[x1], 152(%[buf])\n\t" \
    "movq 72(%[buf]), %%rax\n\t" \
    "mulq 80(%[buf])\n\t" \
    "addq %%rax, %[y1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y2]\n\t" \
    "movq %[y1], 216(%[buf])\n\t" \
    "movq 8(%[buf]), %%rax\n\t" \
    "mulq 24(%[buf])\n\t" \
    "addq %%rax, %[x0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x2], %[x0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x2]\n\t" \
    "movq %[x0], 160(%[buf])\n\t" \
    "movq 72(%[buf]), %%rax\n\t" \
    "mulq 88(%[buf])\n\t" \
    "addq %%rax, %[y0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y2], %[y0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y2]\n\t" \
    "movq %[y0], 224(%[buf])\n\t" \
    "movq 16(%[buf]), %%rax\n\t" \
    "mulq 24(%[buf])\n\t" \
    "addq %%rax, %[x2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x0]\n\t" \
    "movq 80(%[buf]), %%rax\n\t" \
    "mulq 88(%[buf])\n\t" \
    "addq %%rax, %[y2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y0]\n\t" \
    "movq 0(%[buf]), %%rax\n\t" \
    "mulq %%rax\n\t" \
    "movq %%rax, 128(%[buf])\n\t" \
    "movq %%rdx, 264(%[buf])\n\t" \
    "movq 64(%[buf]), %%rax\n\t" \
    "mulq %%rax\n\t" \
    "movq %%rax, 192(%[buf])\n\t" \
    "movq %%rdx, 328(%[buf])\n\t" \
    "movq 8(%[buf]), %%rax\n\t" \
    "mulq %%rax\n\t" \
    "movq %%rax, 272(%[buf])\n\t" \
    "movq %%rdx, 280(%[buf])\n\t" \
    "movq 72(%[buf]), %%rax\n\t" \
    "mulq %%rax\n\t" \
    "movq %%rax, 336(%[buf])\n\t" \
    "movq %%rdx, 344(%[buf])\n\t" \
    "movq 16(%[buf]), %%rax\n\t" \
    "mulq %%rax\n\t" \
    "movq %%rax, 288(%[buf])\n\t" \
    "movq %%rdx, 296(%[buf])\n\t" \
    "movq 80(%[buf]), %%rax\n\t" \
    "mulq %%rax\n\t" \
    "movq %%rax, 352(%[buf])\n\t" \
    "movq %%rdx, 360(%[buf])\n\t" \
    "movq 24(%[buf]), %%rax\n\t" \
    "mulq %%rax\n\t" \
    "movq %%rax, 304(%[buf])\n\t" \
    "movq %%rdx, 312(%[buf])\n\t" \
    "movq 88(%[buf]), %%rax\n\t" \
    "mulq %%rax\n\t" \
    "movq %%rax, 368(%[buf])\n\t" \
    "movq %%rdx, 376(%[buf])\n\t" \
    "movq %[x0], %[x1]\n\t" \
    "shrq $63, %[x1]\n\t" \
    "movq %[x1], 184(%[buf])\n\t" \
    "movq %[y0], %[y1]\n\t" \
    "shrq $63, %[y1]\n\t" \
    "movq %[y1], 248(%[buf])\n\t" \
    "shldq $1, %[x2], %[x0]\n\t" \
    "shldq $1, %[y2], %[y0]\n\t" \
    "movq 160(%[buf]), %[x1]\n\t" \
    "shldq $1, %[x1], %[x2]\n\t" \
    "movq 224(%[buf]), %[y1]\n\t" \
    "shldq $1, %[y1], %[y2]\n\t" \
    "movq 152(%[buf]), %[x3]\n\t" \
    "shldq $1, %[x3], %[x1]\n\t" \
    "movq %[x1], 160(%[buf])\n\t" \
    "movq 216(%[buf]), %[y3]\n\t" \
    "shldq $1, %[y3], %[y1]\n\t" \
    "movq %[y1], 224(%[buf])\n\t" \
    "movq 144(%[buf]), %[x1]\n\t" \
    "shldq $1, %[x1], %[x3]\n\t" \
    "movq %[x3], 152(%[buf])\n\t" \
    "movq 208(%[buf]), %[y1]\n\t" \
    "shldq $1, %[y1], %[y3]\n\t" \
    "movq %[y3], 216(%[buf])\n\t" \
    "movq 136(%[buf]), %[x3]\n\t" \
    "shldq $1, %[x3], %[x1]\n\t" \
    "movq %[x1], 144(%[buf])\n\t" \
    "movq 200(%[buf]), %[y3]\n\t" \
    "shldq $1, %[y3], %[y1]\n\t" \
    "movq %[y1], 208(%[buf])\n\t" \
    "addq %[x3], %[x3]\n\t" \
    "movq %[x3], 136(%[buf])\n\t" \
    "addq %[y3], %[y3]\n\t" \
    "movq %[y3], 200(%[buf])\n\t" \
    "movq 136(%[buf]), %%rax\n\t" \
    "addq 264(%[buf]), %%rax\n\t" \
    "movq %%rax, 136(%[buf])\n\t" \
    "movq 144(%[buf]), %%rax\n\t" \
    "adcq 272(%[buf]), %%rax\n\t" \
    "movq %%rax, 144(%[buf])\n\t" \
    "movq 152(%[buf]), %%rax\n\t" \
    "adcq 280(%[buf]), %%rax\n\t" \
    "movq %%rax, 152(%[buf])\n\t" \
    "movq 160(%[buf]), %[x1]\n\t" \
    "adcq 288(%[buf]), %[x1]\n\t" \
    "adcq 296(%[buf]), %[x2]\n\t" \
    "adcq 304(%[buf]), %[x0]\n\t" \
    "movq 184(%[buf]), %[x3]\n\t" \
    "adcq 312(%[buf]), %[x3]\n\t" \
    "movq 200(%[buf]), %%rax\n\t" \
    "addq 328(%[buf]), %%rax\n\t" \
    "movq %%rax, 200(%[buf])\n\t" \
    "movq 208(%[buf]), %%rax\n\t" \
    "adcq 336(%[buf]), %%rax\n\t" \
    "movq %%rax, 208(%[buf])\n\t" \
    "movq 216(%[buf]), %%rax\n\t" \
    "adcq 344(%[buf]), %%rax\n\t" \
    "movq %%rax, 216(%[buf])\n\t" \
    "movq 224(%[buf]), %[y1]\n\t" \
    "adcq 352(%[buf]), %[y1]\n\t" \
    "adcq 360(%[buf]), %[y2]\n\t" \
    "adcq 368(%[buf]), %[y0]\n\t" \
    "movq 248(%[buf]), %[y3]\n\t" \
    "adcq 376(%[buf]), %[y3]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[x1]\n\t" \
    "movq 128(%[buf]), %[x1]\n\t" \
    "addq %%rax, %[x1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[y1]\n\t" \
    "movq 192(%[buf]), %[y1]\n\t" \
    "addq %%rax, %[y1]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[x2]\n\t" \
    "movq 136(%[buf]), %[x2]\n\t" \
    "addq %%rax, %[x2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x4], %[x2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[y2]\n\t" \
    "movq 200(%[buf]), %[y2]\n\t" \
    "addq %%rax, %[y2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y4], %[y2]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[x0]\n\t" \
    "movq 144(%[buf]), %[x0]\n\t" \
    "addq %%rax, %[x0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x4], %[x0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[y0]\n\t" \
    "movq 208(%[buf]), %[y0]\n\t" \
    "addq %%rax, %[y0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y4], %[y0]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[x3]\n\t" \
    "movq 152(%[buf]), %[x3]\n\t" \
    "addq %%rax, %[x3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[x4], %[x3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[x4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[y3]\n\t" \
    "movq 216(%[buf]), %[y3]\n\t" \
    "addq %%rax, %[y3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "addq %[y4], %[y3]\n\t" \
    "adcq $0, %%rdx\n\t" \
    "movq %%rdx, %[y4]\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[x4]\n\t" \
    "addq %%rax, %[x1]\n\t" \
    "adcq %%rdx, %[x2]\n\t" \
    "adcq $0, %[x0]\n\t" \
    "adcq $0, %[x3]\n\t" \
    "sbbq %%rax, %%rax\n\t" \
    "andq %[rc], %%rax\n\t" \
    "addq %%rax, %[x1]\n\t" \
    "adcq $0, %[x2]\n\t" \
    "adcq $0, %[x0]\n\t" \
    "adcq $0, %[x3]\n\t" \
    "movq %[x1], 128(%[buf])\n\t" \
    "movq %[x2], 136(%[buf])\n\t" \
    "movq %[x0], 144(%[buf])\n\t" \
    "movq %[x3], 152(%[buf])\n\t" \
    "movq %[rc], %%rax\n\t" \
    "mulq %[y4]\n\t" \
    "addq %%rax, %[y1]\n\t" \
    "adcq %%rdx, %[y2]\n\t" \
    "adcq $0, %[y0]\n\t" \
    "adcq $0, %[y3]\n\t" \
    "sbbq %%rax, %%rax\n\t" \
    "andq %[rc], %%rax\n\t" \
    "addq %%rax, %[y1]\n\t" \
    "adcq $0, %[y2]\n\t" \
    "adcq $0, %[y0]\n\t" \
    "adcq $0, %[y3]\n\t" \
    "movq %[y1], 192(%[buf])\n\t" \
    "movq %[y2], 200(%[buf])\n\t" \
    "movq %[y0], 208(%[buf])\n\t" \
    "movq %[y3], 216(%[buf])\n\t" \



/* K71_CP : 1 = copies vers/depuis buf[] mot par mot en registres généraux (v12), 0 = memcpy (c11).
 * Sur Ivy Bridge, gcc faisait ces memcpy en vecteurs : rangements de 16 octets puis relecture en
 * 32 octets (ymm), ou mots de 8 octets relus en 16 : la transmission rangement->chargement échoue
 * (le chargement chevauche deux rangements) et chaque échec coûte ~12 cycles sur la chaîne. */
#if K71_CP
static inline __attribute__((always_inline)) void cp4(uint64_t *d, const uint64_t *s) {
    /* en asm : gcc ne peut ni fusionner les mots en vecteurs (SLP) ni relire en 16/32 octets */
    uint64_t a, b, c, e;
    __asm__("movq 0(%[s]), %[a]\n\tmovq 8(%[s]), %[b]\n\tmovq 16(%[s]), %[c]\n\tmovq 24(%[s]), %[e]\n\t"
            "movq %[a], 0(%[d])\n\tmovq %[b], 8(%[d])\n\tmovq %[c], 16(%[d])\n\tmovq %[e], 24(%[d])"
            : [a] "=&r"(a), [b] "=&r"(b), [c] "=&r"(c), [e] "=&r"(e), "=m"(*(uint64_t(*)[4])d)
            : [s] "r"(s), [d] "r"(d), "m"(*(const uint64_t(*)[4])s));
}
#define CP4(d, s) cp4((uint64_t *)(d), (const uint64_t *)(s))
#else
#define CP4(d, s) memcpy((d), (s), 32)
#endif
#if FE_ROWS
/*
 * v8 : deux produits par lignes, entrelacés par groupes (chaque groupe consomme ses
 * drapeaux avant que l'autre voie ne commence le sien). Tout passe par buf[] :
 *   0..3 a1, 4..7 b1, 8..11 a2, 12..15 b2 (copies : sorties et entrées peuvent se recouvrir),
 *   16..19 / 24..27 résultats, 16..31 et 32..47 mots intermédiaires.
 */
FE2_INLINE void fe_mul2(fe r1, const fe a1, const fe b1, fe r2, const fe a2, const fe b2) {
    uint64_t buf[48];
    CP4(buf, a1); CP4(buf + 4, b1); CP4(buf + 8, a2); CP4(buf + 12, b2);
    uint64_t x0, x1, x2, x3, x4, y0, y1, y2, y3, y4;
    __asm__ volatile(FE_MUL2R_ASM
        : [x0] "=&r"(x0), [x1] "=&r"(x1), [x2] "=&r"(x2), [x3] "=&r"(x3), [x4] "=&r"(x4),
          [y0] "=&r"(y0), [y1] "=&r"(y1), [y2] "=&r"(y2), [y3] "=&r"(y3), [y4] "=&r"(y4)
        : [buf] "r"(buf), [rc] "m"(RCM)
        : "rax", "rdx", "cc", "memory");
    CP4(r1, buf + 16); CP4(r2, buf + 24);
    fe_norm(r1); fe_norm(r2);
}

FE2_INLINE void fe_sqr2(fe r1, const fe a1, fe r2, const fe a2) {
    uint64_t buf[48];
    CP4(buf, a1); CP4(buf + 8, a2);
    uint64_t x0, x1, x2, x3, x4, y0, y1, y2, y3, y4;
    __asm__ volatile(FE_SQR2R_ASM
        : [x0] "=&r"(x0), [x1] "=&r"(x1), [x2] "=&r"(x2), [x3] "=&r"(x3), [x4] "=&r"(x4),
          [y0] "=&r"(y0), [y1] "=&r"(y1), [y2] "=&r"(y2), [y3] "=&r"(y3), [y4] "=&r"(y4)
        : [buf] "r"(buf), [rc] "m"(RCM)
        : "rax", "rdx", "cc", "memory");
    CP4(r1, buf + 16); CP4(r2, buf + 24);
    fe_norm(r1); fe_norm(r2);
}
#else
FE2_INLINE void fe_mul2(fe r1, const fe a1, const fe b1, fe r2, const fe a2, const fe b2) {
    uint64_t buf[16];
    const uint64_t *pa1 = a1, *pb1 = b1, *pa2 = a2, *pb2 = b2;
    uint64_t c0a, c1a, c2a, c0b, c1b, c2b;
    __asm__ volatile(FE_MUL2_ASM
            : [c0a] "=&r"(c0a), [c1a] "=&r"(c1a), [c2a] "=&r"(c2a),
              [c0b] "=&r"(c0b), [c1b] "=&r"(c1b), [c2b] "=&r"(c2b),
              [pa1] "+&r"(pa1), [pb1] "+&r"(pb1), [pa2] "+&r"(pa2), [pb2] "+&r"(pb2)
            : [buf] "r"(buf), [rc] "m"(RCM)
            : "rax", "rdx", "cc", "memory");
    r1[0] = buf[0]; r1[1] = buf[1]; r1[2] = buf[2]; r1[3] = buf[3];
    r2[0] = buf[8]; r2[1] = buf[9]; r2[2] = buf[10]; r2[3] = buf[11];
    fe_norm(r1); fe_norm(r2);
}

FE2_INLINE void fe_sqr2(fe r1, const fe a1, fe r2, const fe a2) {
    uint64_t buf[16];
    const uint64_t *pa1 = a1, *pa2 = a2;
    uint64_t c0a, c1a, c2a, c0b, c1b, c2b, pb1, pb2;
    __asm__ volatile(FE_SQR2_ASM
            : [c0a] "=&r"(c0a), [c1a] "=&r"(c1a), [c2a] "=&r"(c2a),
              [c0b] "=&r"(c0b), [c1b] "=&r"(c1b), [c2b] "=&r"(c2b),
              [pb1] "=&r"(pb1), [pb2] "=&r"(pb2),
              [pa1] "+&r"(pa1), [pa2] "+&r"(pa2)
            : [buf] "r"(buf), [rc] "m"(RCM)
            : "rax", "rdx", "cc", "memory");
    r1[0] = buf[0]; r1[1] = buf[1]; r1[2] = buf[2]; r1[3] = buf[3];
    r2[0] = buf[8]; r2[1] = buf[9]; r2[2] = buf[10]; r2[3] = buf[11];
    fe_norm(r1); fe_norm(r2);
}

#endif

static inline void fe_sqrn(fe r, const fe a, int n) {
    fe_sqr(r, a);
    while (--n > 0) fe_sqr(r, r);
}

/* inversion par Fermat a^(p-2), chaîne d'addition : 255 carrés + 15 produits (au lieu de ~500 opérations) */
static void fe_inv(fe r, const fe a) {
    fe x2, x3, x6, x9, x11, x22, x44, x88, x176, x220, x223, t;
    fe_sqr(x2, a); fe_mul(x2, x2, a);
    fe_sqr(x3, x2); fe_mul(x3, x3, a);
    fe_sqrn(x6, x3, 3); fe_mul(x6, x6, x3);
    fe_sqrn(x9, x6, 3); fe_mul(x9, x9, x3);
    fe_sqrn(x11, x9, 2); fe_mul(x11, x11, x2);
    fe_sqrn(x22, x11, 11); fe_mul(x22, x22, x11);
    fe_sqrn(x44, x22, 22); fe_mul(x44, x44, x22);
    fe_sqrn(x88, x44, 44); fe_mul(x88, x88, x44);
    fe_sqrn(x176, x88, 88); fe_mul(x176, x176, x88);
    fe_sqrn(x220, x176, 44); fe_mul(x220, x220, x44);
    fe_sqrn(x223, x220, 3); fe_mul(x223, x223, x3);
    fe_sqrn(t, x223, 23); fe_mul(t, t, x22);
    fe_sqrn(t, t, 5); fe_mul(t, t, a);
    fe_sqrn(t, t, 3); fe_mul(t, t, x2);
    fe_sqrn(t, t, 2); fe_mul(r, t, a);
}

static int fe_eq(const fe a, const fe b) { return !memcmp(a, b, sizeof(fe)); }
static int fe_zero(const fe a) { return !(a[0] | a[1] | a[2] | a[3]); }

/* ===================== Points (affine, usage hors boucle chaude) ===================== */

typedef struct { fe x, y; int inf; } pt;

static void pt_add(pt *r, const pt *p, const pt *q) {
    if (p->inf) { *r = *q; return; }
    if (q->inf) { *r = *p; return; }
    fe s, t, u;
    if (fe_eq(p->x, q->x)) {
        fe_add(t, p->y, q->y);
        if (fe_zero(t)) { r->inf = 1; return; }
        /* doublement : s = 3x²/2y */
        fe_sqr(u, p->x); fe_add(s, u, u); fe_add(s, s, u);
        fe_inv(t, t); fe_mul(s, s, t);
    } else {
        fe_sub(t, q->x, p->x); fe_inv(t, t);
        fe_sub(u, q->y, p->y); fe_mul(s, u, t);
    }
    pt o; o.inf = 0;
    fe_sqr(u, s); fe_sub(u, u, p->x); fe_sub(o.x, u, q->x);
    fe_sub(u, p->x, o.x); fe_mul(u, s, u); fe_sub(o.y, u, p->y);
    *r = o;
}

/* k*G, k sur 256 bits (mots petit-boutistes) */
static void pt_mulG(pt *r, const uint64_t k[4]) {
    pt acc = {.inf = 1}, b = {.inf = 0};
    memcpy(b.x, GXc, sizeof(fe)); memcpy(b.y, GYc, sizeof(fe));
    for (int i = 0; i < 256; i++) {
        if ((k[i >> 6] >> (i & 63)) & 1) pt_add(&acc, &acc, &b);
        pt_add(&b, &b, &b);
    }
    *r = acc;
}

/* ===================== SHA-256 4 voies (SSE) ===================== */

#define V __m128i
#define ADD(a, b) _mm_add_epi32(a, b)
#define XOR(a, b) _mm_xor_si128(a, b)
#define AND(a, b) _mm_and_si128(a, b)
#define OR(a, b) _mm_or_si128(a, b)
#ifndef K71_G1
#define K71_G1 0           /* port 0 : Sigma1 de SHA-256 en 5 décalages + 1 vpshufb */
#endif
#ifndef K71_TR
#define K71_TR 0
#endif
#ifndef K71_TF
#define K71_TF 0
#endif
#ifndef K71_H2
#define K71_H2 0           /* troncature RIPEMD sur H2 (O[2]) : 7 pas omis au lieu de 3 */
#endif
/* ROTL de 8 = un seul vpshufb (port 5) ; ROTR de 24 = la même chose.
 * K71_G1 = 1 : intrinsèque ; gcc garde le masque dans un registre xmm (il en reste 13 pour le hachage).
 * K71_G1 = 2 : masque lu en mémoire à chaque fois (0 registre, 1 uop de chargement sur le port 2/3). */
#if K71_G1 == 2
static const unsigned char k71_rot8[16] __attribute__((aligned(16))) =
    {3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14};
#define ROT8V(x) __extension__({ V r_; __asm__("vpshufb %1, %2, %0" : "=x"(r_) : "m"(k71_rot8), "x"(x)); r_; })
#else
#define ROT8V(x) _mm_shuffle_epi8(x, _mm_set_epi8(14, 13, 12, 15, 10, 9, 8, 11, 6, 5, 4, 7, 2, 1, 0, 3))
#endif
#define ROTR(x, n) OR(_mm_srli_epi32(x, n), _mm_slli_epi32(x, 32 - (n)))
#define ROTL(x, n) OR(_mm_slli_epi32(x, n), _mm_srli_epi32(x, 32 - (n)))
#define SET1(c) _mm_set1_epi32((int)(c))

static const uint32_t SHA_K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};

#if K71_HV >= 12 && !defined(__AVX__)
#undef K71_HV
#define K71_HV 11          /* l'asm utilise le codage VEX (AVX) : sans -mavx on garde le C */
#endif
#if K71_HV >= 12
/*
 * v11 : les 64 tours de SHA-256 écrits à la main, en BOUCLE de 8 tours (8 itérations) au lieu
 * d'un déroulage complet. Raison : sur Ivy Bridge le hachage déroulé (~27 Ko par lot de 4 clés)
 * ne tient pas dans le cache de micro-opérations (~4 Ko de ce code) et passe entièrement par le
 * décodeur classique (16 octets/cycle). Le corps de boucle (~1,4 Ko) y tient : 7 itérations sur 8
 * sont servies par le cache d'uops (4 uops/cycle). 34 opérations par tour (maj à 3 ops, K+W
 * précalculé par le C), 2 uops de boucle par 8 tours. Code généré par gen_sha.py.
 * Convention : rdi = KW[64] (K[i]+W[i], 4 voies), rsi = H[8] (sortie, IV ajouté).
 * Tous les xmm sont écrasés (ils sont tous « caller-saved » en System V).
 */
__asm__(
    "	.text\n"
    "	.p2align 6\n"
    "	.globl k71_sha_rounds\n"
    "	.hidden k71_sha_rounds\n"
    "	.type k71_sha_rounds,@function\n"
    "k71_sha_rounds:\n"
    "	vmovdqa .Lk71iv+0(%rip), %xmm0\n"
    "	vmovdqa .Lk71iv+16(%rip), %xmm1\n"
    "	vmovdqa .Lk71iv+32(%rip), %xmm2\n"
    "	vmovdqa .Lk71iv+48(%rip), %xmm3\n"
    "	vmovdqa .Lk71iv+64(%rip), %xmm4\n"
    "	vmovdqa .Lk71iv+80(%rip), %xmm5\n"
    "	vmovdqa .Lk71iv+96(%rip), %xmm6\n"
    "	vmovdqa .Lk71iv+112(%rip), %xmm7\n"
    "	vmovdqa .Lk71iv+128(%rip), %xmm8\n"
    "	lea 1024(%rdi), %rax\n"
    "	.p2align 5\n"
    ".Lk71loop:\n"
    "	vpsrld $6, %xmm4, %xmm10\n"
    "	vpslld $26, %xmm4, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $11, %xmm4, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $21, %xmm4, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $25, %xmm4, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $7, %xmm4, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm6, %xmm5, %xmm11\n"
    "	vpand %xmm4, %xmm11, %xmm11\n"
    "	vpxor %xmm6, %xmm11, %xmm11\n"
    "	vpaddd %xmm11, %xmm7, %xmm7\n"
    "	vpaddd %xmm10, %xmm7, %xmm7\n"
    "	vpaddd 0(%rdi), %xmm7, %xmm7\n"
    "	vpaddd %xmm7, %xmm3, %xmm3\n"
    "	vpsrld $2, %xmm0, %xmm10\n"
    "	vpslld $30, %xmm0, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $13, %xmm0, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $19, %xmm0, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $22, %xmm0, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $10, %xmm0, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm1, %xmm0, %xmm9\n"
    "	vpand %xmm9, %xmm8, %xmm8\n"
    "	vpxor %xmm1, %xmm8, %xmm8\n"
    "	vpaddd %xmm8, %xmm10, %xmm10\n"
    "	vpaddd %xmm10, %xmm7, %xmm7\n"
    "	vpsrld $6, %xmm3, %xmm10\n"
    "	vpslld $26, %xmm3, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $11, %xmm3, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $21, %xmm3, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $25, %xmm3, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $7, %xmm3, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm5, %xmm4, %xmm11\n"
    "	vpand %xmm3, %xmm11, %xmm11\n"
    "	vpxor %xmm5, %xmm11, %xmm11\n"
    "	vpaddd %xmm11, %xmm6, %xmm6\n"
    "	vpaddd %xmm10, %xmm6, %xmm6\n"
    "	vpaddd 16(%rdi), %xmm6, %xmm6\n"
    "	vpaddd %xmm6, %xmm2, %xmm2\n"
    "	vpsrld $2, %xmm7, %xmm10\n"
    "	vpslld $30, %xmm7, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $13, %xmm7, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $19, %xmm7, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $22, %xmm7, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $10, %xmm7, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm0, %xmm7, %xmm8\n"
    "	vpand %xmm8, %xmm9, %xmm9\n"
    "	vpxor %xmm0, %xmm9, %xmm9\n"
    "	vpaddd %xmm9, %xmm10, %xmm10\n"
    "	vpaddd %xmm10, %xmm6, %xmm6\n"
    "	vpsrld $6, %xmm2, %xmm10\n"
    "	vpslld $26, %xmm2, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $11, %xmm2, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $21, %xmm2, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $25, %xmm2, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $7, %xmm2, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm4, %xmm3, %xmm11\n"
    "	vpand %xmm2, %xmm11, %xmm11\n"
    "	vpxor %xmm4, %xmm11, %xmm11\n"
    "	vpaddd %xmm11, %xmm5, %xmm5\n"
    "	vpaddd %xmm10, %xmm5, %xmm5\n"
    "	vpaddd 32(%rdi), %xmm5, %xmm5\n"
    "	vpaddd %xmm5, %xmm1, %xmm1\n"
    "	vpsrld $2, %xmm6, %xmm10\n"
    "	vpslld $30, %xmm6, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $13, %xmm6, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $19, %xmm6, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $22, %xmm6, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $10, %xmm6, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm7, %xmm6, %xmm9\n"
    "	vpand %xmm9, %xmm8, %xmm8\n"
    "	vpxor %xmm7, %xmm8, %xmm8\n"
    "	vpaddd %xmm8, %xmm10, %xmm10\n"
    "	vpaddd %xmm10, %xmm5, %xmm5\n"
    "	vpsrld $6, %xmm1, %xmm10\n"
    "	vpslld $26, %xmm1, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $11, %xmm1, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $21, %xmm1, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $25, %xmm1, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $7, %xmm1, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm3, %xmm2, %xmm11\n"
    "	vpand %xmm1, %xmm11, %xmm11\n"
    "	vpxor %xmm3, %xmm11, %xmm11\n"
    "	vpaddd %xmm11, %xmm4, %xmm4\n"
    "	vpaddd %xmm10, %xmm4, %xmm4\n"
    "	vpaddd 48(%rdi), %xmm4, %xmm4\n"
    "	vpaddd %xmm4, %xmm0, %xmm0\n"
    "	vpsrld $2, %xmm5, %xmm10\n"
    "	vpslld $30, %xmm5, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $13, %xmm5, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $19, %xmm5, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $22, %xmm5, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $10, %xmm5, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm6, %xmm5, %xmm8\n"
    "	vpand %xmm8, %xmm9, %xmm9\n"
    "	vpxor %xmm6, %xmm9, %xmm9\n"
    "	vpaddd %xmm9, %xmm10, %xmm10\n"
    "	vpaddd %xmm10, %xmm4, %xmm4\n"
    "	vpsrld $6, %xmm0, %xmm10\n"
    "	vpslld $26, %xmm0, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $11, %xmm0, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $21, %xmm0, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $25, %xmm0, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $7, %xmm0, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm2, %xmm1, %xmm11\n"
    "	vpand %xmm0, %xmm11, %xmm11\n"
    "	vpxor %xmm2, %xmm11, %xmm11\n"
    "	vpaddd %xmm11, %xmm3, %xmm3\n"
    "	vpaddd %xmm10, %xmm3, %xmm3\n"
    "	vpaddd 64(%rdi), %xmm3, %xmm3\n"
    "	vpaddd %xmm3, %xmm7, %xmm7\n"
    "	vpsrld $2, %xmm4, %xmm10\n"
    "	vpslld $30, %xmm4, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $13, %xmm4, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $19, %xmm4, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $22, %xmm4, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $10, %xmm4, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm5, %xmm4, %xmm9\n"
    "	vpand %xmm9, %xmm8, %xmm8\n"
    "	vpxor %xmm5, %xmm8, %xmm8\n"
    "	vpaddd %xmm8, %xmm10, %xmm10\n"
    "	vpaddd %xmm10, %xmm3, %xmm3\n"
    "	vpsrld $6, %xmm7, %xmm10\n"
    "	vpslld $26, %xmm7, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $11, %xmm7, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $21, %xmm7, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $25, %xmm7, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $7, %xmm7, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm1, %xmm0, %xmm11\n"
    "	vpand %xmm7, %xmm11, %xmm11\n"
    "	vpxor %xmm1, %xmm11, %xmm11\n"
    "	vpaddd %xmm11, %xmm2, %xmm2\n"
    "	vpaddd %xmm10, %xmm2, %xmm2\n"
    "	vpaddd 80(%rdi), %xmm2, %xmm2\n"
    "	vpaddd %xmm2, %xmm6, %xmm6\n"
    "	vpsrld $2, %xmm3, %xmm10\n"
    "	vpslld $30, %xmm3, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $13, %xmm3, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $19, %xmm3, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $22, %xmm3, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $10, %xmm3, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm4, %xmm3, %xmm8\n"
    "	vpand %xmm8, %xmm9, %xmm9\n"
    "	vpxor %xmm4, %xmm9, %xmm9\n"
    "	vpaddd %xmm9, %xmm10, %xmm10\n"
    "	vpaddd %xmm10, %xmm2, %xmm2\n"
    "	vpsrld $6, %xmm6, %xmm10\n"
    "	vpslld $26, %xmm6, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $11, %xmm6, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $21, %xmm6, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $25, %xmm6, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $7, %xmm6, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm0, %xmm7, %xmm11\n"
    "	vpand %xmm6, %xmm11, %xmm11\n"
    "	vpxor %xmm0, %xmm11, %xmm11\n"
    "	vpaddd %xmm11, %xmm1, %xmm1\n"
    "	vpaddd %xmm10, %xmm1, %xmm1\n"
    "	vpaddd 96(%rdi), %xmm1, %xmm1\n"
    "	vpaddd %xmm1, %xmm5, %xmm5\n"
    "	vpsrld $2, %xmm2, %xmm10\n"
    "	vpslld $30, %xmm2, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $13, %xmm2, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $19, %xmm2, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $22, %xmm2, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $10, %xmm2, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm3, %xmm2, %xmm9\n"
    "	vpand %xmm9, %xmm8, %xmm8\n"
    "	vpxor %xmm3, %xmm8, %xmm8\n"
    "	vpaddd %xmm8, %xmm10, %xmm10\n"
    "	vpaddd %xmm10, %xmm1, %xmm1\n"
    "	vpsrld $6, %xmm5, %xmm10\n"
    "	vpslld $26, %xmm5, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $11, %xmm5, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $21, %xmm5, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $25, %xmm5, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $7, %xmm5, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm7, %xmm6, %xmm11\n"
    "	vpand %xmm5, %xmm11, %xmm11\n"
    "	vpxor %xmm7, %xmm11, %xmm11\n"
    "	vpaddd %xmm11, %xmm0, %xmm0\n"
    "	vpaddd %xmm10, %xmm0, %xmm0\n"
    "	vpaddd 112(%rdi), %xmm0, %xmm0\n"
    "	vpaddd %xmm0, %xmm4, %xmm4\n"
    "	vpsrld $2, %xmm1, %xmm10\n"
    "	vpslld $30, %xmm1, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $13, %xmm1, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $19, %xmm1, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpsrld $22, %xmm1, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpslld $10, %xmm1, %xmm11\n"
    "	vpxor %xmm11, %xmm10, %xmm10\n"
    "	vpxor %xmm2, %xmm1, %xmm8\n"
    "	vpand %xmm8, %xmm9, %xmm9\n"
    "	vpxor %xmm2, %xmm9, %xmm9\n"
    "	vpaddd %xmm9, %xmm10, %xmm10\n"
    "	vpaddd %xmm10, %xmm0, %xmm0\n"
    "	add $128, %rdi\n"
    "	cmp %rax, %rdi\n"
    "	jne .Lk71loop\n"
    "	vpaddd .Lk71iv+0(%rip), %xmm0, %xmm0\n"
    "	vmovdqa %xmm0, 0(%rsi)\n"
    "	vpaddd .Lk71iv+16(%rip), %xmm1, %xmm1\n"
    "	vmovdqa %xmm1, 16(%rsi)\n"
    "	vpaddd .Lk71iv+32(%rip), %xmm2, %xmm2\n"
    "	vmovdqa %xmm2, 32(%rsi)\n"
    "	vpaddd .Lk71iv+48(%rip), %xmm3, %xmm3\n"
    "	vmovdqa %xmm3, 48(%rsi)\n"
    "	vpaddd .Lk71iv+64(%rip), %xmm4, %xmm4\n"
    "	vmovdqa %xmm4, 64(%rsi)\n"
    "	vpaddd .Lk71iv+80(%rip), %xmm5, %xmm5\n"
    "	vmovdqa %xmm5, 80(%rsi)\n"
    "	vpaddd .Lk71iv+96(%rip), %xmm6, %xmm6\n"
    "	vmovdqa %xmm6, 96(%rsi)\n"
    "	vpaddd .Lk71iv+112(%rip), %xmm7, %xmm7\n"
    "	vmovdqa %xmm7, 112(%rsi)\n"
    "	ret\n"
    "	.size k71_sha_rounds, .-k71_sha_rounds\n"
    "	.section .rodata\n"
    "	.p2align 4\n"
    ".Lk71iv:\n"
    "	.long 0x6a09e667,0x6a09e667,0x6a09e667,0x6a09e667\n"
    "	.long 0xbb67ae85,0xbb67ae85,0xbb67ae85,0xbb67ae85\n"
    "	.long 0x3c6ef372,0x3c6ef372,0x3c6ef372,0x3c6ef372\n"
    "	.long 0xa54ff53a,0xa54ff53a,0xa54ff53a,0xa54ff53a\n"
    "	.long 0x510e527f,0x510e527f,0x510e527f,0x510e527f\n"
    "	.long 0x9b05688c,0x9b05688c,0x9b05688c,0x9b05688c\n"
    "	.long 0x1f83d9ab,0x1f83d9ab,0x1f83d9ab,0x1f83d9ab\n"
    "	.long 0x5be0cd19,0x5be0cd19,0x5be0cd19,0x5be0cd19\n"
    "	.long 0x87095df7,0x87095df7,0x87095df7,0x87095df7\n"
    "	.text\n"
);
void k71_sha_rounds(const V *kw, V *h);
#endif

/* un seul bloc de 64 octets ; W[16] déjà rempli ; sortie : 8 mots d'état */
static inline void sha256_4(V W[64], V H[8]) {
    /* v7 : expansion déroulée ; W[9..15] étant constants (entrée de 33 octets), gcc replie
     * les termes s0/s1 qui en dépendent (W[16..30] surtout) au lieu de les calculer */
#pragma GCC unroll 48
    for (int i = 16; i < 64; i++) {
        V s0 = XOR(XOR(ROTR(W[i - 15], 7), ROTR(W[i - 15], 18)), _mm_srli_epi32(W[i - 15], 3));
        V s1 = XOR(XOR(ROTR(W[i - 2], 17), ROTR(W[i - 2], 19)), _mm_srli_epi32(W[i - 2], 10));
        W[i] = ADD(ADD(W[i - 16], s0), ADD(W[i - 7], s1));
    }
#if K71_HV >= 12
    V KW[64];
#pragma GCC unroll 64
    for (int i = 0; i < 64; i++) KW[i] = ADD(W[i], SET1(SHA_K[i]));
    k71_sha_rounds(KW, H);
    return;
#endif
    V a = SET1(0x6a09e667), b = SET1(0xbb67ae85), c = SET1(0x3c6ef372), d = SET1(0xa54ff53a);
    V e = SET1(0x510e527f), f = SET1(0x9b05688c), g = SET1(0x1f83d9ab), h = SET1(0x5be0cd19);
#if K71_HV >= 11
    V bc = SET1(0xbb67ae85 ^ 0x3c6ef372);
#endif
#pragma GCC unroll 64
    for (int i = 0; i < 64; i++) {
#if K71_G1
        /* Sigma1(x) = R6(x) ^ R19( R6(x) ^ R24(x) ) : R19(R6 x) = R25 x, R19(R24 x) = R11 x.
         * 4 décalages (port 0) + 1 vpshufb (port 5) au lieu de 6 décalages. */
        V r6 = ROTR(e, 6);
        V S1 = XOR(r6, ROTR(XOR(r6, ROT8V(e)), 19));
#else
        V S1 = XOR(XOR(ROTR(e, 6), ROTR(e, 11)), ROTR(e, 25));
#endif
        V ch = XOR(AND(e, f), _mm_andnot_si128(e, g));
#if K71_TR == 1
        V p_ = ADD(h, ADD(SET1(SHA_K[i]), W[i]));
        __asm__("" : "+x"(p_));
        V q_ = ADD(ch, p_);
        __asm__("" : "+x"(q_));
        V t1 = ADD(S1, q_);
#elif K71_TR == 3
        V p_ = ADD(h, ADD(SET1(SHA_K[i]), W[i]));   /* 1 seule barriere */
        __asm__("" : "+x"(p_));
        V t1 = ADD(ADD(S1, ch), p_);
#elif K71_TR == 5
        V t1 = ADD(ADD(S1, ch), ADD(h, ADD(SET1(SHA_K[i]), W[i])));   /* sans barriere */
#elif K71_TR == 6
        V p_ = ADD(ADD(h, SET1(SHA_K[i])), W[i]);
        __asm__("" : "+x"(p_));
        V t1 = ADD(ADD(S1, ch), p_);
#elif K71_TR == 7
        V p_ = ADD(h, SET1(SHA_K[i]));
        __asm__("" : "+x"(p_));
        V t1 = ADD(ADD(S1, ch), ADD(p_, W[i]));
#elif K71_TR == 4
        V p_ = ADD(h, ADD(SET1(SHA_K[i]), W[i]));
        __asm__("" : "+x"(p_));
        V sc_ = ADD(S1, ch);
        __asm__("" : "+x"(sc_));
        V t1 = ADD(sc_, p_);
#else
        V t1 = ADD(ADD(ADD(h, S1), ADD(ch, SET1(SHA_K[i]))), W[i]);
#endif
        V S0 = XOR(XOR(ROTR(a, 2), ROTR(a, 13)), ROTR(a, 22));
#if K71_HV >= 11
        /* maj(a,b,c) = ((a^b) & (b^c)) ^ b ; b^c est le a^b du tour précédent : 3 ops au lieu de 4 */
        V ab = XOR(a, b);
        V mj = XOR(AND(ab, bc), b);
        bc = ab;
#else
        V mj = OR(AND(a, b), AND(c, OR(a, b)));
#endif
        V t2 = ADD(S0, mj);
        h = g; g = f; f = e; e = ADD(d, t1); d = c; c = b; b = a; a = ADD(t1, t2);
    }
    H[0] = ADD(a, SET1(0x6a09e667)); H[1] = ADD(b, SET1(0xbb67ae85));
    H[2] = ADD(c, SET1(0x3c6ef372)); H[3] = ADD(d, SET1(0xa54ff53a));
    H[4] = ADD(e, SET1(0x510e527f)); H[5] = ADD(f, SET1(0x9b05688c));
    H[6] = ADD(g, SET1(0x1f83d9ab)); H[7] = ADD(h, SET1(0x5be0cd19));
}

/* ===================== RIPEMD-160 4 voies (SSE) ===================== */

static const uint8_t RL[80] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15, 7,4,13,1,10,6,15,3,12,0,9,5,2,14,11,8,
    3,10,14,4,9,15,8,1,2,7,0,6,13,11,5,12, 1,9,11,10,0,8,12,4,13,3,7,15,14,5,6,2,
    4,0,5,9,7,12,2,10,14,1,3,8,11,6,15,13};
static const uint8_t RR[80] = {
    5,14,7,0,9,2,11,4,13,6,15,8,1,10,3,12, 6,11,3,7,0,13,5,10,14,15,8,12,4,9,1,2,
    15,5,1,3,7,14,6,9,11,8,12,2,10,0,4,13, 8,6,4,1,3,11,15,0,5,12,2,13,9,7,10,14,
    12,15,10,4,1,5,8,7,6,2,13,14,0,3,9,11};
static const uint8_t SL[80] = {
    11,14,15,12,5,8,7,9,11,13,14,15,6,7,9,8, 7,6,8,13,11,9,7,15,7,12,15,9,11,7,13,12,
    11,13,6,7,14,9,13,15,14,8,13,6,5,12,7,5, 11,12,14,15,14,15,9,8,9,14,5,6,8,6,5,12,
    9,15,5,11,6,8,13,12,5,12,13,14,11,8,5,6};
static const uint8_t SR[80] = {
    8,9,9,11,13,15,15,5,7,7,8,11,14,14,12,6, 9,13,15,7,12,8,9,11,7,7,12,7,6,15,13,11,
    9,7,15,11,8,6,6,14,12,13,5,14,13,13,7,5, 15,5,8,11,14,14,6,14,6,9,12,9,12,5,15,8,
    8,5,12,9,12,5,14,6,8,13,6,5,15,13,11,11};
static const uint32_t KL[5] = {0, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xA953FD4E};
static const uint32_t KR[5] = {0x50A28BE6, 0x5C4DD124, 0x6D703EF3, 0x7A6D76E9, 0};

static inline V rf(int k, V x, V y, V z) {
    switch (k) {
    case 0: return XOR(XOR(x, y), z);
    case 1: return OR(AND(x, y), _mm_andnot_si128(x, z));
    case 2: return XOR(OR(x, XOR(y, SET1(0xFFFFFFFF))), z);
    case 3: return OR(AND(x, z), _mm_andnot_si128(z, y));
    default: return XOR(x, OR(y, XOR(z, SET1(0xFFFFFFFF))));
    }
}

#if K71_HV >= 11
/* a + f(x,y,z) + m + K. Pour f2 et f4, f = NON g avec g à 2 opérations (NON v = -v - 1) :
 * a + f + m + K = a + m + (K - 1) - g, soit 1 opération de moins par pas (63 pas sur 157). */
static inline __attribute__((always_inline)) V rstep(int k, V a, V x, V y, V z, V m, uint32_t K) {
    switch (k) {
    case 2: return _mm_sub_epi32(ADD(ADD(a, m), SET1(K - 1)), XOR(_mm_andnot_si128(x, y), z));
    case 4: return _mm_sub_epi32(ADD(ADD(a, m), SET1(K - 1)), XOR(x, _mm_andnot_si128(y, z)));
#if K71_TF
    case 0: { V yz_ = XOR(y, z); __asm__("" : "+x"(yz_));
              return ADD(ADD(a, XOR(x, yz_)), K ? ADD(m, SET1(K)) : m); }
#if K71_TF >= 2
    /* f4 = (x&z)|(y&~z) : (y&~z) ne depend pas de x -> 2 cycles depuis x au lieu de 3 */
    case 3: { V yz_ = _mm_andnot_si128(z, y); __asm__("" : "+x"(yz_));
              return ADD(ADD(a, OR(AND(x, z), yz_)), ADD(m, SET1(K))); }
#endif
#else
    case 0: return ADD(ADD(a, XOR(XOR(x, y), z)), K ? ADD(m, SET1(K)) : m);
#endif
    case 1: return ADD(ADD(a, XOR(z, AND(x, XOR(y, z)))), ADD(m, SET1(K)));   /* (x&y)|(~x&z) */
    default: return ADD(ADD(a, XOR(y, AND(z, XOR(x, y)))), ADD(m, SET1(K)));  /* (x&z)|(y&~z) */
    }
}
/* rotation de 8 = permutation d'octets (pshufb, port 1 ou 5) au lieu de 2 décalages port 0 + 1 ou */
#define ROTLS(x, n) ((n) == 8 ? _mm_shuffle_epi8(x, _mm_set_epi8(14, 13, 12, 15, 10, 9, 8, 11, 6, 5, 4, 7, 2, 1, 0, 3)) : ROTL(x, n))
#endif

/* un seul bloc ; X[16] = message en mots petit-boutistes ; sortie : 5 mots
 * v7 : full = 0 ne calcule que O[0] = h1 + cl + dr. Après les 80 pas, cl (gauche) vaut la
 * sortie du pas 78 et dr (droite) vaut ROTL(sortie du pas 77, 10) : le pas gauche 79 et les
 * pas droits 78 et 79 n'influencent pas O[0] ; on s'arrête donc avant eux. */
static inline __attribute__((always_inline)) void ripemd160_4x(const V X[16], V O[5], const int full) {
    const V h0 = SET1(0x67452301), h1 = SET1(0xEFCDAB89), h2 = SET1(0x98BADCFE),
            h3 = SET1(0x10325476), h4 = SET1(0xC3D2E1F0);
    V al = h0, bl = h1, cl = h2, dl = h3, el = h4;
    V ar = h0, br = h1, cr = h2, dr = h3, er = h4, t;
#pragma GCC unroll 80
    for (int j = 0; j < 80; j++) {
        int k = j >> 4;
#if K71_HV >= 11
        if (full || j < (K71_H2 ? 77 : 79)) {      /* pas gauche j */
            t = rstep(k, al, bl, cl, dl, X[RL[j]], KL[k]);
            t = ADD(ROTLS(t, SL[j]), el);
            al = el; el = dl; dl = ROTL(cl, 10); cl = bl; bl = t;
        }
        if (full || j < (K71_H2 ? 76 : 78)) {      /* pas droit j */
            t = rstep(4 - k, ar, br, cr, dr, X[RR[j]], KR[k]);
            t = ADD(ROTLS(t, SR[j]), er);
            ar = er; er = dr; dr = ROTL(cr, 10); cr = br; br = t;
        }
#else
        if (full || j < (K71_H2 ? 77 : 79)) {      /* pas gauche j */
            t = ADD(ADD(al, rf(k, bl, cl, dl)), ADD(X[RL[j]], SET1(KL[k])));
            t = ADD(ROTL(t, SL[j]), el);
            al = el; el = dl; dl = ROTL(cl, 10); cl = bl; bl = t;
        }
        if (full || j < (K71_H2 ? 76 : 78)) {      /* pas droit j */
            t = ADD(ADD(ar, rf(4 - k, br, cr, dr)), ADD(X[RR[j]], SET1(KR[k])));
            t = ADD(ROTL(t, SR[j]), er);
            ar = er; er = dr; dr = ROTL(cr, 10); cr = br; br = t;
        }
#endif
    }
    if (!full) {                   /* bl = sortie gauche 78, br = sortie droite 77 */
#if K71_H2
        /* H2 = h3 + ROTL10(T^L 76) + ROTL10(T^R 75) : bl = sortie gauche 76, br = sortie droite 75 */
        O[0] = ADD(ADD(h3, ROTL(bl, 10)), ROTL(br, 10));
#else
        O[0] = ADD(ADD(h1, bl), ROTL(br, 10));
#endif
        return;
    }
    O[0] = ADD(ADD(h1, cl), dr);
    O[1] = ADD(ADD(h2, dl), er);
    O[2] = ADD(ADD(h3, el), ar);
    O[3] = ADD(ADD(h4, al), br);
    O[4] = ADD(ADD(h0, bl), cr);
}

/* hash160 de 4 clés publiques compressées (x, parité de y) ; out[lane][5]
 * full = 0 : seul O[0] est calculé (filtre de la boucle chaude) */
static inline __attribute__((always_inline)) void hash160_4x(const uint64_t *x[4], const int par[4], V O[5], const int full) {
    V W[64];
    uint32_t w[4][9];
    for (int l = 0; l < 4; l++) {
        const uint64_t *q = x[l];
        uint32_t xw[8] = {(uint32_t)(q[3] >> 32), (uint32_t)q[3], (uint32_t)(q[2] >> 32), (uint32_t)q[2],
                          (uint32_t)(q[1] >> 32), (uint32_t)q[1], (uint32_t)(q[0] >> 32), (uint32_t)q[0]};
        /* octets : préfixe 02/03 puis x gros-boutiste, décalés d'un octet */
        w[l][0] = ((uint32_t)(2 + par[l]) << 24) | (xw[0] >> 8);
        for (int j = 1; j < 8; j++) w[l][j] = (xw[j - 1] << 24) | (xw[j] >> 8);
        w[l][8] = (xw[7] << 24) | 0x800000;
    }
    for (int j = 0; j < 9; j++) W[j] = _mm_set_epi32((int)w[3][j], (int)w[2][j], (int)w[1][j], (int)w[0][j]);
    for (int j = 9; j < 15; j++) W[j] = _mm_setzero_si128();
    W[15] = SET1(33 * 8);
    V H[8], X[16];
    sha256_4(W, H);
    /* condensé SHA (gros-boutiste) → mots petit-boutistes pour RIPEMD : inversion d'octets */
    const V bs = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    for (int j = 0; j < 8; j++) X[j] = _mm_shuffle_epi8(H[j], bs);
    X[8] = SET1(0x80);
    for (int j = 9; j < 14; j++) X[j] = _mm_setzero_si128();
    X[14] = SET1(256);
    X[15] = _mm_setzero_si128();
    ripemd160_4x(X, O, full);
}
static void hash160_4(const uint64_t *x[4], const int par[4], V O[5]) { hash160_4x(x, par, O, 1); }
typedef u128 pkey_t;
#include "fz_shared.h"
extern fe GX[M + 1], GY[M + 1];

#ifdef FZ_COURBE
/* phase 1 : itérations i et i+1 de la boucle principale (copie exacte du corps FE_ILP de sc_block) ;
 * les clés 1+2i .. 4+2i vont dans les groupes (clé k -> grp[k/4].x[k%4]) */
void fz_cA(fz_scanner_t *sc, int i0) {
    fe *cx = &sc->cx, *cy = &sc->cy, t;
#pragma GCC unroll 2
    for (int u = 0; u < 2; u++) {
        int i = i0 + u;
        fe sp, sm, xp, xm, up, um;
        fe_add(t, *cx, GX[i]);
        fe_sub(up, GY[i], *cy);
        fe_add(um, GY[i], *cy);
        fe_mul2(sp, up, sc->inv[i], sm, um, sc->inv[i]);
        fe_sqr2(xp, sp, xm, sm);
        fe_sub(xp, xp, t);
        fe_sub(xm, xm, t);
        fe_sub(up, *cx, xp);
        fe_sub(um, xm, *cx);
        fe_mul2(up, sp, up, um, sm, um);
        fe_sub(up, up, *cy);
        fe_sub(um, um, *cy);
        int kp = 1 + 2 * i, km = 2 + 2 * i;
        CP4(sc->grp[kp >> 2].x[kp & 3], xp); sc->grp[kp >> 2].par[kp & 3] = up[0] & 1;
        CP4(sc->grp[km >> 2].x[km & 3], xm); sc->grp[km >> 2].par[km & 3] = um[0] & 1;
    }
}
/* phase 2 : pas k de la passe arrière de l'inversion par lot, les deux chaînes */
void fz_cB(fz_scanner_t *sc, int k) {
    const int H = (M + 1) / 2;
    int i1 = H - 1 - k, i2 = M - k;
    fe_mul2(sc->inv[i1], sc->iv1, sc->acc[i1], sc->iv1, sc->iv1, sc->dx[i1]);
    fe_mul2(sc->inv[i2], sc->iv2, sc->acc[i2], sc->iv2, sc->iv2, sc->dx[i2]);
}
/* v16 : FZ_F pas de la passe avant de l'inversion (les deux chaînes [0,H[ et [H,2H[), à partir de i0 ;
 * copie exacte du corps de fz_inv_avant, accumulateurs gardés dans sc->fa1 / sc->fa2 */
#ifndef FZ_F
#define FZ_F 3
#endif
void fz_cF(fz_scanner_t *sc, int i0) {
    const int H = (M + 1) / 2;
    fe *cx = &sc->cx;
#pragma GCC unroll 8
    for (int u = 0; u < FZ_F; u++) {
        int i = i0 + u;
        fe_sub(sc->dx[i], GX[i], *cx);
        fe_sub(sc->dx[H + i], GX[H + i], *cx);
        CP4(sc->acc[i], sc->fa1);
        CP4(sc->acc[H + i], sc->fa2);
        fe_mul2(sc->fa1, sc->fa1, sc->dx[i], sc->fa2, sc->fa2, sc->dx[H + i]);
    }
}
/* v16 : deux pas consécutifs (k, k+1) de la passe arrière */
void fz_cB2(fz_scanner_t *sc, int k) {
    const int H = (M + 1) / 2;
#pragma GCC unroll 2
    for (int u = 0; u < 2; u++) {
        int i1 = H - 1 - (k + u), i2 = M - (k + u);
        fe_mul2(sc->inv[i1], sc->iv1, sc->acc[i1], sc->iv1, sc->iv1, sc->dx[i1]);
        fe_mul2(sc->inv[i2], sc->iv2, sc->acc[i2], sc->iv2, sc->iv2, sc->dx[i2]);
    }
}
#endif

#ifdef FZ_HASH
/* le groupe arrive dans r15 (aucun autre registre entier n'est utilisé) */
__attribute__((optimize("no-tree-loop-distribute-patterns"))) void fz_hA(void) {
    register fz_grp *g __asm__("r15");
    __asm__ volatile("" : "=r"(g));
    V W[64];
    uint32_t w[4][9];
    for (int l = 0; l < 4; l++) {
        const uint64_t *q = g->x[l];
        uint32_t xw[8] = {(uint32_t)(q[3] >> 32), (uint32_t)q[3], (uint32_t)(q[2] >> 32), (uint32_t)q[2],
                          (uint32_t)(q[1] >> 32), (uint32_t)q[1], (uint32_t)(q[0] >> 32), (uint32_t)q[0]};
        w[l][0] = ((uint32_t)(2 + g->par[l]) << 24) | (xw[0] >> 8);
        for (int j = 1; j < 8; j++) w[l][j] = (xw[j - 1] << 24) | (xw[j] >> 8);
        w[l][8] = (xw[7] << 24) | 0x800000;
    }
    for (int j = 0; j < 9; j++) W[j] = _mm_set_epi32((int)w[3][j], (int)w[2][j], (int)w[1][j], (int)w[0][j]);
    for (int j = 9; j < 15; j++) W[j] = _mm_setzero_si128();
    W[15] = SET1(33 * 8);
    V H[8];
    sha256_4(W, H);
    for (int j = 0; j < 8; j++) g->H[j] = H[j];
}
__attribute__((optimize("no-tree-loop-distribute-patterns"))) void fz_hB(void) {
    register fz_grp *g __asm__("r15");
    __asm__ volatile("" : "=r"(g));
    V X[16], O[5];
    const V bs = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    for (int j = 0; j < 8; j++) X[j] = _mm_shuffle_epi8(g->H[j], bs);
    X[8] = SET1(0x80);
    for (int j = 9; j < 14; j++) X[j] = _mm_setzero_si128();
    X[14] = SET1(256);
    X[15] = _mm_setzero_si128();
    ripemd160_4x(X, O, 0);
    g->O0 = O[0];
}
#endif
