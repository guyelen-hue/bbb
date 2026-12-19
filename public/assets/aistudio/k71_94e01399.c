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
#ifndef K71_FZ
#define K71_FZ 0          /* v15 : 1 = calcul coupé en 2 phases entrelacées (fz_kern.S requis) */
#endif
#ifndef K71_FZF
#define K71_FZF 0         /* v16 (avec K71_FZ=1) : F pas de passe avant par groupe RIPEMD ; 0 = v15 exacte.
                           * Doit valoir le FZ_F avec lequel fz_kern.S a été généré. */
#endif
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
        V t1 = ADD(ADD(ADD(h, S1), ADD(ch, SET1(SHA_K[i]))), W[i]);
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
    case 0: return ADD(ADD(a, XOR(XOR(x, y), z)), K ? ADD(m, SET1(K)) : m);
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


/* ===================== SHA-256 scalaire (checksums, WIF) ===================== */

static void sha256(const uint8_t *m, size_t len, uint8_t out[32]) {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t blk[64];
    uint64_t bits = (uint64_t)len * 8;
    size_t i = 0, total = ((len + 9 + 63) / 64) * 64;
    for (size_t pos = 0; pos < total; pos += 64) {
        for (int j = 0; j < 64; j++, i++) {
            if (i < len) blk[j] = m[i];
            else if (i == len) blk[j] = 0x80;
            else if (i >= total - 8) blk[j] = (uint8_t)(bits >> (8 * (total - 1 - i)));
            else blk[j] = 0;
        }
        uint32_t w[64], a, b, c, d, e, f, g, hh;
        for (int j = 0; j < 16; j++) w[j] = (uint32_t)blk[4 * j] << 24 | blk[4 * j + 1] << 16 | blk[4 * j + 2] << 8 | blk[4 * j + 3];
#define R32(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
        for (int j = 16; j < 64; j++)
            w[j] = w[j - 16] + (R32(w[j - 15], 7) ^ R32(w[j - 15], 18) ^ (w[j - 15] >> 3)) + w[j - 7] +
                   (R32(w[j - 2], 17) ^ R32(w[j - 2], 19) ^ (w[j - 2] >> 10));
        a = h[0]; b = h[1]; c = h[2]; d = h[3]; e = h[4]; f = h[5]; g = h[6]; hh = h[7];
        for (int j = 0; j < 64; j++) {
            uint32_t t1 = hh + (R32(e, 6) ^ R32(e, 11) ^ R32(e, 25)) + ((e & f) ^ (~e & g)) + SHA_K[j] + w[j];
            uint32_t t2 = (R32(a, 2) ^ R32(a, 13) ^ R32(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    for (int j = 0; j < 8; j++) { out[4 * j] = h[j] >> 24; out[4 * j + 1] = h[j] >> 16; out[4 * j + 2] = h[j] >> 8; out[4 * j + 3] = h[j]; }
}

static void sha256d(const uint8_t *m, size_t len, uint8_t out[32]) {
    uint8_t t[32]; sha256(m, len, t); sha256(t, 32, out);
}

/* ===================== Base58 ===================== */

static const char B58[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

static void b58enc(const uint8_t *in, int n, char *out) {
    uint8_t buf[64] = {0}; int len = 0, z = 0;
    while (z < n && !in[z]) z++;
    for (int i = z; i < n; i++) {           /* conversion base 256 → base 58 */
        int carry = in[i];
        for (int j = 0; j < len; j++) { carry += buf[j] * 256; buf[j] = carry % 58; carry /= 58; }
        while (carry) { buf[len++] = carry % 58; carry /= 58; }
    }
    int o = 0;
    for (int i = 0; i < z; i++) out[o++] = '1';
    while (len) out[o++] = B58[buf[--len]];
    out[o] = 0;
}

/* décode une adresse P2PKH → hash160 ; 0 si OK */
static int addr_to_h160(const char *a, uint8_t h[20]) {
    uint8_t out[25] = {0};
    size_t n = strlen(a);
    if (n < 26 || n > 35) return -1;
    for (size_t i = 0; i < n; i++) {
        const char *p = strchr(B58, a[i]);
        if (!p || !a[i]) return -1;
        int carry = (int)(p - B58);
        for (int j = 24; j >= 0; j--) { carry += out[j] * 58; out[j] = carry & 0xff; carry >>= 8; }
        if (carry) return -1;
    }
    uint8_t ck[32]; sha256d(out, 21, ck);
    if (memcmp(ck, out + 21, 4) || out[0] != 0) return -1;
    memcpy(h, out + 1, 20);
    return 0;
}

/* ===================== Clés, hachage scalaire de contrôle ===================== */

typedef u128 pkey_t;               /* 128 bits suffisent pour les puzzles (≤ 2^71 ici) */

static void key_to_hex(pkey_t k, char *s) {
    char buf[40]; int n = 0;
    do { buf[n++] = "0123456789abcdef"[(int)(k & 15)]; k >>= 4; } while (k);
    *s++ = '0'; *s++ = 'x';
    while (n) *s++ = buf[--n];
    *s = 0;
}

static int parse_key(const char *s, pkey_t *v) {
    *v = 0;
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
    if (!*s) return -1;
    for (; *s; s++) {
        int c = *s | 32, d = (*s >= '0' && *s <= '9') ? *s - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : -1;
        if (d < 0 || (*v >> 124)) return -1;
        *v = (*v << 4) | (pkey_t)d;
    }
    return 0;
}

static int parse_h160hex(const char *s, uint8_t b[20]) {
    if (strlen(s) != 40) return -1;
    for (int i = 0; i < 40; i++) {
        int c = s[i] | 32, d = (s[i] >= '0' && s[i] <= '9') ? s[i] - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : -1;
        if (d < 0) return -1;
        if (i & 1) b[i / 2] |= (uint8_t)d; else b[i / 2] = (uint8_t)(d << 4);
    }
    return 0;
}

/* hash160 de k*G (clé compressée), pour contrôle indépendant de la boucle chaude */
static void key_h160(pkey_t kk, uint8_t out[20]) {
    uint64_t k[4] = {(uint64_t)kk, (uint64_t)(kk >> 64), 0, 0};
    pt P; pt_mulG(&P, k);
    const uint64_t *xp[4] = {P.x, P.x, P.x, P.x};
    int par[4] = {P.y[0] & 1, P.y[0] & 1, P.y[0] & 1, P.y[0] & 1};
    V O[5]; uint32_t o[4];
    hash160_4(xp, par, O);
    for (int w = 0; w < 5; w++) { _mm_storeu_si128((V *)o, O[w]); memcpy(out + 4 * w, &o[0], 4); }
}

static void key_wif(pkey_t k, char *out) {
    uint8_t b[38] = {0x80}, ck[32];
    for (int i = 0; i < 32; i++) b[32 - i] = i < 16 ? (uint8_t)(k >> (8 * i)) : 0;
    b[33] = 0x01;
    sha256d(b, 34, ck);
    memcpy(b + 34, ck, 4);
    b58enc(b, 38, out);
}

/* ===================== Scanner (un par thread) ===================== */

#if K71_FZ
fe GX[M + 1], GY[M + 1];
#else
static fe GX[M + 1], GY[M + 1];
#endif    /* i*G pour i = 1..M (indice i-1) ; GX[M] = STEP*G */

static void precompute(void) {
    pt g = {.inf = 0}, acc;
    memcpy(g.x, GXc, sizeof(fe)); memcpy(g.y, GYc, sizeof(fe));
    acc = g;
    for (int i = 0; i < M; i++) {
        memcpy(GX[i], acc.x, sizeof(fe)); memcpy(GY[i], acc.y, sizeof(fe));
        pt_add(&acc, &acc, &g);
    }
    uint64_t k[4] = {STEP, 0, 0, 0};
    pt s; pt_mulG(&s, k);
    memcpy(GX[M], s.x, sizeof(fe)); memcpy(GY[M], s.y, sizeof(fe));
}

/* K71_PAD : octets de bourrage entre les tableaux du lot (0 = production). Expérience : déplace les
 * adresses relatives (aliasing 4K, banques de L1) sans rien changer au calcul. */
#ifndef K71_PAD
#define K71_PAD 0
#endif
#if K71_PAD
#define PADF(n) char n[K71_PAD];
#else
#define PADF(n)
#endif
#if K71_FZ
#include "fz_shared.h"
#define scanner_t fz_scanner_t
#define SC_X(s, j) ((s).grp[(j) >> 2].x[(j) & 3])
#define SC_PAR(s, j) ((s).grp[(j) >> 2].par[(j) & 3])
#define SC_OFF(s, j) fz_off(j)
#else
#define SC_X(s, j) ((s).xs[j])
#define SC_PAR(s, j) ((s).par[j])
#define SC_OFF(s, j) ((s).off[j])
typedef struct {
    fe dx[M + 1]; PADF(p1) fe acc[M + 1]; PADF(p2) fe inv[M + 1]; PADF(p3)
    fe xs[STEP + 3];
    int par[STEP + 3];
    int64_t off[STEP + 3];
    fe cx, cy;
    pkey_t center;
    uint32_t tgt[5];
} scanner_t;
#endif

/* positionne le scanner : le prochain lot couvre [first, first + STEP[ */
static void sc_init(scanner_t *sc, pkey_t first) {
    sc->center = first + M;
    uint64_t k[4] = {(uint64_t)sc->center, (uint64_t)(sc->center >> 64), 0, 0};
    pt C; pt_mulG(&C, k);
    memcpy(sc->cx, C.x, sizeof(fe)); memcpy(sc->cy, C.y, sizeof(fe));
#if K71_FZ
    sc->inv_ok = 0;
#endif
}
#if K71_FZ
/* ===================== v15 « coupé en 2 » (K71_FZ) =====================
 * Phase 1 : boucle principale du lot n, chaque paire d'itérations (4 clés) entrelacée instruction
 *           par instruction avec message + SHA-256 des 4 clés précédentes (fz_A).
 * Phase 2 : inversion par lot du lot n+1 ; sa passe arrière (2 chaînes) entrelacée avec le RIPEMD-160
 *           (filtre O[0]) des groupes du lot n (fz_B). Puis comparaison des O[0] à la cible.
 * Chaque phase tient sous les 32 Ko du cache L1i de l'Ivy Bridge. Code fusionné : fz_kern.S
 * (genfz.py, à partir de fz_parts.c compilé avec registres réservés). Résultat identique à la prod. */
void fz_A(fz_scanner_t *sc, long i, fz_grp *g);
void fz_B(fz_scanner_t *sc, long k, fz_grp *g);
void fz_cAx(fz_scanner_t *sc, long i);
void fz_cBx(fz_scanner_t *sc, long k);
void fz_hAx(fz_grp *g);
void fz_hBx(fz_grp *g);
#if K71_FZF
void fz_F(fz_scanner_t *sc, long i0, fz_grp *g);
void fz_cFx(fz_scanner_t *sc, long i0);
void fz_B2(fz_scanner_t *sc, long k, fz_grp *g);
void fz_cB2x(fz_scanner_t *sc, long k);
#endif

/* inversion par lot, passe avant + inversion ; la passe arrière est faite par l'appelant */
static void fz_inv_avant(scanner_t *sc) {
    const int H = (M + 1) / 2;
    fe *cx = &sc->cx, iv, pr;
    fe a1 = {1, 0, 0, 0}, a2 = {1, 0, 0, 0};
    for (int i = 0; i < H; i++) {
        fe_sub(sc->dx[i], GX[i], *cx);
        fe_sub(sc->dx[H + i], GX[H + i], *cx);
        CP4(sc->acc[i], a1);
        CP4(sc->acc[H + i], a2);
        fe_mul2(a1, a1, sc->dx[i], a2, a2, sc->dx[H + i]);
    }
    for (int i = 2 * H; i <= M; i++) {
        fe_sub(sc->dx[i], GX[i], *cx);
        CP4(sc->acc[i], a2);
        fe_mul(a2, a2, sc->dx[i]);
    }
    fe_mul(pr, a1, a2);
    fe_inv(iv, pr);
    fe_mul2(sc->iv1, iv, a2, sc->iv2, iv, a1);
}
/* fin de la passe arrière, hors pas fusionnés : chaîne 2 de M-H..H (le reste) */
static void fz_inv_fin(scanner_t *sc) {
    const int H = (M + 1) / 2;
    for (int i = M - H; i >= H; i--)
        fe_mul2(sc->inv[i], sc->iv2, sc->acc[i], sc->iv2, sc->iv2, sc->dx[i]);
}
#if K71_FZF
/* v16 : passe avant par unités de K71_FZF pas, chacune entrelacée avec le RIPEMD d'un groupe du lot
 * précédent (hash != 0) ; mêmes opérations, même ordre que fz_inv_avant. Retourne les groupes consommés. */
static int fz_avant16(scanner_t *sc, int hash) {
    const int H = (M + 1) / 2, F = K71_FZF, NF = H / F;
    fe *cx = &sc->cx, iv, pr;
    const fe one = {1, 0, 0, 0};
    CP4(sc->fa1, one); CP4(sc->fa2, one);
    for (int u = 0; u < NF; u++) {
        if (hash) fz_F(sc, (long)u * F, &sc->grp[u]); else fz_cFx(sc, (long)u * F);
    }
    for (int i = NF * F; i < H; i++) {
        fe_sub(sc->dx[i], GX[i], *cx);
        fe_sub(sc->dx[H + i], GX[H + i], *cx);
        CP4(sc->acc[i], sc->fa1);
        CP4(sc->acc[H + i], sc->fa2);
        fe_mul2(sc->fa1, sc->fa1, sc->dx[i], sc->fa2, sc->fa2, sc->dx[H + i]);
    }
    fe a1, a2;
    CP4(a1, sc->fa1); CP4(a2, sc->fa2);
    for (int i = 2 * H; i <= M; i++) {
        fe_sub(sc->dx[i], GX[i], *cx);
        CP4(sc->acc[i], a2);
        fe_mul(a2, a2, sc->dx[i]);
    }
    fe_mul(pr, a1, a2);
    fe_inv(iv, pr);
    fe_mul2(sc->iv1, iv, a2, sc->iv2, iv, a1);
    return hash ? NF : 0;
}
/* v16 : passe arrière ; les groupes g0..G-1 restants sont répartis sur les H pas :
 * x unités de 2 pas (fz_B2) puis y unités de 1 pas (fz_B), 2x + y <= H, x + y = groupes restants si possible */
static void fz_arriere16(scanner_t *sc, int g) {
    const int H = (M + 1) / 2, G = FZ_NG;
    int R = G - g, x = H - R; if (K71_FZF < 2 && x > R) x = R;   /* x+y=R : pas plus de R unites de 2 pas (F=1 seul ; pour F>=2, H-R <= R toujours, condition morte) */
    if (x < 0) x = 0;
    if (x > H / 2) x = H / 2;
    int y = R - x;
    if (y > H - 2 * x) y = H - 2 * x;
    int k = 0;
    for (int u = 0; u < x; u++, k += 2) fz_B2(sc, k, &sc->grp[g++]);
    for (int u = 0; u < y; u++, k++) fz_B(sc, k, &sc->grp[g++]);
    for (; k < H; k++) fz_cBx(sc, k);
    fz_inv_fin(sc);
    for (; g < G; g++) fz_hBx(&sc->grp[g]);
}
#endif
static void fz_inv_complete(scanner_t *sc) {
    const int H = (M + 1) / 2;
#if K71_FZF
    fz_avant16(sc, 0);
#else
    fz_inv_avant(sc);
#endif
    for (int k = 0; k < H; k++) fz_cBx(sc, k);
    fz_inv_fin(sc);
    sc->inv_ok = 1;
}
static inline int64_t fz_off(int j) { return j == 0 || j >= STEP ? 0 : (j & 1) ? (j + 1) / 2 : -(int64_t)(j / 2); }

static int sc_block(scanner_t *sc, pkey_t *found) {
    const int H = (M + 1) / 2, G = FZ_NG;
    fe *cx = &sc->cx, *cy = &sc->cy;
    int hit = 0;
    if (!sc->inv_ok) fz_inv_complete(sc);
    /* phase 1 */
    CP4(sc->grp[0].x[0], *cx); sc->grp[0].par[0] = (*cy)[0] & 1;
    fz_cAx(sc, 0);
    for (int g = 1; g < M / 2; g++) fz_A(sc, 2 * g, &sc->grp[g - 1]);
    for (int j = STEP; j < 4 * G; j++) { CP4(sc->grp[j >> 2].x[j & 3], sc->grp[0].x[0]); sc->grp[j >> 2].par[j & 3] = sc->grp[0].par[0]; }
    for (int g = M / 2 - 1; g < G; g++) fz_hAx(&sc->grp[g]);
    /* centre suivant : C + STEP*G (inv[M] du lot courant) */
    pkey_t c0 = sc->center;
    {
        fe s, nx, u;
        fe_sub(u, GY[M], *cy); fe_mul(s, u, sc->inv[M]);
        fe_sqr(nx, s); fe_sub(nx, nx, *cx); fe_sub(nx, nx, GX[M]);
        fe_sub(u, *cx, nx); fe_mul(u, s, u); fe_sub(*cy, u, *cy);
        memcpy(*cx, nx, sizeof(fe));
        sc->center += STEP;
    }
    /* phase 2 : inversion du lot suivant, passe arrière entrelacée avec RIPEMD du lot courant */
#if K71_FZF
    fz_arriere16(sc, fz_avant16(sc, 1));
#else
    fz_inv_avant(sc);
    for (int k = 0; k < H; k++) fz_B(sc, k, &sc->grp[k]);
    fz_inv_fin(sc);
    for (int g = H; g < G; g++) fz_hBx(&sc->grp[g]);
#endif
    sc->inv_ok = 1;
    /* comparaison au premier mot de la cible ; hash complet si égalité */
    const V t0 = SET1(sc->tgt[K71_H2 ? 2 : 0]);
    for (int g = 0; g < G; g++) {
        int m = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(sc->grp[g].O0, t0)));
        if (m) {
            const uint64_t *xp[4] = {sc->grp[g].x[0], sc->grp[g].x[1], sc->grp[g].x[2], sc->grp[g].x[3]};
            V O[5]; uint32_t o[5][4];
            hash160_4(xp, sc->grp[g].par, O);
            for (int w = 0; w < 5; w++) _mm_storeu_si128((V *)o[w], O[w]);
            for (int l = 0; l < 4; l++) {
                if (!((m >> l) & 1)) continue;
                int ok = 1;
                for (int w = 0; w < 5; w++) ok &= o[w][l] == sc->tgt[w];
                if (ok) { *found = c0 + fz_off(4 * g + l); hit = 1; }
            }
        }
    }
    return hit;
}
#else

/* traite un lot de STEP clés ; retourne 1 et *found si la cible y est */
static int sc_block(scanner_t *sc, pkey_t *found) {
    fe iv, t;
    fe *cx = &sc->cx, *cy = &sc->cy;
    int hit = 0;
#if FE_ILP
    /*
     * Inversion par lot en DEUX chaînes indépendantes ([0,H[ et [H,M]) : la passe avant
     * d'une inversion par lot est strictement sérielle, donc elle est le pire cas pour
     * une machine limitée par la latence. Deux chaînes se recouvrent, et le coût est
     * d'un seul fe_mul de plus (a1*a2) puisque l'inversion reste unique.
     */
    const int H = (M + 1) / 2;
    fe a1 = {1, 0, 0, 0}, a2 = {1, 0, 0, 0}, iv1, iv2, pr;
    for (int i = 0; i < H; i++) {
        fe_sub(sc->dx[i], GX[i], *cx);
        fe_sub(sc->dx[H + i], GX[H + i], *cx);
        CP4(sc->acc[i], a1);
        CP4(sc->acc[H + i], a2);
        fe_mul2(a1, a1, sc->dx[i], a2, a2, sc->dx[H + i]);
    }
    for (int i = 2 * H; i <= M; i++) {          /* reste de la 2e chaîne (M+1 impair) */
        fe_sub(sc->dx[i], GX[i], *cx);
        CP4(sc->acc[i], a2);
        fe_mul(a2, a2, sc->dx[i]);
    }
    fe_mul(pr, a1, a2);
    fe_inv(iv, pr);
    fe_mul2(iv1, iv, a2, iv2, iv, a1);          /* iv1 = 1/a1, iv2 = 1/a2 */
    /* passes arrière : les deux produits d'un même pas sont indépendants */
    for (int i = H - 1; i >= 0; i--)
        fe_mul2(sc->inv[i], iv1, sc->acc[i], iv1, iv1, sc->dx[i]);
    for (int i = M; i >= H; i--)
        fe_mul2(sc->inv[i], iv2, sc->acc[i], iv2, iv2, sc->dx[i]);
#else
    fe a = {1, 0, 0, 0};
    /* inversion par lot (Montgomery) : une seule inversion pour M+1 différences */
    for (int i = 0; i <= M; i++) {
        fe_sub(sc->dx[i], GX[i], *cx);
        memcpy(sc->acc[i], a, sizeof(fe));
        fe_mul(a, a, sc->dx[i]);
    }
    fe_inv(iv, a);
    for (int i = M; i >= 0; i--) {
        fe_mul(sc->inv[i], iv, sc->acc[i]);
        fe_mul(iv, iv, sc->dx[i]);
    }
#endif
    memcpy(sc->xs[0], *cx, sizeof(fe)); sc->par[0] = (*cy)[0] & 1; sc->off[0] = 0;
    int nk = 1;
    for (int i = 0; i < M; i++) {
#if FE_ILP
        /* C+(i+1)G et C-(i+1)G sont indépendants et partagent inv[i] : on les apparie */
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
        CP4(sc->xs[nk], xp); sc->par[nk] = up[0] & 1; sc->off[nk] = i + 1; nk++;
        CP4(sc->xs[nk], xm); sc->par[nk] = um[0] & 1; sc->off[nk] = -(int64_t)(i + 1); nk++;
#else
        fe s, x3, u;
        fe_add(t, *cx, GX[i]);
        /* C + (i+1)G */
        fe_sub(u, GY[i], *cy); fe_mul(s, u, sc->inv[i]);
        fe_sqr(x3, s); fe_sub(x3, x3, t);
        fe_sub(u, *cx, x3); fe_mul(u, s, u); fe_sub(u, u, *cy);
        memcpy(sc->xs[nk], x3, sizeof(fe)); sc->par[nk] = u[0] & 1; sc->off[nk] = i + 1; nk++;
        /* C - (i+1)G : s' = (gy+cy)/dx, y3 = -s'(cx-x3) - cy */
        fe_add(u, GY[i], *cy); fe_mul(s, u, sc->inv[i]);
        fe_sqr(x3, s); fe_sub(x3, x3, t);
        fe_sub(u, x3, *cx); fe_mul(u, s, u); fe_sub(u, u, *cy);
        memcpy(sc->xs[nk], x3, sizeof(fe)); sc->par[nk] = u[0] & 1; sc->off[nk] = -(int64_t)(i + 1); nk++;
#endif
    }
    while (nk & 3) { memcpy(sc->xs[nk], sc->xs[0], sizeof(fe)); sc->par[nk] = sc->par[0]; sc->off[nk] = 0; nk++; }
    const V t0 = SET1(sc->tgt[K71_H2 ? 2 : 0]);
    for (int j = 0; j < nk; j += 4) {
        const uint64_t *xp[4] = {sc->xs[j], sc->xs[j + 1], sc->xs[j + 2], sc->xs[j + 3]};
        V O[5];
        hash160_4x(xp, &sc->par[j], O, 0);
        int m = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(O[0], t0)));
        if (m) {                   /* 1er mot égal : hash complet recalculé, contrôle des 5 mots */
            uint32_t o[5][4];
            hash160_4(xp, &sc->par[j], O);
            for (int w = 0; w < 5; w++) _mm_storeu_si128((V *)o[w], O[w]);
            for (int l = 0; l < 4; l++) {
                if (!((m >> l) & 1)) continue;
                int ok = 1;
                for (int w = 0; w < 5; w++) ok &= o[w][l] == sc->tgt[w];
                if (ok) { *found = sc->center + sc->off[j + l]; hit = 1; }
            }
        }
    }
    /* centre suivant : C + STEP*G */
    fe s, nx, u;
    fe_sub(u, GY[M], *cy); fe_mul(s, u, sc->inv[M]);
    fe_sqr(nx, s); fe_sub(nx, nx, *cx); fe_sub(nx, nx, GX[M]);
    fe_sub(u, *cx, nx); fe_mul(u, s, u); fe_sub(*cy, u, *cy);
    memcpy(*cx, nx, sizeof(fe));
    sc->center += STEP;
    return hit;
}

static volatile uint64_t g_sink;
static int sc_courbe(scanner_t *sc, pkey_t *found) {
    fe iv, t;
    fe *cx = &sc->cx, *cy = &sc->cy;
    int hit = 0;
#if FE_ILP
    /*
     * Inversion par lot en DEUX chaînes indépendantes ([0,H[ et [H,M]) : la passe avant
     * d'une inversion par lot est strictement sérielle, donc elle est le pire cas pour
     * une machine limitée par la latence. Deux chaînes se recouvrent, et le coût est
     * d'un seul fe_mul de plus (a1*a2) puisque l'inversion reste unique.
     */
    const int H = (M + 1) / 2;
    fe a1 = {1, 0, 0, 0}, a2 = {1, 0, 0, 0}, iv1, iv2, pr;
    for (int i = 0; i < H; i++) {
        fe_sub(sc->dx[i], GX[i], *cx);
        fe_sub(sc->dx[H + i], GX[H + i], *cx);
        CP4(sc->acc[i], a1);
        CP4(sc->acc[H + i], a2);
        fe_mul2(a1, a1, sc->dx[i], a2, a2, sc->dx[H + i]);
    }
    for (int i = 2 * H; i <= M; i++) {          /* reste de la 2e chaîne (M+1 impair) */
        fe_sub(sc->dx[i], GX[i], *cx);
        CP4(sc->acc[i], a2);
        fe_mul(a2, a2, sc->dx[i]);
    }
    fe_mul(pr, a1, a2);
    fe_inv(iv, pr);
    fe_mul2(iv1, iv, a2, iv2, iv, a1);          /* iv1 = 1/a1, iv2 = 1/a2 */
    /* passes arrière : les deux produits d'un même pas sont indépendants */
    for (int i = H - 1; i >= 0; i--)
        fe_mul2(sc->inv[i], iv1, sc->acc[i], iv1, iv1, sc->dx[i]);
    for (int i = M; i >= H; i--)
        fe_mul2(sc->inv[i], iv2, sc->acc[i], iv2, iv2, sc->dx[i]);
#else
    fe a = {1, 0, 0, 0};
    /* inversion par lot (Montgomery) : une seule inversion pour M+1 différences */
    for (int i = 0; i <= M; i++) {
        fe_sub(sc->dx[i], GX[i], *cx);
        memcpy(sc->acc[i], a, sizeof(fe));
        fe_mul(a, a, sc->dx[i]);
    }
    fe_inv(iv, a);
    for (int i = M; i >= 0; i--) {
        fe_mul(sc->inv[i], iv, sc->acc[i]);
        fe_mul(iv, iv, sc->dx[i]);
    }
#endif
    memcpy(sc->xs[0], *cx, sizeof(fe)); sc->par[0] = (*cy)[0] & 1; sc->off[0] = 0;
    int nk = 1;
    for (int i = 0; i < M; i++) {
#if FE_ILP
        /* C+(i+1)G et C-(i+1)G sont indépendants et partagent inv[i] : on les apparie */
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
        CP4(sc->xs[nk], xp); sc->par[nk] = up[0] & 1; sc->off[nk] = i + 1; nk++;
        CP4(sc->xs[nk], xm); sc->par[nk] = um[0] & 1; sc->off[nk] = -(int64_t)(i + 1); nk++;
#else
        fe s, x3, u;
        fe_add(t, *cx, GX[i]);
        /* C + (i+1)G */
        fe_sub(u, GY[i], *cy); fe_mul(s, u, sc->inv[i]);
        fe_sqr(x3, s); fe_sub(x3, x3, t);
        fe_sub(u, *cx, x3); fe_mul(u, s, u); fe_sub(u, u, *cy);
        memcpy(sc->xs[nk], x3, sizeof(fe)); sc->par[nk] = u[0] & 1; sc->off[nk] = i + 1; nk++;
        /* C - (i+1)G : s' = (gy+cy)/dx, y3 = -s'(cx-x3) - cy */
        fe_add(u, GY[i], *cy); fe_mul(s, u, sc->inv[i]);
        fe_sqr(x3, s); fe_sub(x3, x3, t);
        fe_sub(u, x3, *cx); fe_mul(u, s, u); fe_sub(u, u, *cy);
        memcpy(sc->xs[nk], x3, sizeof(fe)); sc->par[nk] = u[0] & 1; sc->off[nk] = -(int64_t)(i + 1); nk++;
#endif
    }
    while (nk & 3) { memcpy(sc->xs[nk], sc->xs[0], sizeof(fe)); sc->par[nk] = sc->par[0]; sc->off[nk] = 0; nk++; }
    { uint64_t z = 0; for (int j = 0; j < nk; j++) z ^= sc->xs[j][0] ^ (uint64_t)sc->par[j]; g_sink ^= z; }
    /* centre suivant : C + STEP*G */
    fe s, nx, u;
    fe_sub(u, GY[M], *cy); fe_mul(s, u, sc->inv[M]);
    fe_sqr(nx, s); fe_sub(nx, nx, *cx); fe_sub(nx, nx, GX[M]);
    fe_sub(u, *cx, nx); fe_mul(u, s, u); fe_sub(*cy, u, *cy);
    memcpy(*cx, nx, sizeof(fe));
    sc->center += STEP;
    return hit;
}

static int sc_hash(scanner_t *sc, pkey_t *found) {
    int hit = 0, nk = STEP; uint32_t hz = 0;
    while (nk & 3) nk++;
    sc->xs[0][0] ^= g_sink++;   /* empêche toute mise en commun d'un lot à l'autre */
    const V t0 = SET1(sc->tgt[K71_H2 ? 2 : 0]);
    for (int j = 0; j < nk; j += 4) {
        const uint64_t *xp[4] = {sc->xs[j], sc->xs[j + 1], sc->xs[j + 2], sc->xs[j + 3]};
        V O[5];
        hash160_4x(xp, &sc->par[j], O, 0); hz ^= (uint32_t)_mm_cvtsi128_si32(O[0]);
        int m = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(O[0], t0)));
        if (m) {                   /* 1er mot égal : hash complet recalculé, contrôle des 5 mots */
            uint32_t o[5][4];
            hash160_4(xp, &sc->par[j], O);
            for (int w = 0; w < 5; w++) _mm_storeu_si128((V *)o[w], O[w]);
            for (int l = 0; l < 4; l++) {
                if (!((m >> l) & 1)) continue;
                int ok = 1;
                for (int w = 0; w < 5; w++) ok &= o[w][l] == sc->tgt[w];
                if (ok) { *found = sc->center + sc->off[j + l]; hit = 1; }
            }
        }
    }
    g_sink ^= hz;
    sc->center += STEP;
    return hit;
}
#endif /* K71_FZ */
/* ===================== Permutation de Feistel ===================== */

static uint64_t mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* permutation de [0, dom[ : Feistel équilibré sur 2*hb bits + « cycle walking » pour rester < dom */
static uint64_t perm(uint64_t x, uint64_t dom, uint64_t key) {
    if (dom <= 1) return 0;
    int bits = 64 - __builtin_clzll(dom - 1);
    int hb = (bits + 1) / 2;
    uint64_t mask = (1ULL << hb) - 1;
    do {
        uint64_t L = x >> hb, R = x & mask;
        for (int r = 0; r < 6; r++) {
            uint64_t F = mix64(R ^ mix64(key + (uint64_t)r)) & mask;
            uint64_t nl = R; R = L ^ F; L = nl;
        }
        x = (L << hb) | R;
    } while (x >= dom);
    return x;
}

/* ===================== Configuration, état ===================== */

typedef struct {
    uint8_t h160[20];
    pkey_t min, max;
    int sub_bits, threads, quiet;
    long time_limit;
    const char *state, *winner, *label;
} cfg_t;

typedef struct { uint64_t idx, off; } job_t;

#define MAX_PEND 4096

typedef struct {
    uint64_t key, next, keys_done;
    int npend;
    job_t pend[MAX_PEND];
    char found[48];
} state_t;

static void h160_hex(const uint8_t h[20], char *s) {
    for (int i = 0; i < 20; i++) sprintf(s + 2 * i, "%02x", h[i]);
}

/* écriture atomique : fichier temporaire + fsync + rename + fsync du dossier */
static int state_save(const cfg_t *c, const state_t *st) {
    char tmp[4200], hx[41], mn[40], mx[40];
    if (snprintf(tmp, sizeof tmp, "%s.tmp", c->state) >= (int)sizeof tmp) return -1;
    h160_hex(c->h160, hx); key_to_hex(c->min, mn); key_to_hex(c->max, mx);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    FILE *f = fdopen(fd, "w");
    if (!f) { close(fd); return -1; }
    fprintf(f, "{\n  \"version\": 1,\n  \"h160\": \"%s\",\n  \"min\": \"%s\",\n  \"max\": \"%s\",\n"
               "  \"sub_bits\": %d,\n  \"feistel_key\": %llu,\n  \"next_index\": %llu,\n"
               "  \"keys_done\": %llu,\n  \"found\": \"%s\",\n  \"pending\": [",
            hx, mn, mx, c->sub_bits, (unsigned long long)st->key, (unsigned long long)st->next,
            (unsigned long long)st->keys_done, st->found);
    for (int i = 0; i < st->npend; i++)
        fprintf(f, "%s[%llu, %llu]", i ? ", " : "", (unsigned long long)st->pend[i].idx, (unsigned long long)st->pend[i].off);
    fprintf(f, "]\n}\n");
    int ok = fflush(f) == 0 && fsync(fd) == 0;
    ok &= fclose(f) == 0;
    if (!ok || rename(tmp, c->state)) { unlink(tmp); return -1; }
    /* fsync du dossier pour que le rename survive à une coupure */
    char dir[4200]; snprintf(dir, sizeof dir, "%s", c->state);
    char *sl = strrchr(dir, '/');
    if (sl) *(sl == dir ? sl + 1 : sl) = 0; else strcpy(dir, ".");
    int dfd = open(dir, O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) { fsync(dfd); close(dfd); }
    return 0;
}

static const char *jfind(const char *buf, const char *name) {
    char pat[64]; snprintf(pat, sizeof pat, "\"%s\":", name);
    const char *p = strstr(buf, pat);
    if (!p) return NULL;
    p += strlen(pat);
    while (*p == ' ') p++;
    return p;
}

static int jstr(const char *buf, const char *name, char *out, size_t cap) {
    const char *p = jfind(buf, name);
    if (!p || *p != '"') return -1;
    const char *e = strchr(++p, '"');
    if (!e || (size_t)(e - p) >= cap) return -1;
    memcpy(out, p, e - p); out[e - p] = 0;
    return 0;
}

static int ju64(const char *buf, const char *name, uint64_t *v) {
    const char *p = jfind(buf, name);
    if (!p || *p < '0' || *p > '9') return -1;
    errno = 0; char *e;
    *v = strtoull(p, &e, 10);
    return errno ? -1 : 0;
}

/* charge l'état ; 1 = absent (nouvelle recherche), 0 = chargé, -1 = invalide ou incompatible */
static int state_load(const cfg_t *c, state_t *st, uint64_t dom) {
    FILE *f = fopen(c->state, "r");
    if (!f) return errno == ENOENT ? 1 : -1;
    static char buf[256 * 1024];
    size_t n = fread(buf, 1, sizeof buf - 1, f);
    int big = !feof(f);
    fclose(f);
    if (big) { fprintf(stderr, "état trop gros\n"); return -1; }
    buf[n] = 0;
    char s[64], hx[41], mn[40], mx[40];
    uint64_t v;
    h160_hex(c->h160, hx); key_to_hex(c->min, mn); key_to_hex(c->max, mx);
    /* l'état doit correspondre exactement à la recherche demandée */
    if (jstr(buf, "h160", s, sizeof s) || strcmp(s, hx)) { fprintf(stderr, "état : cible différente\n"); return -1; }
    if (jstr(buf, "min", s, sizeof s) || strcmp(s, mn)) { fprintf(stderr, "état : min différent\n"); return -1; }
    if (jstr(buf, "max", s, sizeof s) || strcmp(s, mx)) { fprintf(stderr, "état : max différent\n"); return -1; }
    if (ju64(buf, "sub_bits", &v) || v != (uint64_t)c->sub_bits) { fprintf(stderr, "état : sub_bits différent\n"); return -1; }
    if (ju64(buf, "feistel_key", &st->key) || ju64(buf, "next_index", &st->next) ||
        ju64(buf, "keys_done", &st->keys_done) || jstr(buf, "found", st->found, sizeof st->found)) {
        fprintf(stderr, "état : champ manquant\n"); return -1;
    }
    if (st->next > dom) { fprintf(stderr, "état : next_index hors domaine\n"); return -1; }
    const char *p = jfind(buf, "pending");
    if (!p || *p != '[') { fprintf(stderr, "état : pending manquant\n"); return -1; }
    p++;
    st->npend = 0;
    uint64_t sub = 1ULL << c->sub_bits;
    for (;;) {
        while (*p == ' ' || *p == ',' || *p == '\n') p++;
        if (*p == ']') break;
        unsigned long long a, b; int used;
        if (st->npend >= MAX_PEND || sscanf(p, "[%llu, %llu]%n", &a, &b, &used) != 2) {
            fprintf(stderr, "état : pending invalide\n"); return -1;
        }
        if (a >= st->next || b >= sub) { fprintf(stderr, "état : pending incohérent\n"); return -1; }
        st->pend[st->npend].idx = a; st->pend[st->npend].off = b; st->npend++;
        p += used;
    }
    return 0;
}

/* ===================== Moteur multi-thread ===================== */

typedef struct {
    _Atomic uint64_t off;
    uint64_t idx;
    int active;
} slot_t;

static struct {
    const cfg_t *c;
    uint64_t dom, fkey;
    pthread_mutex_t mtx;          /* protège next, pend/npend, slots[].idx/active */
    uint64_t next;
    job_t *pend; int npend;
    slot_t *slots;
    _Atomic uint64_t keys;        /* clés testées pendant cette exécution */
    _Atomic int stop, found, running;
    pkey_t found_key;
} E;

static volatile sig_atomic_t g_sig;
static void on_sig(int s) { (void)s; g_sig = 1; }

static int get_job(slot_t *s) {
    int ok = 1;
    pthread_mutex_lock(&E.mtx);
    if (E.npend > 0) { E.npend--; s->idx = E.pend[E.npend].idx; atomic_store(&s->off, E.pend[E.npend].off); }
    else if (E.next < E.dom) { s->idx = E.next++; atomic_store(&s->off, 0); }
    else ok = 0;
    s->active = ok;
    pthread_mutex_unlock(&E.mtx);
    return ok;
}

static void *worker(void *arg) {
    slot_t *s = arg;
    const cfg_t *c = E.c;
    scanner_t *sc = aligned_alloc(64, (sizeof(scanner_t) + 63) & ~(size_t)63);
    if (!sc) { atomic_store(&E.stop, 1); atomic_fetch_sub(&E.running, 1); return NULL; }
    memcpy(sc->tgt, c->h160, 20);
    const pkey_t sub = (pkey_t)1 << c->sub_bits;
    while (!atomic_load_explicit(&E.stop, memory_order_relaxed) && get_job(s)) {
        pkey_t start = c->min + ((pkey_t)perm(s->idx, E.dom, E.fkey) << c->sub_bits);
        pkey_t rem = c->max - start + 1;
        uint64_t len = (uint64_t)(rem < sub ? rem : sub);
        uint64_t off = atomic_load(&s->off);
        sc_init(sc, start + off);
        while (off < len) {
            if (atomic_load_explicit(&E.stop, memory_order_relaxed)) break;
            pkey_t k;
            int hit = sc_block(sc, &k);
            uint64_t n = len - off < STEP ? len - off : STEP;
            off += n;
            atomic_store_explicit(&s->off, off, memory_order_relaxed);
            atomic_fetch_add_explicit(&E.keys, n, memory_order_relaxed);
            if (hit) {
                /*
                 * Contre-vérification par un chemin totalement indépendant : k*G recalculé
                 * par double-et-ajoute (pt_mulG) au lieu de l'addition par lot du scanner,
                 * puis hash160. Protège contre le seul scénario catastrophique : un hash
                 * juste associé à une mauvaise clé (table d'offsets fausse). Coût nul : ce
                 * code ne s'exécute qu'en cas de touche.
                 */
                uint8_t vh[20];
                key_h160(k, vh);
                if (memcmp(vh, c->h160, 20)) {
                    char hx[40];
                    key_to_hex(k, hx);
                    fprintf(stderr, "ALERTE : candidat %s NON confirmé par la vérification "
                                    "indépendante ; consigné dans %s, recherche poursuivie\n", hx, c->winner);
                    char ln[160];
                    int nl = snprintf(ln, sizeof ln, "CANDIDAT NON VERIFIE: %s\n", hx);
                    int wfd = open(c->winner, O_WRONLY | O_CREAT | O_APPEND, 0600);
                    if (wfd >= 0) { ssize_t w = write(wfd, ln, nl); (void)w; fsync(wfd); close(wfd); }
                    continue;              /* on ne s'arrête pas sur un faux positif */
                }
                int z = 0;
                if (atomic_compare_exchange_strong(&E.found, &z, 1)) E.found_key = k;
                atomic_store(&E.stop, 1);
                break;
            }
        }
        if (off >= len) {          /* sous-plage terminée */
            pthread_mutex_lock(&E.mtx);
            s->active = 0;
            pthread_mutex_unlock(&E.mtx);
        }
    }
    free(sc);
    atomic_fetch_sub(&E.running, 1);
    return NULL;
}

/* photographie cohérente de l'avancement pour la sauvegarde */
static void snapshot(state_t *st, uint64_t keys_before) {
    pthread_mutex_lock(&E.mtx);
    st->next = E.next;
    st->npend = 0;
    for (int i = 0; i < E.npend; i++) st->pend[st->npend++] = E.pend[i];
    for (int i = 0; i < E.c->threads; i++)
        if (E.slots[i].active) {
            st->pend[st->npend].idx = E.slots[i].idx;
            st->pend[st->npend].off = atomic_load(&E.slots[i].off);
            st->npend++;
        }
    pthread_mutex_unlock(&E.mtx);
    st->keys_done = keys_before + atomic_load(&E.keys);
}

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int write_winner(const cfg_t *c, pkey_t k) {
    char hx[40], wif[64], line[160];
    key_to_hex(k, hx); key_wif(k, wif);
    int n = snprintf(line, sizeof line, "FOUND! HEX: %s | WIF: %s\n", hx, wif);
    printf("\n\n============================================================\n%s"
           "============================================================\n", line);
    fflush(stdout);
    /* clé privée en clair : fichier lisible par le seul propriétaire */
    int fd = open(c->winner, O_WRONLY | O_CREAT | O_APPEND, 0600);
    if (fd < 0) { perror(c->winner); return -1; }
    fchmod(fd, 0600);
    int ok = write(fd, line, n) == n;
    fsync(fd); close(fd);
    return ok ? 0 : -1;
}

/* exécute la recherche ; retourne 0 = arrêt normal, 1 = trouvé, 2 = plage épuisée, <0 = erreur */
static int run(const cfg_t *c, pkey_t *found_out) {
    if (c->max < c->min || c->sub_bits < 12 || c->sub_bits > 60 || c->threads < 1 || c->threads > 1024) {
        fprintf(stderr, "paramètres invalides\n"); return -2;
    }
    pkey_t range = c->max - c->min + 1;     /* 0 si la plage fait 2^128 : refusé ci-dessous */
    if (!range) { fprintf(stderr, "plage trop grande\n"); return -2; }
    pkey_t domk = ((range - 1) >> c->sub_bits) + 1;
    if (domk >> 63) { fprintf(stderr, "trop de sous-plages (augmente --sub-bits)\n"); return -2; }
    uint64_t dom = (uint64_t)domk;

    /* verrou : empêche deux instances sur le même état (cron qui chevauche) */
    char lk[4200];
    if (snprintf(lk, sizeof lk, "%s.lock", c->state) >= (int)sizeof lk) return -2;
    int lfd = open(lk, O_CREAT | O_RDWR, 0600);
    if (lfd < 0 || flock(lfd, LOCK_EX | LOCK_NB)) {
        fprintf(stderr, "une autre instance utilise déjà %s\n", c->state);
        if (lfd >= 0) close(lfd);
        return -3;
    }

    static state_t st;
    memset(&st, 0, sizeof st);
    int r = state_load(c, &st, dom);
    if (r < 0) { fprintf(stderr, "état %s inutilisable : corrige-le ou supprime-le\n", c->state); close(lfd); return -4; }
    if (r == 1) {                           /* nouvelle recherche : clé de permutation aléatoire */
        FILE *u = fopen("/dev/urandom", "rb");
        if (!u || fread(&st.key, 1, 8, u) != 8) { fprintf(stderr, "urandom\n"); if (u) fclose(u); close(lfd); return -5; }
        fclose(u);
        if (state_save(c, &st)) { perror("sauvegarde état"); close(lfd); return -6; }
    }
    if (st.found[0]) {
        if (!c->quiet) printf("Clé déjà trouvée : %s (voir %s)\n", st.found, c->winner);
        if (found_out) parse_key(st.found, found_out);
        close(lfd);
        return 1;
    }
    if (st.next >= dom && st.npend == 0) {
        if (!c->quiet) printf("Plage entièrement couverte, cible absente.\n");
        close(lfd);
        return 2;
    }

    memset(&E, 0, sizeof E);
    E.c = c; E.dom = dom; E.fkey = st.key; E.next = st.next;
    pthread_mutex_init(&E.mtx, NULL);
    E.pend = malloc(sizeof(job_t) * MAX_PEND);
    E.slots = calloc(c->threads, sizeof(slot_t));
    if (!E.pend || !E.slots) { close(lfd); return -5; }
    memcpy(E.pend, st.pend, sizeof(job_t) * st.npend);
    E.npend = st.npend;
    uint64_t keys_before = st.keys_done;

    if (!c->quiet) {
        char mn[40], mx[40], hx[41];
        key_to_hex(c->min, mn); key_to_hex(c->max, mx); h160_hex(c->h160, hx);
        printf("============================================================\n");
        printf("  K71 — solveur C multi-thread\n");
        printf("============================================================\n");
        printf("Cible     : %s (h160 %s)\n", c->label ? c->label : "-", hx);
        printf("Espace    : %s → %s\n", mn, mx);
        printf("Sous-plages : %llu de 2^%d clés, parcours par permutation\n", (unsigned long long)dom, c->sub_bits);
        printf("Reprise   : indice %llu/%llu, %d sous-plage(s) entamée(s), %llu clés déjà testées\n",
               (unsigned long long)st.next, (unsigned long long)dom, st.npend, (unsigned long long)keys_before);
        printf("Threads   : %d | Limite : %ld s\n", c->threads, c->time_limit);
        printf("============================================================\n");
        fflush(stdout);
    }

    /* les signaux d'arrêt ne vont qu'au thread principal */
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sig; sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL); sigaction(SIGTERM, &sa, NULL); sigaction(SIGHUP, &sa, NULL);
    sigset_t ss, old; sigemptyset(&ss);
    sigaddset(&ss, SIGINT); sigaddset(&ss, SIGTERM); sigaddset(&ss, SIGHUP);
    pthread_sigmask(SIG_BLOCK, &ss, &old);
    pthread_t *th = calloc(c->threads, sizeof(pthread_t));
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    atomic_store(&E.running, c->threads);
    int started = 0;
    for (int i = 0; i < c->threads; i++) {
        if (pthread_create(&th[i], NULL, worker, &E.slots[i])) { atomic_fetch_sub(&E.running, 1); continue; }
        started++;
        if (ncpu > 0) {
            cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(i % ncpu, &cs);
            pthread_setaffinity_np(th[i], sizeof cs, &cs);
        }
    }
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    if (!started) { fprintf(stderr, "aucun thread démarré\n"); return -5; }

    int tty = isatty(1);
    double t0 = now_s(), interval = tty ? 2 : 30, next_print = t0 + interval, next_save = t0 + 60;
    double last_t = t0; uint64_t last_k = 0;
    double total_space = (double)range;
    while (atomic_load(&E.running) > 0 && !atomic_load(&E.stop)) {
        struct timespec ts = {0, 200 * 1000 * 1000};
        nanosleep(&ts, NULL);
        double t = now_s();
        if (g_sig) { if (!c->quiet) printf("\nArrêt demandé...\n"); break; }
        if (c->time_limit > 0 && t - t0 >= c->time_limit) { if (!c->quiet) printf("\nTIME_LIMIT atteint.\n"); break; }
        if (!c->quiet && t >= next_print) {
            uint64_t k = atomic_load(&E.keys);
            double el = t - t0;
            printf("%s[%7.0fs] Moy: %13.0f clés/s | Inst: %13.0f clés/s | Total: %16llu | Couv: %.2e%%%s",
                   tty ? "\r" : "", el, k / el, (k - last_k) / (t - last_t),
                   (unsigned long long)(keys_before + k), (keys_before + k) / total_space * 100, tty ? "" : "\n");
            fflush(stdout);
            last_k = k; last_t = t; next_print = t + interval;
        }
        if (t >= next_save) {
            snapshot(&st, keys_before);
            if (state_save(c, &st)) perror("sauvegarde état");
            next_save = t + 60;
        }
    }
    atomic_store(&E.stop, 1);
    for (int i = 0; i < c->threads; i++) if (th[i]) pthread_join(th[i], NULL);

    int ret = 0;
    snapshot(&st, keys_before);
    if (atomic_load(&E.found)) {
        pkey_t k = E.found_key;
        uint8_t h[20];
        key_h160(k, h);                      /* re-vérification indépendante */
        if (!memcmp(h, c->h160, 20)) {
            write_winner(c, k);
            key_to_hex(k, st.found);
            if (found_out) *found_out = k;
            ret = 1;
        } else fprintf(stderr, "faux positif ignoré\n");
    } else if (st.next >= dom && st.npend == 0) ret = 2;
    if (state_save(c, &st)) perror("sauvegarde état");
    double el = now_s() - t0;
    uint64_t k = atomic_load(&E.keys);
    if (!c->quiet) {
        printf("\nTerminé en %.1fs — %llu clés — %.0f clés/s%s\n", el, (unsigned long long)k, el > 0 ? k / el : 0.0,
               ret == 2 ? " — plage entièrement couverte" : "");
        fflush(stdout);
    }
    free(th); free(E.pend); free(E.slots);
    pthread_mutex_destroy(&E.mtx);
    close(lfd);
    return ret;
}

/* ===================== Modes de test ===================== */

static int selftest(int threads) {
    struct { const char *addr; pkey_t lo, hi, key; } P[] = {
        {"1QCbW9HWnwQWiQqVo5exhAnmfqKRrCRsvW", 0x4000, 0x7fff, 0x68f3},
        {"1HsMJxNiV7TLxmoF6uJNkydxPFDog4NQum", 0x80000, 0xfffff, 0xd2c55},
        {"15JhYXn6Mx3oF4Y7PcTAv2wVVAuCFFQNiP", 0x1000000, 0x1ffffff, 0x1fa5ee5},
        {"1LHtnpd8nU5VHEMkG2TMYYNUjjLc992bps", 0x20000000, 0x3fffffff, 0x3d94cd64},
    };
    char dir[] = "/tmp/k71selftestXXXXXX";
    if (!mkdtemp(dir)) { perror("mkdtemp"); return 1; }
    char sf[64], wf[64];
    snprintf(sf, sizeof sf, "%s/state.json", dir); snprintf(wf, sizeof wf, "%s/winner.txt", dir);
    int fails = 0;
    for (int i = 0; i < 4; i++) {
        cfg_t c = {.min = P[i].lo, .max = P[i].hi, .sub_bits = 14, .threads = threads, .quiet = 1,
                   .time_limit = 0, .state = sf, .winner = wf};
        addr_to_h160(P[i].addr, c.h160);
        unlink(sf);
        pkey_t k = 0;
        double t = now_s();
        int r = run(&c, &k);
        int ok = r == 1 && k == P[i].key;
        char hx[40]; key_to_hex(k, hx);
        printf("%s : %s %s en %.1fs\n", P[i].addr, ok ? "TROUVÉ" : "ÉCHEC", hx, now_s() - t);
        fails += !ok;
    }
    unlink(sf); unlink(wf);
    char lk[80]; snprintf(lk, sizeof lk, "%s.lock", sf); unlink(lk);
    rmdir(dir);
    return fails ? 1 : 0;
}

/* ---- validation de l'arithmétique 2 voies contre les routines 1 voie de la v2 ---- */

static uint64_t tr_s[2] = {0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL};
static uint64_t tr64(void) {               /* xorshift128+ */
    uint64_t s1 = tr_s[0], s0 = tr_s[1];
    tr_s[0] = s0;
    s1 ^= s1 << 23;
    tr_s[1] = s1 ^ s0 ^ (s1 >> 18) ^ (s0 >> 5);
    return tr_s[1] + s0;
}

static void rnd_fe(fe r) {                 /* élément aléatoire réduit (< p) */
    for (int i = 0; i < 4; i++) r[i] = tr64();
    fe_norm(r);
    while (r[3] == ~0ULL && r[2] == ~0ULL && r[1] == ~0ULL && r[0] >= FE_P[0]) r[0] = tr64();
}

static int fe2test(void) {
    /* cas limites : 0, 1, 2, p-1, p-2, p-RC, et valeurs à limbes saturés */
    fe E[12];
    memset(E, 0, sizeof E);
    E[1][0] = 1; E[2][0] = 2;
    memcpy(E[3], FE_P, sizeof(fe)); E[3][0] -= 1;                    /* p-1 */
    memcpy(E[4], FE_P, sizeof(fe)); E[4][0] -= 2;                    /* p-2 */
    memcpy(E[5], FE_P, sizeof(fe)); E[5][0] -= RC;                   /* p-RC */
    E[6][0] = ~0ULL;
    E[7][3] = ~0ULL; E[7][2] = ~0ULL; E[7][1] = ~0ULL; E[7][0] = FE_P[0] - 1;
    E[8][0] = ~0ULL; E[8][1] = ~0ULL;
    E[9][3] = 1ULL << 63;
    E[10][0] = RC; E[11][2] = ~0ULL;
    const int NE = 12;
    long bad = 0, n = 0;

    /* 1) produits et carrés sur toutes les paires de cas limites */
    for (int i = 0; i < NE; i++)
        for (int j = 0; j < NE; j++)
            for (int k = 0; k < NE; k++) {
                fe r1, r2, q1, q2;
                fe_mul(q1, E[i], E[j]); fe_mul(q2, E[j], E[k]);
                fe_mul2(r1, E[i], E[j], r2, E[j], E[k]);
                bad += !fe_eq(r1, q1) || !fe_eq(r2, q2); n += 2;
                fe_sqr(q1, E[i]); fe_sqr(q2, E[k]);
                fe_sqr2(r1, E[i], r2, E[k]);
                bad += !fe_eq(r1, q1) || !fe_eq(r2, q2); n += 2;
            }
    if (bad) { printf("fe2test : ÉCHEC sur les cas limites (%ld/%ld)\n", bad, n); return 1; }

    /* 2) masse aléatoire */
    const long N = 3000000;
    for (long it = 0; it < N; it++) {
        fe a, b, c, d, r1, r2, q1, q2;
        rnd_fe(a); rnd_fe(b); rnd_fe(c); rnd_fe(d);
        fe_mul(q1, a, b); fe_mul(q2, c, d);
        fe_mul2(r1, a, b, r2, c, d);
        bad += !fe_eq(r1, q1) || !fe_eq(r2, q2);
        fe_sqr(q1, a); fe_sqr(q2, d);
        fe_sqr2(r1, a, r2, d);
        bad += !fe_eq(r1, q1) || !fe_eq(r2, q2);
        n += 4;
        /* 3) recouvrements : r == a, r == b, croisements entre les deux voies */
        fe x = {a[0], a[1], a[2], a[3]}, y = {b[0], b[1], b[2], b[3]};
        fe z = {c[0], c[1], c[2], c[3]}, w = {d[0], d[1], d[2], d[3]};
        fe_mul(q1, a, b); fe_mul(q2, c, d);
        fe_mul2(x, x, y, z, z, w);
        bad += !fe_eq(x, q1) || !fe_eq(z, q2);
        memcpy(y, b, sizeof(fe)); memcpy(w, d, sizeof(fe));
        fe_mul2(y, a, y, w, c, w);
        bad += !fe_eq(y, q1) || !fe_eq(w, q2);
        memcpy(x, a, sizeof(fe)); memcpy(w, d, sizeof(fe));
        fe_sqr(q1, a); fe_sqr(q2, d);
        fe_sqr2(x, x, w, w);
        bad += !fe_eq(x, q1) || !fe_eq(w, q2);
        /* même opérande pour les deux voies */
        fe_mul(q1, a, b);
        fe_mul2(r1, a, b, r2, a, b);
        bad += !fe_eq(r1, q1) || !fe_eq(r2, q1);
        n += 8;
        if (bad) { printf("fe2test : ÉCHEC à l'itération %ld\n", it); return 1; }
    }
    printf("fe2test : %ld comparaisons, 0 écart (fe_mul2/fe_sqr2 == fe_mul/fe_sqr)\n", n);
    return 0;
}

/* micro-bench : débit de fe_mul vs fe_mul2 sur des opérandes indépendants */
static double now_s(void);
static int fe2bench(double secs) {
    enum { NB = 64 };
    static fe A[NB], B[NB], R[NB];
    for (int i = 0; i < NB; i++) { rnd_fe(A[i]); rnd_fe(B[i]); }
    for (int pass = 0; pass < 4; pass++) {
        const char *nm[] = {"fe_mul  ", "fe_mul2 ", "fe_sqr  ", "fe_sqr2 "};
        uint64_t ops = 0;
        double t0 = now_s(), t;
        do {
            for (int rep = 0; rep < 256; rep++)
                switch (pass) {
                case 0: for (int i = 0; i < NB; i++) fe_mul(R[i], A[i], B[i]); break;
                case 1: for (int i = 0; i < NB; i += 2) fe_mul2(R[i], A[i], B[i], R[i + 1], A[i + 1], B[i + 1]); break;
                case 2: for (int i = 0; i < NB; i++) fe_sqr(R[i], A[i]); break;
                default: for (int i = 0; i < NB; i += 2) fe_sqr2(R[i], A[i], R[i + 1], A[i + 1]); break;
                }
            ops += 256 * NB;
            t = now_s() - t0;
        } while (t < secs);
        printf("%s : %.1f M op/s\n", nm[pass], ops / t / 1e6);
    }
    return 0;
}

/*
 * Empreinte de tout ce que produit le scanner (x, parité, offset de chaque clé de chaque
 * lot) : doit être identique entre -DFE_ILP=1 et -DFE_ILP=0. C'est le test d'équivalence
 * bit à bit de la courbe et de l'inversion par lot, positions dans le lot comprises.
 */
static int blockhash(pkey_t first, int nblocks) {
    static scanner_t sc;
    pkey_t dummy;
    uint64_t h = 0xcbf29ce484222325ULL;
    memset(sc.tgt, 0, sizeof sc.tgt);
    sc_init(&sc, first);
    for (int b = 0; b < nblocks; b++) {
        pkey_t c0 = sc.center;
        h ^= (uint64_t)sc_block(&sc, &dummy); h *= 0x100000001b3ULL;
        for (int j = 0; j < STEP; j++) {
            for (int w = 0; w < 4; w++) { h ^= SC_X(sc, j)[w]; h *= 0x100000001b3ULL; }
            h ^= (uint64_t)SC_PAR(sc, j); h *= 0x100000001b3ULL;
            h ^= (uint64_t)SC_OFF(sc, j); h *= 0x100000001b3ULL;
            h ^= (uint64_t)(c0 + SC_OFF(sc, j)); h *= 0x100000001b3ULL;
        }
    }
    printf("blockhash FE_ILP=%d : %016llx (%d lots, %d clés)\n", FE_ILP,
           (unsigned long long)h, nblocks, nblocks * STEP);
    return 0;
}

/*
 * Liste exhaustive de ce que le scanner teste : une ligne par clé (valeur de la clé,
 * x de la clé publique, parité de y), dans l'ordre de production. À comparer par diff
 * entre un binaire -DFE_ILP=1 et un binaire -DFE_ILP=0 : aucune ligne ne doit différer,
 * et l'ensemble des clés doit être exactement l'intervalle balayé, sans trou ni doublon.
 */
static int keydump(pkey_t first, int nblocks) {
    static scanner_t sc;
    pkey_t dummy;
    memset(sc.tgt, 0xA5, sizeof sc.tgt);
    sc_init(&sc, first);
    for (int b = 0; b < nblocks; b++) {
        pkey_t c0 = sc.center;
        sc_block(&sc, &dummy);
        for (int j = 0; j < STEP; j++) {
            char hx[40];
            key_to_hex(c0 + SC_OFF(sc, j), hx);
            printf("%s %016llx%016llx%016llx%016llx %d\n", hx,
                   (unsigned long long)SC_X(sc, j)[3], (unsigned long long)SC_X(sc, j)[2],
                   (unsigned long long)SC_X(sc, j)[1], (unsigned long long)SC_X(sc, j)[0], SC_PAR(sc, j));
        }
    }
    return 0;
}

/*
 * Bords de plage et de sous-plage : on fait tourner le MOTEUR COMPLET (découpage en
 * sous-plages, permutation de Feistel, threads, lot incomplet en fin de sous-plage) avec
 * la cible placée exactement sur la première et la dernière clé de la plage, sur la
 * dernière clé d'une sous-plage, sur la première de la suivante, et sur les bords d'une
 * sous-plage incomplète. Chaque cas doit être trouvé, avec la bonne valeur de clé.
 */
static int edgetest(int threads) {
    char dir[] = "/tmp/k71edgeXXXXXX";
    if (!mkdtemp(dir)) { perror("mkdtemp"); return 1; }
    char sf[64], wf[64];
    snprintf(sf, sizeof sf, "%s/state.json", dir);
    snprintf(wf, sizeof wf, "%s/winner.txt", dir);
    const int SB = 12;
    const pkey_t sub = (pkey_t)1 << SB, base = (pkey_t)1 << 37;
    struct { const char *nom; pkey_t min, max, key; } T[] = {
        {"première clé de la plage",            base, base + 4 * sub - 1, base},
        {"dernière clé de la plage",            base, base + 4 * sub - 1, base + 4 * sub - 1},
        {"dernière clé de la sous-plage 0",     base, base + 4 * sub - 1, base + sub - 1},
        {"première clé de la sous-plage 1",     base, base + 4 * sub - 1, base + sub},
        {"dernière clé de la sous-plage 2",     base, base + 4 * sub - 1, base + 3 * sub - 1},
        {"plage d'une seule clé",               base, base, base},
        {"plage de 2 clés, la seconde",         base, base + 1, base + 1},
        {"sous-plage incomplète, sa 1re clé",   base, base + 3 * sub + 6, base + 3 * sub},
        {"sous-plage incomplète, sa dernière",  base, base + 3 * sub + 6, base + 3 * sub + 6},
        {"plage = 1 sous-plage pile, dernière", base, base + sub - 1, base + sub - 1},
    };
    int fails = 0;
    for (size_t i = 0; i < sizeof T / sizeof T[0]; i++) {
        cfg_t c = {.min = T[i].min, .max = T[i].max, .sub_bits = SB, .threads = threads,
                   .quiet = 1, .time_limit = 0, .state = sf, .winner = wf};
        key_h160(T[i].key, c.h160);
        unlink(sf);
        pkey_t k = 0;
        int r = run(&c, &k);
        int ok = r == 1 && k == T[i].key;
        printf("  %-38s : %s\n", T[i].nom, ok ? "OK" : "ÉCHEC");
        fails += !ok;
    }
    unlink(sf); unlink(wf);
    char lk[80]; snprintf(lk, sizeof lk, "%s.lock", sf); unlink(lk);
    rmdir(dir);
    if (!fails) printf("edgetest : %zu cas de bord, tous trouvés\n", sizeof T / sizeof T[0]);
    return fails ? 1 : 0;
}

/*
 * Positions dans le lot : on place une clé connue à chaque position remarquable du lot
 * (centre, ±1, ±M, premières et dernières clés, à cheval sur deux lots) et on vérifie
 * que le moteur complet la retrouve avec la bonne valeur.
 */
static int postest(void) {
    static scanner_t sc;
    const pkey_t key = 0x3d94cd64ULL;              /* puzzle 30 */
    uint8_t h[20];
    key_h160(key, h);
    /* offsets atteignables en balayant vers l'avant : [-M, +M] pour le 1er lot,
     * puis les lots suivants. Un offset < -M serait avant le point de départ. */
    int64_t offs[] = {0, 1, -1, 2, -2, 7, -7, M, -M, M - 1, -(M - 1), M + 1,
                      STEP, STEP + 1, STEP - 1, 2 * STEP, 2 * STEP + 5, 3 * M, 4 * M + 3};
    int fails = 0;
    for (size_t i = 0; i < sizeof offs / sizeof offs[0]; i++) {
        pkey_t first = key - M - offs[i];          /* la clé tombe à l'offset offs[i] du 1er lot */
        pkey_t found = 0;
        memcpy(sc.tgt, h, 20);
        sc_init(&sc, first);
        int ok = 0;
        for (int b = 0; b < 6 && !ok; b++) ok = sc_block(&sc, &found);
        if (!ok || found != key) { printf("postest : ÉCHEC offset %+lld\n", (long long)offs[i]); fails++; }
    }
    if (!fails) printf("postest : %zu positions dans le lot, toutes retrouvées\n", sizeof offs / sizeof offs[0]);
    return fails ? 1 : 0;
}

static int test_perm(void) {
    /* bijection exhaustive sur des domaines de tailles variées (puissances de 2 ou non) */
    uint64_t doms[] = {1, 2, 3, 5, 64, 100, 1000, 4096, 65535, 65536, 1000003, 1 << 22};
    for (size_t d = 0; d < sizeof doms / sizeof doms[0]; d++) {
        uint64_t n = doms[d];
        uint8_t *seen = calloc(n, 1);
        for (uint64_t i = 0; i < n; i++) {
            uint64_t p = perm(i, n, 0x0123456789abcdefULL + d);
            if (p >= n || seen[p]) { printf("ÉCHEC dom=%llu\n", (unsigned long long)n); return 1; }
            seen[p] = 1;
        }
        free(seen);
    }
    printf("permutation : bijection OK sur tous les domaines testés\n");
    return 0;
}

static void usage(const char *p) {
    fprintf(stderr,
            "usage : %s [--address A | --h160 H] [--min HEX --max HEX] [--threads N] [--time-limit S]\n"
            "          [--state FICHIER] [--winner FICHIER] [--sub-bits B] [--quiet]\n"
            "        %s selftest | bench [s] | test-perm | h160 <clé> | scan <début> <nb> <h160>\n"
            "        %s fe2test | fe2bench [s] | postest | edgetest | blockhash [n] [début]\n"
            "        %s keydump [n] [début] | h0test [n]\n", p, p, p, p);
}


/* ===== mode micro : latence (chaîne dépendante) et débit (chaînes indépendantes) des opérations ===== */
static volatile uint64_t g_msink;
#define MLOOP(nom, n, k, corps) do { double t0 = now_s(); for (long it = 0; it < (n); it++) { corps } \
    double dt = now_s() - t0; printf("  %-10s %8.2f ns/op  %6.1f cycles/op à 3,6 GHz\n", nom, dt * 1e9 / ((n) * (k)), dt * 3.6e9 / ((n) * (k))); } while (0)
static __attribute__((noinline)) int micro(long n) {
    fe a, b, c, d, e, f, g, h, i2, j2, k2, l2, x, y;
    rnd_fe(a); rnd_fe(b); rnd_fe(c); rnd_fe(d); rnd_fe(e); rnd_fe(f); rnd_fe(g); rnd_fe(h);
    rnd_fe(i2); rnd_fe(j2); rnd_fe(k2); rnd_fe(l2); rnd_fe(x); rnd_fe(y);
    printf("micro : %ld itérations par mesure ; « lat » = chaque op attend la précédente, « deb » = 3 ou 4 chaînes indépendantes ; tout est ramené à une op\n", n);
    MLOOP("mul2 lat", n, 1, fe_mul2(a, a, b, c, c, d););
    MLOOP("mul2 deb", n / 3, 3, fe_mul2(a, a, b, c, c, d); fe_mul2(e, e, f, g, g, h); fe_mul2(i2, i2, j2, k2, k2, l2););
    MLOOP("sqr2 lat", n, 1, fe_sqr2(a, a, c, c););
    MLOOP("sqr2 deb", n / 3, 3, fe_sqr2(a, a, c, c); fe_sqr2(e, e, g, g); fe_sqr2(i2, i2, k2, k2););
    MLOOP("mul1 lat", n, 1, fe_mul(a, a, b););
    MLOOP("mul1 deb", n / 4, 4, fe_mul(a, a, b); fe_mul(c, c, d); fe_mul(e, e, f); fe_mul(g, g, h););
    MLOOP("sub lat", n * 4, 1, fe_sub(a, a, b););
    MLOOP("sub deb", n, 4, fe_sub(a, a, b); fe_sub(c, c, d); fe_sub(e, e, f); fe_sub(g, g, h););
    g_msink = a[0] ^ c[0] ^ e[0] ^ g[0] ^ i2[0] ^ k2[0];
    return 0;
}
/* v7 : le O[0] du chemin rapide doit être identique à celui du hash complet */
static int h0test(long n) {
    uint64_t s = 0x9E3779B97F4A7C15ULL, xs[4][4];
    long bad = 0;
    for (long it = 0; it < n; it++) {
        int par[4];
        for (int l = 0; l < 4; l++) {
            for (int w = 0; w < 4; w++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; xs[l][w] = s; }
            if (it < 4) for (int w = 0; w < 4; w++) xs[l][w] = it & 1 ? ~0ULL : 0; /* cas extrêmes */
            par[l] = (int)((s >> 11) & 1);
        }
        const uint64_t *xp[4] = {xs[0], xs[1], xs[2], xs[3]};
        V A[5], B[5];
        hash160_4x(xp, par, A, 0);
        hash160_4(xp, par, B);
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(A[0], B[K71_H2 ? 2 : 0])) != 0xFFFF) bad++;
    }
    printf("h0test : %ld lots de 4, %ld différence(s)\n", n, bad);
    return bad != 0;
}

#if K71_FZ
/* v15 : chaque O[0] produit par les phases fusionnées == hash160_4x(full=0) de la prod */
static int fztest(int nblocks) {
    static scanner_t sc;
    pkey_t dummy, first = ((pkey_t)1 << 70) | 0x2468ACE13579BDFULL;
    long bad = 0, n = 0;
    memset(sc.tgt, 0xA5, sizeof sc.tgt);
    for (int r = 0; r < 3; r++) {
        sc_init(&sc, first + (pkey_t)r * 0x1000000007ULL);
        for (int b = 0; b < nblocks; b++) {
            sc_block(&sc, &dummy);
            for (int g = 0; g < FZ_NG; g++, n++) {
                const uint64_t *xp[4] = {sc.grp[g].x[0], sc.grp[g].x[1], sc.grp[g].x[2], sc.grp[g].x[3]};
                V O[5]; hash160_4x(xp, sc.grp[g].par, O, 0);
                if (_mm_movemask_epi8(_mm_cmpeq_epi32(O[0], sc.grp[g].O0)) != 0xFFFF) bad++;
            }
        }
    }
    printf("fztest : %ld groupes de 4 clés, %ld écart(s) entre phases fusionnées et hash160 de prod\n", n, bad);
    return bad != 0;
}
#endif
int main(int argc, char **argv) {
    precompute();
    if (argc == 2 && !strcmp(argv[1], "params")) {       /* identifie le binaire mesuré */
        printf("M=%d lot=%d clés, scanner=%zu octets, table iG=%zu octets, FE_ILP=%d\n",
               M, STEP, sizeof(scanner_t), sizeof GX + sizeof GY, FE_ILP);
        return 0;
    }
    if (argc >= 2 && !strcmp(argv[1], "h0test")) return h0test(argc > 2 ? atol(argv[2]) : 1000000);
    if (argc >= 2 && !strcmp(argv[1], "test-perm")) return test_perm();
    if (argc >= 2 && !strcmp(argv[1], "fe2test")) return fe2test();
    if (argc >= 2 && !strcmp(argv[1], "fe2bench")) return fe2bench(argc > 2 ? atof(argv[2]) : 2.0);
    if (argc >= 2 && !strcmp(argv[1], "postest")) return postest();
    if (argc >= 2 && !strcmp(argv[1], "edgetest")) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        return edgetest(argc > 2 ? atoi(argv[2]) : (n > 0 ? (int)n : 1));
    }
    if (argc >= 2 && !strcmp(argv[1], "keydump")) {
        pkey_t f = ((pkey_t)1 << 70) | 0x123456789abcdefULL;
        int nb = argc > 2 ? atoi(argv[2]) : 4;
        if (argc > 3 && parse_key(argv[3], &f)) { fprintf(stderr, "cle invalide\n"); return 2; }
        return keydump(f, nb);
    }
    if (argc >= 2 && !strcmp(argv[1], "blockhash")) {
        pkey_t f = ((pkey_t)1 << 70) | 0x123456789abcdefULL;
        int nb = argc > 2 ? atoi(argv[2]) : 8;
        if (argc > 3 && parse_key(argv[3], &f)) { fprintf(stderr, "cle invalide\n"); return 2; }
        return blockhash(f, nb);
    }
    if (argc >= 2 && !strcmp(argv[1], "selftest")) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        return selftest(n > 0 ? (int)n : 1);
    }
    if (argc == 3 && !strcmp(argv[1], "h160")) {
        pkey_t k; uint8_t h[20]; char s[41];
        if (parse_key(argv[2], &k)) { fprintf(stderr, "clé invalide\n"); return 2; }
        key_h160(k, h); h160_hex(h, s); puts(s);
        return 0;
    }
#if !K71_FZ
    if (argc == 5 && (!strcmp(argv[1], "courbe") || !strcmp(argv[1], "hachage"))) {
        /* diagnostic : même boucle que scan, mais seulement la courbe ou seulement le hachage */
        static scanner_t sc;
        pkey_t first, k; uint8_t h[20];
        char *e; errno = 0;
        uint64_t n = strtoull(argv[3], &e, 10);
        if (parse_key(argv[2], &first) || errno || *e || parse_h160hex(argv[4], h)) { fprintf(stderr, "arguments invalides\n"); return 2; }
        memcpy(sc.tgt, h, 20);
        sc_init(&sc, first);
        int hc = argv[1][0] == 'h';
        if (hc) sc_courbe(&sc, &k);            /* remplit xs une fois */
        double t = now_s();
        uint64_t done = 0;
        while (done < n) { done += STEP; if (hc) sc_hash(&sc, &k); else sc_courbe(&sc, &k); }
        printf("non trouvé (%llu clés, %.2fs) puits %llx\n", (unsigned long long)done, now_s() - t, (unsigned long long)g_sink);
        return 1;
    }
#endif
    if (argc >= 2 && !strcmp(argv[1], "micro")) return micro(argc > 2 ? atol(argv[2]) : 20000000L);
#if K71_FZ
    if (argc >= 2 && !strcmp(argv[1], "fztest")) return fztest(argc > 2 ? atoi(argv[2]) : 20);
#endif
    if (argc == 5 && !strcmp(argv[1], "scan")) {
        static scanner_t sc;
        pkey_t first, k; uint8_t h[20];
        char *e; errno = 0;
        uint64_t n = strtoull(argv[3], &e, 10);
        if (parse_key(argv[2], &first) || errno || *e || parse_h160hex(argv[4], h)) { fprintf(stderr, "arguments invalides\n"); return 2; }
        memcpy(sc.tgt, h, 20);
        sc_init(&sc, first);
        double t = now_s();
        uint64_t done = 0;
        while (done < n) {
            done += STEP;
            if (sc_block(&sc, &k)) {
                char hx[40]; key_to_hex(k, hx);
                printf("TROUVÉ %s en %.2fs\n", hx, now_s() - t);
                return 0;
            }
        }
        printf("non trouvé (%llu clés, %.2fs)\n", (unsigned long long)done, now_s() - t);
        return 1;
    }
    if (argc >= 2 && !strcmp(argv[1], "bench")) {
        static scanner_t sc;
        double secs = argc > 2 ? atof(argv[2]) : 10.0;
        uint64_t r[2] = {0, 0};
        FILE *ur = fopen("/dev/urandom", "rb");
        if (!ur || fread(r, 1, sizeof r, ur) != sizeof r) { fprintf(stderr, "urandom\n"); return 2; }
        fclose(ur);
        pkey_t start = ((pkey_t)1 << 70) | ((((pkey_t)r[1] << 64) | r[0]) & (((pkey_t)1 << 69) - 1)), k = 0;
        /* cible plausible mais introuvable : avec une cible nulle et un résultat inutilisé,
         * le compilateur peut supprimer le hachage (code mort) et le bench ment du simple
         * au double. sink force la consommation du résultat de chaque lot. */
        volatile uint64_t sink = 0;
        memset(sc.tgt, 0xA5, sizeof sc.tgt);
        sc_init(&sc, start);
        uint64_t total = 0;
        double t0 = now_s(), t;
        do {
            for (int i = 0; i < 64; i++) sink += (uint64_t)sc_block(&sc, &k);
            total += 64 * STEP;
            t = now_s() - t0;
        } while (t < secs);
        sink += (uint64_t)k;
        printf("%.0f clés/s sur 1 cœur (%llu clés en %.1fs)\n", total / t, (unsigned long long)total, t);
        return 0;
    }

    /* recherche : défauts = puzzle 71 */
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    cfg_t c = {.sub_bits = 28, .threads = ncpu > 0 ? (int)ncpu : 1, .time_limit = 3540,
               .state = "k71_state.json", .winner = "winner.txt", .label = "1PWo3JeB9jrGwfHDNpdGK54CRas7fsVzXU"};
    const char *addr = c.label, *h160 = NULL;
    c.min = (pkey_t)1 << 70; c.max = ((pkey_t)1 << 71) - 1;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        char *e;
        if (!strcmp(a, "--quiet")) { c.quiet = 1; continue; }
        if (!v) { usage(argv[0]); return 2; }
        i++;
        errno = 0;
        if (!strcmp(a, "--address")) { addr = v; h160 = NULL; }
        else if (!strcmp(a, "--h160")) { h160 = v; addr = NULL; }
        else if (!strcmp(a, "--min")) { if (parse_key(v, &c.min)) { usage(argv[0]); return 2; } }
        else if (!strcmp(a, "--max")) { if (parse_key(v, &c.max)) { usage(argv[0]); return 2; } }
        else if (!strcmp(a, "--threads")) { c.threads = (int)strtol(v, &e, 10); if (*e || errno) { usage(argv[0]); return 2; } }
        else if (!strcmp(a, "--time-limit")) { c.time_limit = strtol(v, &e, 10); if (*e || errno || c.time_limit < 0) { usage(argv[0]); return 2; } }
        else if (!strcmp(a, "--sub-bits")) { c.sub_bits = (int)strtol(v, &e, 10); if (*e || errno) { usage(argv[0]); return 2; } }
        else if (!strcmp(a, "--state")) c.state = v;
        else if (!strcmp(a, "--winner")) c.winner = v;
        else { usage(argv[0]); return 2; }
    }
    if (addr) {
        if (addr_to_h160(addr, c.h160)) { fprintf(stderr, "adresse invalide (P2PKH « 1… » attendue)\n"); return 2; }
        c.label = addr;
    } else {
        if (parse_h160hex(h160, c.h160)) { fprintf(stderr, "hash160 invalide\n"); return 2; }
        c.label = NULL;
    }
    int r = run(&c, NULL);
    return r < 0 ? 1 : 0;
}
