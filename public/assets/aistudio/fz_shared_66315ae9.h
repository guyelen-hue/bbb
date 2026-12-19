/* fz_shared.h — v15 « coupé en 2 » : structures communes à k71.c et fz_parts.c */
#define FZ_NG ((STEP + 3) / 4)              /* groupes de 4 clés par lot (1025) */
#ifndef K71_SCL
#define K71_SCL 0
#endif
typedef struct {
    uint64_t x[4][4];                       /* x des 4 clés */
    int par[4];                             /* parité de y */
    int pad_[4];
    V H[8];                                 /* état SHA-256 (phase 1 -> phase 2) */
    V O0;                                   /* premier mot RIPEMD (filtre) */
} __attribute__((aligned(64))) fz_grp;
typedef struct {
#if K71_SCL
    /* court2 : champs les plus lus en tête (déplacement d'1 octet au lieu de 4) */
    fe cx, cy, fa1, fa2;
    fe dx[M + 1]; fe acc[M + 1]; fe inv[M + 1];
    fe iv1, iv2;
#else
    fe dx[M + 1]; fe acc[M + 1]; fe inv[M + 1];
    fe cx, cy;
    fe iv1, iv2;                            /* chaînes de la passe arrière de l'inversion */
    fe fa1, fa2;                            /* v16 : chaînes de la passe avant (accumulateurs) */
#endif
    pkey_t center;
    uint32_t tgt[5];
    int inv_ok;                             /* inv[] déjà calculé pour le centre courant */
    fz_grp grp[FZ_NG];
} fz_scanner_t;
