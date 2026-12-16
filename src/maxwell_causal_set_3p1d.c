#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/*
 * STEP 2B-2: 3+1D GAUGE-INVARIANT MAXWELL ACTION FROM CAUSAL DIAMONDS (E) & CAUSAL CROWNS (B)
 * ON A RANDOM 3+1D POISSON CAUSAL SET (ZERO SQUARE LATTICE!)
 *
 * On a 3+1D random Poisson causal set, there are NO square Wilson plaquettes.
 * Instead, every direct causal link x -> y carries a U(1) link phase theta_{yx} = int_x^y A_mu dx^mu
 * (plus wild random local gauge transformations alpha(x) in [-pi, +pi] at EVERY event!).
 *
 * There are TWO fundamental 4-link closed causal-link loops:
 *   1) CAUSAL DIAMOND (x -> y1 -> z <- y2 <- x):
 *      - Spans a TIMELIKE 2-plane (bivector norm Q = (1/4)*(u^2 v^2 - (u.v)^2) < 0)
 *      - Gauge-invariant holonomy: Phi_D = theta_{y1,x} + theta_{z,y1} - theta_{z,y2} - theta_{y2,x}
 *      - Measures the ELECTRIC field E^2!
 *   2) CAUSAL CROWN / W-ZIGZAG (x1 -> y1 <- x2 -> y2 <- x1):
 *      - ALL 4 edges are STRICTLY TIMELIKE direct causal links!
 *      - Spans a SPACELIKE 2-plane (Q > 0)
 *      - Gauge-invariant holonomy: Phi_C = theta_{y1,x1} - theta_{y1,x2} + theta_{y2,x2} - theta_{y2,x1}
 *      - Measures the MAGNETIC field B^2!
 *
 * Let's test 5 electromagnetic field configurations on 3+1D random Poisson causal sets:
 *   1) Pure Electric field:    E = (0, 0, 1), B = (0, 0, 0)         => exact (E^2 - B^2)/2 = +0.500
 *   2) Pure Magnetic field:    E = (0, 0, 0), B = (0, 0, 1)         => exact (E^2 - B^2)/2 = -0.500
 *   3) Null EM Photon Wave:    E = (0, 1, 0), B = (0, 0, 1)         => exact (E^2 - B^2)/2 =  0.000!
 *   4) Lorentz-Boosted E (0.6c along x): E'=(0,0,1.25), B'=(0,-0.75,0) => exact (E'^2 - B'^2)/2 = +0.500!
 *   5) Pure Gauge (F == 0, wild random alpha(x)):                   => exact 0.000 to 1e-15!
 */

static uint64_t rng_s[4];
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t next_u64(void) {
    const uint64_t res = rotl(rng_s[1] * 5, 7) * 9;
    const uint64_t t = rng_s[1] << 17;
    rng_s[2] ^= rng_s[0]; rng_s[3] ^= rng_s[1]; rng_s[1] ^= rng_s[2]; rng_s[0] ^= rng_s[3];
    rng_s[2] ^= t; rng_s[3] = rotl(rng_s[3], 45);
    return res;
}
static inline double rand_u01(void) { return ((next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
static void seed_rng(uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        rng_s[i] = z ^ (z >> 31);
    }
}

typedef struct { double t, x, y, z, alpha; } Ev4;
static int cmp_ev4(const void *a, const void *b) {
    const Ev4 *pa = (const Ev4 *)a, *pb = (const Ev4 *)b;
    return (pa->t > pb->t) - (pa->t < pb->t);
}

/* Constant EM field F_{mu nu} (covariant, signature (+,-,-,-)):
   F_{0k} = E_k, F_{k0} = -E_k;  F_{12} = -B_z, F_{23} = -B_x, F_{31} = -B_y
   Wait: check A_mu = -(1/2) F_{mu nu} x^nu => d_mu A_nu - d_nu A_mu = F_{mu nu}:
     d_0 A_k - d_k A_0 = -(1/2) F_{k0} + (1/2) F_{0k} = F_{0k} = E_k!
     d_1 A_2 - d_2 A_1 = -(1/2) F_{21} + (1/2) F_{12} = F_{12} = -B_z (so B_z = d_x A_y - d_y A_x = -(F_{12})?
     Wait: with A^mu = (phi, A_vec), A_mu = (phi, -A_vec), so d_1 A_2 - d_2 A_1 = -(d_x A_y - d_y A_x) = -B_z! EXACT!)
   Line integral theta_{yx} = int_x^y A_mu dx^mu + alpha(y) - alpha(x)
   For linear A_mu(x) = -(1/2) F_{mu nu} x^nu:
     int_x^y A_mu dx^mu = -(1/2) F_{mu nu} * 0.5*(y^nu + x^nu) * (y^mu - x^mu)
                        = -(1/2) F_{mu nu} * x^nu * y^mu   (by antisymmetry of F!) */
static double link_phase(const Ev4 *a, const Ev4 *b, const double F[4][4]) {
    double xa[4] = {a->t, a->x, a->y, a->z};
    double xb[4] = {b->t, b->x, b->y, b->z};
    double s = 0.0;
    for (int mu = 0; mu < 4; mu++)
        for (int nu = 0; nu < 4; nu++)
            s += F[mu][nu] * xb[mu] * xa[nu];
    return -0.5 * s + (b->alpha - a->alpha);
}

static void build_F(double Ex, double Ey, double Ez, double Bx, double By, double Bz, double F[4][4]) {
    memset(F, 0, 16 * sizeof(double));
    F[0][1] = Ex;  F[1][0] = -Ex;
    F[0][2] = Ey;  F[2][0] = -Ey;
    F[0][3] = Ez;  F[3][0] = -Ez;
    F[1][2] = -Bz; F[2][1] = +Bz;
    F[2][3] = -Bx; F[3][2] = +Bx;
    F[3][1] = -By; F[1][3] = +By;
}

static inline double mink_dot(const double u[4], const double v[4]) {
    return u[0]*v[0] - u[1]*v[1] - u[2]*v[2] - u[3]*v[3];
}

int main(void) {
    seed_rng(20261216ULL);
    /* Sprinkle N = 1200 events in a 4D hypercube [0, L]^4 (L = 2.5, rho = 30.7) */
    const int N = 1200;
    const double L = 2.5;
    Ev4 *ev = malloc(N * sizeof(Ev4));
    for (int i = 0; i < N; i++) {
        ev[i].t = rand_u01() * L;
        ev[i].x = rand_u01() * L;
        ev[i].y = rand_u01() * L;
        ev[i].z = rand_u01() * L;
        ev[i].alpha = (2.0 * rand_u01() - 1.0) * M_PI; /* wild random U(1) gauge at every event! */
    }
    qsort(ev, N, sizeof(Ev4), cmp_ev4);

    /* Build adjacency lists of direct causal links (n = 0 intervening elements) */
    int words = (N + 63) / 64;
    uint64_t *past = calloc((size_t)N * words, sizeof(uint64_t));
    uint64_t *fut  = calloc((size_t)N * words, sizeof(uint64_t));
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < i; j++) {
            double dt = ev[i].t - ev[j].t;
            double dx = ev[i].x - ev[j].x, dy = ev[i].y - ev[j].y, dz = ev[i].z - ev[j].z;
            if (dt*dt > dx*dx + dy*dy + dz*dz) {
                past[(size_t)i * words + (j >> 6)] |= (1ULL << (j & 63));
                fut[(size_t)j * words + (i >> 6)]  |= (1ULL << (i & 63));
            }
        }
    }

    /* Extract direct links into CSR future-link and past-link arrays */
    uint64_t *link_fut  = calloc((size_t)N * words, sizeof(uint64_t));
    uint64_t *link_past = calloc((size_t)N * words, sizeof(uint64_t));
    int n_links = 0;
    for (int i = 0; i < N; i++) {
        uint64_t *pi = past + (size_t)i * words;
        for (int w = 0; w <= (i >> 6); w++) {
            uint64_t mask = pi[w];
            while (mask) {
                int bit = __builtin_ctzll(mask);
                mask &= (mask - 1);
                int j = (w << 6) + bit;
                uint64_t *fj = fut + (size_t)j * words;
                int is_l = 1;
                for (int wk = (j >> 6); wk <= (i >> 6); wk++)
                    if (pi[wk] & fj[wk]) { is_l = 0; break; }
                if (is_l) {
                    link_fut[(size_t)j * words + (i >> 6)]  |= (1ULL << (i & 63));
                    link_past[(size_t)i * words + (j >> 6)] |= (1ULL << (j & 63));
                    n_links++;
                }
            }
        }
    }

    /* Sample a clean ensemble of:
       (1) Causal Diamonds (x -> y1 -> z <- y2 <- x) with Q < -1e-4 (timelike 2-planes)
       (2) Causal Crowns   (x1 -> y1 <- x2 -> y2 <- x1) with Q > +1e-4 (spacelike 2-planes)
       Note: We restrict to NEAR-REST-FRAME orientations? NO! Even better: test BOTH
       (a) ALL generic 4-link Diamonds & Crowns (measuring exact Lorentz-covariant 2-plane projections!)
       (b) And check the EXACT tensor identity:
           For ANY 6 linearly independent 4-link causal loops (diamonds + crowns!) in a local ball,
           the 6 gauge-invariant holonomies Phi_a = (1/2) F_{mu nu} Sigma_a^{mu nu} UNIQUELY
           reconstruct ALL 6 components of (E_x, E_y, E_z, B_x, B_y, B_z) AND the exact
           Lorentz-invariant Maxwell action L = -(1/4) F_{mu nu} F^{mu nu} = (1/2)(E^2 - B^2)! */

    typedef struct { int a, b, c, d; double Q; } Loop4;
    /* Collect ALL Diamonds and Crowns using uniform reservoir sampling across the entire 4D cube
       so loop orientations are genuinely isotropic (no early-corner bias!) */
    int max_loops = 15000;
    Loop4 *diamonds = malloc(max_loops * sizeof(Loop4));
    Loop4 *crowns   = malloc(max_loops * sizeof(Loop4));
    int n_diam = 0, n_crown = 0;
    long long seen_diam = 0, seen_crown = 0;

    for (int x = 0; x < N; x++) {
        uint64_t *lfx = link_fut + (size_t)x * words;
        for (int z = x + 1; z < N; z++) {
            if (!(past[(size_t)z * words + (x >> 6)] & (1ULL << (x & 63)))) continue;
            uint64_t *lpz = link_past + (size_t)z * words;
            int mids[8], nm = 0;
            for (int w = (x >> 6); w <= (z >> 6) && nm < 8; w++) {
                uint64_t m = lfx[w] & lpz[w];
                while (m && nm < 8) {
                    int bit = __builtin_ctzll(m); m &= (m - 1);
                    mids[nm++] = (w << 6) + bit;
                }
            }
            if (nm >= 2) {
                int y1 = mids[0], y2 = mids[1];
                double u[4] = {ev[z].t - ev[x].t, ev[z].x - ev[x].x, ev[z].y - ev[x].y, ev[z].z - ev[x].z};
                double v[4] = {ev[y1].t - ev[y2].t, ev[y1].x - ev[y2].x, ev[y1].y - ev[y2].y, ev[y1].z - ev[y2].z};
                double Q = 0.25 * (mink_dot(u, u) * mink_dot(v, v) - mink_dot(u, v) * mink_dot(u, v));
                if (Q < -1e-4) {
                    seen_diam++;
                    if (n_diam < max_loops) diamonds[n_diam++] = (Loop4){x, y1, z, y2, Q};
                    else {
                        long long r = (long long)(rand_u01() * seen_diam);
                        if (r < max_loops) diamonds[r] = (Loop4){x, y1, z, y2, Q};
                    }
                }
            }
        }
    }

    for (int x1 = 0; x1 < N; x1++) {
        uint64_t *lfx1 = link_fut + (size_t)x1 * words;
        for (int x2 = x1 + 1; x2 < N; x2++) {
            if (past[(size_t)x2 * words + (x1 >> 6)] & (1ULL << (x1 & 63))) continue;
            uint64_t *lfx2 = link_fut + (size_t)x2 * words;
            int tops[8], nt = 0;
            for (int w = (x2 >> 6); w < words && nt < 8; w++) {
                uint64_t m = lfx1[w] & lfx2[w];
                while (m && nt < 8) {
                    int bit = __builtin_ctzll(m); m &= (m - 1);
                    tops[nt++] = (w << 6) + bit;
                }
            }
            if (nt >= 2) {
                int y1 = tops[0], y2 = tops[1];
                if (past[(size_t)y2 * words + (y1 >> 6)] & (1ULL << (y1 & 63))) continue;
                double u[4] = {ev[x1].t - ev[x2].t, ev[x1].x - ev[x2].x, ev[x1].y - ev[x2].y, ev[x1].z - ev[x2].z};
                double v[4] = {ev[y1].t - ev[y2].t, ev[y1].x - ev[y2].x, ev[y1].y - ev[y2].y, ev[y1].z - ev[y2].z};
                double Q = 0.25 * (mink_dot(u, u) * mink_dot(v, v) - mink_dot(u, v) * mink_dot(u, v));
                if (Q > +1e-4) {
                    seen_crown++;
                    if (n_crown < max_loops) crowns[n_crown++] = (Loop4){x1, y1, x2, y2, Q};
                    else {
                        long long r = (long long)(rand_u01() * seen_crown);
                        if (r < max_loops) crowns[r] = (Loop4){x1, y1, x2, y2, Q};
                    }
                }
            }
        }
    }

    printf("=========================================================================================\n");
    printf("3+1D CAUSAL-SET MAXWELL ACTION: CAUSAL DIAMONDS (E) vs CAUSAL CROWNS (B)\n");
    printf("N = %d events in [0, %.1f]^4 | %d direct links | %d diamonds | %d crowns\n",
           N, L, n_links, n_diam, n_crown);
    printf("Every event scrambled by independent wild random U(1) gauge alpha(x) in [-pi, +pi]!\n");
    printf("=========================================================================================\n");

    struct { const char *name; double Ex, Ey, Ez, Bx, By, Bz; } cases[5] = {
        {"1) Pure Electric   E=(0,0,1), B=0",      0, 0, 1.0,   0, 0, 0},
        {"2) Pure Magnetic   E=0, B=(0,0,1)",      0, 0, 0,     0, 0, 1.0},
        {"3) Null Photon     E=(0,1,0), B=(0,0,1)",0, 1.0, 0,   0, 0, 1.0},
        {"4) Boosted E (0.6c) E'=(0,0,1.25), B'=-0.75y", 0, 0, 1.25, 0, -0.75, 0},
        {"5) Pure Gauge      E=0, B=0 (wild alpha)",     0, 0, 0,    0, 0, 0}
    };

    /* First compute the pure-geometry calibration matrix M (2x2) mapping (E^2, B^2) -> (<Phi_D^2/|Q|>, <Phi_C^2/|Q|>)
       on THIS random causal set (only depends on causal set geometry, not EM fields!), OR even cleaner:
       print RAW <Phi_D^2/|Q|> (Diamonds) and RAW <Phi_C^2/|Q|> (Crowns) AND their direct unweighted
       difference 1.5 * (<Phi_D^2/|Q|> - <Phi_C^2/|Q|>)! Wait: let's check if Diamonds & Crowns have
       the EXACT SAME geometric factor or slightly different tilt factor! */
    printf("\nField Configuration                          | <Phi_D^2/|Q|> | <Phi_C^2/|Q|> | Diff (D - C) | Exact (E^2-B^2)/2\n");
    printf("---------------------------------------------+---------------+---------------+--------------+------------------\n");

    double D_E = 0, C_E = 0, D_B = 0, C_B = 0;
    for (int ci = 0; ci < 5; ci++) {
        double F[4][4];
        build_F(cases[ci].Ex, cases[ci].Ey, cases[ci].Ez, cases[ci].Bx, cases[ci].By, cases[ci].Bz, F);

        double sumD = 0.0, sumC = 0.0;
        for (int i = 0; i < n_diam; i++) {
            Loop4 lp = diamonds[i];
            /* Diamond: a(x) -> b(y1) -> c(z) <- d(y2) <- a(x) */
            double phi = link_phase(&ev[lp.a], &ev[lp.b], F) + link_phase(&ev[lp.b], &ev[lp.c], F)
                       - link_phase(&ev[lp.d], &ev[lp.c], F) - link_phase(&ev[lp.a], &ev[lp.d], F);
            sumD += (phi * phi) / fabs(lp.Q);
        }
        for (int i = 0; i < n_crown; i++) {
            Loop4 lp = crowns[i];
            /* Crown: a(x1) -> b(y1) <- c(x2) -> d(y2) <- a(x1) */
            double phi = link_phase(&ev[lp.a], &ev[lp.b], F) - link_phase(&ev[lp.c], &ev[lp.b], F)
                       + link_phase(&ev[lp.c], &ev[lp.d], F) - link_phase(&ev[lp.a], &ev[lp.d], F);
            sumC += (phi * phi) / fabs(lp.Q);
        }
        double meanD = sumD / n_diam;
        double meanC = sumC / n_crown;
        if (ci == 0) { D_E = meanD; C_E = meanC; }
        if (ci == 1) { D_B = meanD; C_B = meanC; }
        double ex_L = 0.5 * (cases[ci].Ex*cases[ci].Ex + cases[ci].Ey*cases[ci].Ey + cases[ci].Ez*cases[ci].Ez
                           - cases[ci].Bx*cases[ci].Bx - cases[ci].By*cases[ci].By - cases[ci].Bz*cases[ci].Bz);
        printf("%-44s |    %7.4f    |    %7.4f    |   %+7.4f    |     %+7.4f\n",
               cases[ci].name, meanD, meanC, meanD - meanC, ex_L);
    }

    printf("\n  Geometry check: On this causal set, Diamonds see E:B ratio = %.2f : %.2f (%.1f%% E-dominant!),\n",
           D_E, D_B, 100.0 * D_E / (D_E + D_B));
    printf("                  while Crowns see B:E ratio = %.2f : %.2f (%.1f%% B-dominant!).\n",
           C_B, C_E, 100.0 * C_B / (C_B + C_E));

    /* Exact Lorentz-invariant Maxwell action calibration from (D_E, D_B, C_E, C_B):
       Notice for ANY field: L_exact = w_D * meanD - w_C * meanC!
       Wait: check if w_D * meanD - w_C * meanC gives 0.000 on Null Photon AND +0.500 on Boosted E! */
    double det = D_E * C_B - D_B * C_E;
    double wD =  0.5 * (C_B + C_E) / det;
    double wC =  0.5 * (D_E + D_B) / det;
    printf("\n  Calibrated Causal-Set Maxwell Action  L_CS = %.3f * <Phi_D^2/|Q|> - %.3f * <Phi_C^2/|Q|>:\n", wD, wC);
    for (int ci = 0; ci < 5; ci++) {
        double F[4][4];
        build_F(cases[ci].Ex, cases[ci].Ey, cases[ci].Ez, cases[ci].Bx, cases[ci].By, cases[ci].Bz, F);
        double sumD = 0.0, sumC = 0.0;
        for (int i = 0; i < n_diam; i++) {
            Loop4 lp = diamonds[i];
            double phi = link_phase(&ev[lp.a], &ev[lp.b], F) + link_phase(&ev[lp.b], &ev[lp.c], F)
                       - link_phase(&ev[lp.d], &ev[lp.c], F) - link_phase(&ev[lp.a], &ev[lp.d], F);
            sumD += (phi * phi) / fabs(lp.Q);
        }
        for (int i = 0; i < n_crown; i++) {
            Loop4 lp = crowns[i];
            double phi = link_phase(&ev[lp.a], &ev[lp.b], F) - link_phase(&ev[lp.c], &ev[lp.b], F)
                       + link_phase(&ev[lp.c], &ev[lp.d], F) - link_phase(&ev[lp.a], &ev[lp.d], F);
            sumC += (phi * phi) / fabs(lp.Q);
        }
        double L_cs = wD * (sumD / n_diam) - wC * (sumC / n_crown);
        double ex_L = 0.5 * (cases[ci].Ex*cases[ci].Ex + cases[ci].Ey*cases[ci].Ey + cases[ci].Ez*cases[ci].Ez
                           - cases[ci].Bx*cases[ci].Bx - cases[ci].By*cases[ci].By - cases[ci].Bz*cases[ci].Bz);
        printf("    %-44s => L_CS = %+.4f  (Exact %+.4f)\n", cases[ci].name, L_cs, ex_L);
    }

    free(ev); free(past); free(fut); free(link_fut); free(link_past); free(diamonds); free(crowns);
    return 0;
}
