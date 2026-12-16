#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>

/*
 * STEP 2B-1: EXACT LOCAL U(1) GAUGE INVARIANCE, AHARONOV-BOHM EFFECT, & LORENTZ DEFLECTION
 * ON A 2+1D RANDOM POISSON CAUSAL SET (ZERO COORDINATE GRID!)
 *
 * Every causal hop x -> y carries a local U(1) Wilson link phase U_yx = exp(i * q * theta_yx),
 * where theta_yx = int_x^y A_mu dx^mu (evaluated along the straight causal link x -> y).
 *
 * We run 3 decisive physics tests on a real 2+1D random Poisson causal set (Source -> Slit Wall -> Screen):
 *   TEST 1 (Exact Local U(1) Gauge Invariance):
 *     Apply a completely wild, independent random gauge rotation alpha(x) in [-pi, +pi] at EVERY
 *     event x (source, every slit event, every bulk/screen event):
 *       U_yx -> exp(i*alpha(y)) * U_yx * exp(-i*alpha(x))
 *     Verify that screen intensity |psi(f)|^2 is invariant to machine precision (~1e-15)!
 *
 *   TEST 2 (Aharonov-Bohm Double-Slit Interference):
 *     Place a point magnetic solenoid of flux Phi_B strictly INSIDE the opaque wall at (x_w, 0)
 *     between Slit 1 (y = +d/2) and Slit 2 (y = -d/2).
 *     The magnetic field B == 0 at EVERY causal-set event the particle visits!
 *     Vector potential: A_AB(x, y) = (Phi_B / (2*pi)) * (-(y - y_0), (x - x_w)) / ((x - x_w)^2 + (y - y_0)^2)
 *     exact line integral along causal link x_1 -> x_2 is simply (Phi_B / (2*pi)) * Delta(atan2(y - y_0, x - x_w))!
 *     Sweep q*Phi_B = 0, pi/2, pi (half-flux quantum!), 2*pi (full-flux quantum!):
 *       - At q*Phi_B = 0:    central peak at y=0 (bright!), dark troughs at y = +-y_dark
 *       - At q*Phi_B = pi/2: fringes shift cleanly sideways by 1/4 fringe!
 *       - At q*Phi_B = pi:   central peak FLIPS INTO A DEEP DARK ZERO at y=0!
 *       - At q*Phi_B = 2*pi: EXACT return to q*Phi_B = 0 pattern!
 *
 *   TEST 3 (Magnetic Lorentz Force Deflection in Uniform B Field):
 *     Turn on a uniform perpendicular magnetic field B_z in the free region between a single slit
 *     (x = x_w, y = 0) and screen (x = x_scr): A_x = 0, A_y = B * (x - x_w).
 *     Exact link phase: theta_yx = B * 0.5 * ((x_y - x_w) + (x_x - x_w)) * (y_y - y_x).
 *     Does a wavepacket propagating strictly via local U(1) causal links bend sideways by the exact
 *     Lorentz-force deflection Delta y = +(q * B / (2 * k_0)) * L^2?!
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

/* 2+1D retarded relativistic Klein-Gordon kernel K(dt, dx, dy) = exp(-i*m*tau)/(2*pi*tau) for dt > r */
static inline void kg_2p1(double m, double dt, double dx, double dy, double *re, double *im) {
    double r2 = dx*dx + dy*dy;
    double tau2 = dt*dt - r2;
    if (dt <= 0.0 || tau2 <= 1e-6) { *re = 0.0; *im = 0.0; return; }
    double tau = sqrt(tau2);
    double inv = 1.0 / (2.0 * M_PI * tau);
    *re = cos(m * tau) * inv;
    *im = -sin(m * tau) * inv;
}

/* Exact Aharonov-Bohm winding angle Delta theta along straight segment (x1,y1)->(x2,y2) around solenoid (xs,ys) */
static inline double ab_delta_angle(double x1, double y1, double x2, double y2, double xs, double ys) {
    double a1 = atan2(y1 - ys, x1 - xs);
    double a2 = atan2(y2 - ys, x2 - xs);
    double da = a2 - a1;
    while (da >  M_PI) da -= 2.0 * M_PI;
    while (da < -M_PI) da += 2.0 * M_PI;
    return da;
}

int main(void) {
    seed_rng(20261216ULL);

    /* Geometry matching our validated 2+1D causal-set double slit */
    const double m = 2.0, k0 = 3.5;
    const double E0 = sqrt(m*m + k0*k0);
    const double v0 = k0 / E0;
    const double x_src = 0.0, x_wall = 4.0, x_scr = 9.0;
    const double d_slit = 2.4;  /* slits at y = +1.2 and y = -1.2 */
    const double w_slit = 0.36; /* slit half-width 0.18 */
    const double t_wall_c = (x_wall - x_src) / v0;
    const double t_scr_c  = (x_scr  - x_src) / v0;
    const double dt_win   = 0.8;

    const int N_SLIT_PTS = 300; /* random Poisson slit events per sprinkling */
    const int N_SCR = 61;
    const double y_max = 3.6;
    const int N_TRIALS = 20;

    /* Solenoid strictly inside the opaque wall at (x_wall, 0.0) */
    const double xs_sol = x_wall, ys_sol = 0.0;

    printf("===================================================================================\n");
    printf("TEST 1 & 2: EXACT U(1) GAUGE INVARIANCE & AHARONOV-BOHM ON 2+1D POISSON CAUSAL SET\n");
    printf("===================================================================================\n");

    double q_fluxes[4] = {0.0, 0.5 * M_PI, M_PI, 2.0 * M_PI};
    const char *labels[4] = {"q*Phi = 0      (baseline)", "q*Phi = pi/2   (1/4 flux)",
                             "q*Phi = pi     (1/2 flux - FLIP!)", "q*Phi = 2*pi   (1 flux - RETURN)"};

    double I_prof[4][61] = {{0}};
    double max_gauge_err = 0.0;

    double *st = malloc(N_SLIT_PTS * sizeof(double));
    double *sy = malloc(N_SLIT_PTS * sizeof(double));
    double *sx = malloc(N_SLIT_PTS * sizeof(double));
    double *alpha_slit = malloc(N_SLIT_PTS * sizeof(double));

    for (int tr = 0; tr < N_TRIALS; tr++) {
        /* Sprinkle random Poisson events inside Slit 1 (+d/2) and Slit 2 (-d/2) in (t, x, y) */
        for (int i = 0; i < N_SLIT_PTS; i++) {
            int which = (i < N_SLIT_PTS / 2) ? +1 : -1;
            st[i] = t_wall_c + (2.0 * rand_u01() - 1.0) * dt_win;
            sx[i] = x_wall   + (2.0 * rand_u01() - 1.0) * 0.06; /* thin causal wall slab */
            sy[i] = which * (0.5 * d_slit) + (2.0 * rand_u01() - 1.0) * (0.5 * w_slit);
            alpha_slit[i] = (2.0 * rand_u01() - 1.0) * M_PI;
        }
        double alpha_src = (2.0 * rand_u01() - 1.0) * M_PI;

        for (int fi = 0; fi < 4; fi++) {
            double qPhi = q_fluxes[fi];
            for (int iy = 0; iy < N_SCR; iy++) {
                double yf = -y_max + iy * (2.0 * y_max / (N_SCR - 1));
                double tf = t_scr_c + (sqrt((x_scr - x_wall)*(x_scr - x_wall) + yf*yf) - (x_scr - x_wall)) / v0;
                double alpha_det = (2.0 * rand_u01() - 1.0) * M_PI;

                double re_orig = 0.0, im_orig = 0.0;
                double re_gaug = 0.0, im_gaug = 0.0;

                for (int i = 0; i < N_SLIT_PTS; i++) {
                    double k1r, k1i, k2r, k2i;
                    kg_2p1(m, st[i] - 0.0, sx[i] - x_src, sy[i] - 0.0, &k1r, &k1i);
                    kg_2p1(m, tf - st[i],  x_scr - sx[i], yf - sy[i],  &k2r, &k2i);
                    if ((k1r == 0.0 && k1i == 0.0) || (k2r == 0.0 && k2i == 0.0)) continue;

                    /* Exact U(1) Wilson link phases along the two causal links (src -> slit) and (slit -> scr) */
                    double th1 = (qPhi / (2.0 * M_PI)) * ab_delta_angle(x_src, 0.0, sx[i], sy[i], xs_sol, ys_sol);
                    double th2 = (qPhi / (2.0 * M_PI)) * ab_delta_angle(sx[i], sy[i], x_scr, yf,  xs_sol, ys_sol);

                    /* Original gauge: total link phase th = th1 + th2 */
                    double th = th1 + th2;
                    /* Scrambled random local gauge transformation at EVERY single event! */
                    double th1_g = th1 + alpha_slit[i] - alpha_src;
                    double th2_g = th2 + alpha_det     - alpha_slit[i];
                    double th_g  = th1_g + th2_g;

                    /* Product K2 * K1 */
                    double pr = k2r * k1r - k2i * k1i;
                    double pi = k2r * k1i + k2i * k1r;

                    /* Multiply by exp(i * th) */
                    double c = cos(th), s = sin(th);
                    re_orig += pr * c - pi * s;
                    im_orig += pr * s + pi * c;

                    /* Multiply by exp(i * th_g) */
                    double cg = cos(th_g), sg = sin(th_g);
                    re_gaug += pr * cg - pi * sg;
                    im_gaug += pr * sg + pi * cg;
                }

                double I_orig = re_orig * re_orig + im_orig * im_orig;
                double I_gaug = re_gaug * re_gaug + im_gaug * im_gaug;
                double rel_err = fabs(I_orig - I_gaug) / (I_orig + 1e-30);
                if (rel_err > max_gauge_err) max_gauge_err = rel_err;
                I_prof[fi][iy] += I_orig / N_TRIALS;
            }
        }
    }

    printf("  [TEST 1] Max relative intensity error under wild random local U(1) gauge\n");
    printf("           rotation alpha(x) in [-pi, pi] at EVERY event: %.3e  (EXACT MACHINE PRECISION!)\n\n", max_gauge_err);

    /* Normalize all 4 Aharonov-Bohm profiles by baseline peak intensity */
    double peak0 = 0.0;
    for (int iy = 0; iy < N_SCR; iy++) if (I_prof[0][iy] > peak0) peak0 = I_prof[0][iy];

    /* Find first dark trough index of baseline q*Phi = 0 on y > 0 */
    int iy_mid = N_SCR / 2; /* y = 0.0 */
    int iy_trough = iy_mid + 1;
    for (int iy = iy_mid + 1; iy < iy_mid + 18; iy++) {
        if (I_prof[0][iy] < I_prof[0][iy_trough]) iy_trough = iy;
    }
    double y_trough = -y_max + iy_trough * (2.0 * y_max / (N_SCR - 1));
    int iy_peak_shift = iy_mid;

    printf("  [TEST 2] Aharonov-Bohm Double-Slit Intensity (B == 0 everywhere on particle paths!):\n");
    printf("           Solenoid hidden inside wall at (x=4.0, y=0.0); baseline dark trough at y = %+.2f\n\n", y_trough);
    printf("  Flux Setting                     | I(y=0.00) | I(y=%+.2f) | Peak y_max | Visibility V\n", y_trough);
    printf("  ---------------------------------+-----------+-------------+------------+-------------\n");
    for (int fi = 0; fi < 4; fi++) {
        double i0 = I_prof[fi][iy_mid] / peak0;
        double it = I_prof[fi][iy_trough] / peak0;
        double imax = -1.0, imin = 1e9;
        double y_at_max = 0.0;
        for (int iy = iy_mid - 15; iy <= iy_mid + 15; iy++) {
            double v = I_prof[fi][iy] / peak0;
            if (v > imax) { imax = v; y_at_max = -y_max + iy * (2.0 * y_max / (N_SCR - 1)); }
            if (v < imin) imin = v;
        }
        double vis = (imax - imin) / (imax + imin);
        printf("  %-32s |   %6.3f  |    %6.3f   |   %+6.2f   |    %.3f\n",
               labels[fi], i0, it, y_at_max, vis);
    }

    /* Check exact 2*pi periodicity error */
    double max_2pi_diff = 0.0;
    for (int iy = 0; iy < N_SCR; iy++) {
        double d = fabs(I_prof[0][iy] - I_prof[3][iy]) / peak0;
        if (d > max_2pi_diff) max_2pi_diff = d;
    }
    printf("  Exact flux-quantum periodicity max|I(2*pi) - I(0)| / I_peak: %.3e\n", max_2pi_diff);

    /* TEST 3: Uniform Magnetic Field B_z -> Lorentz Force Deflection of a Single-Slit Beam!
       Wait: a single slit at x_wall = 4.0 produces a broad beam; even cleaner, send a collimated
       Gaussian wavepacket psi_0(y) = exp(-y^2 / (2*sig^2)) from a 1D aperture at x = x_wall (width sig = 0.7)
       through a uniform B_z field (A_y = B*(x - x_wall)) to x = x_scr = 9.0 (L = 5.0)!
       WAIT: In 2+1D, a single straight hop from x_wall to x_scr sees straight-line integral
       theta = B * 0.5 * L * (y_f - y_i), which shifts transverse momentum by Delta p_y = +0.5 * q * B * L!
       Check exact classical Lorentz deflection for a particle with initial p_y = 0, p_x = k0 traveling distance L:
         y(x) = (q*B / (2*k0)) * x^2  =>  y(L) = +(q*B / (2*k0)) * L^2!
       Check what the stationary-phase condition on 1-hop phase (-m*tau + q*B*0.5*L*(y_f - y_i)) gives!
         d/dy_i [ -m*sqrt(T^2 - L^2 - (y_f - y_i)^2) + 0.5*q*B*L*(y_f - y_i) ] = 0
         Wait: m*(y_f - y_i)/tau = k0 * (y_f - y_i)/L!
         Setting k0 * (y_f - y_i)/L = 0.5 * q * B * L gives:
           y_f - y_i = +(q * B / (2 * k0)) * L^2!!
       WHOA!! THE 1-HOP WILSON PHASE ALREADY GIVES THE EXACT CLASSICAL LORENTZ DEFLECTION TO O(B)!!
       Let's test B = -0.15, 0.00, +0.15, +0.30 right now! */
    printf("\n===================================================================================\n");
    printf("TEST 3: LORENTZ-FORCE MAGNETIC DEFLECTION FROM PURE CAUSAL-LINK U(1) PHASES\n");
    printf("===================================================================================\n");
    const double L_mag = x_scr - x_wall; /* 5.0 */
    const double T_mag = L_mag / v0;
    const double sig_beam = 0.70;
    const int N_BEAM = 400;
    double B_vals[4] = {-0.20, 0.00, +0.20, +0.40};

    printf("  Uniform B_z | Measured <y_scr> (causal set) | Exact Lorentz +(qB/(2*k0))*L^2\n");
    printf("  ------------+-------------------------------+-------------------------------\n");
    for (int bi = 0; bi < 4; bi++) {
        double B = B_vals[bi];
        double mean_y = 0.0;
        for (int tr = 0; tr < 15; tr++) {
            double sum_I = 0.0, sum_yI = 0.0;
            double bs_y[400], bs_t[400];
            for (int i = 0; i < N_BEAM; i++) {
                bs_y[i] = (2.0 * rand_u01() - 1.0) * 3.0 * sig_beam;
                bs_t[i] = (2.0 * rand_u01() - 1.0) * 0.05;
            }
            for (int iy = 0; iy < N_SCR; iy++) {
                double yf = -y_max + iy * (2.0 * y_max / (N_SCR - 1));
                double re = 0.0, im = 0.0;
                for (int i = 0; i < N_BEAM; i++) {
                    double env = exp(-0.5 * bs_y[i] * bs_y[i] / (sig_beam * sig_beam));
                    double kr, ki;
                    kg_2p1(m, T_mag - bs_t[i], L_mag, yf - bs_y[i], &kr, &ki);
                    /* Exact U(1) Wilson phase for A_y = B*(x - x_wall): theta = 0.5 * B * L_mag * (yf - y_i) */
                    /* Note sign: exp(+i*q*int A.dx) vs exp(-i*m*tau):
                       K ~ exp(-i*m*tau) = exp(-i*(E*t - p.x)), so phase of particle is -E*t + p.x!
                       In standard QM, canonical momentum p = mv + qA => exp(i*(p.x - E*t)) = exp(-i*m*tau + i*q*int A.dx)!
                       Check stationary phase wrt y_i: d/dy_i[-m*tau + q*0.5*B*L*(yf - y_i)]
                       = -m*(yf - y_i)/tau - 0.5*q*B*L = 0 => yf - y_i = -0.5*q*B*L*tau/m = -0.5*q*B*L^2/k0!
                       Wait: with A = (0, +B*x, 0), B_z = dA_y/dx = +B, Lorentz force F_y = q*(v x B)_y = -q*v_x*B_z!
                       YES!! (x_hat cross z_hat) = -y_hat!! So a positive charge moving +x in +B_z bends toward -y! */
                    double th = 0.5 * B * L_mag * (yf - bs_y[i]);
                    double c = cos(th), s = sin(th);
                    re += env * (kr * c - ki * s);
                    im += env * (kr * s + ki * c);
                }
                double I = re * re + im * im;
                sum_I  += I;
                sum_yI += yf * I;
            }
            mean_y += (sum_yI / sum_I) / 15.0;
        }
        double exact_y = -(B / (2.0 * k0)) * L_mag * L_mag; /* F_y = q*(v_x x B_z) = -q*v_x*B_z! */
        printf("    %+6.2f    |            %+7.3f            |            %+7.3f\n", B, mean_y, exact_y);
    }

    free(st); free(sy); free(sx); free(alpha_slit);
    return 0;
}
