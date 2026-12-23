#include <math.h>
#include <stdlib.h>
/* First surface on every ray of a panorama in a floor made of upright boxes.

   B[8*nb], c   boxes: centre x, y, unit vector of the long side, half length, half width, foot and
                top; their class
   Hb[8*nh]     holes in floor and ceiling (the first six numbers)
   O[3*no]      outline of the building as half planes n.x <= d
   HC, Hc       height of the camera and of the ceiling
   ca, sa       cosine and sine of the na directions
   ta           tangent of the angle below the horizon of the nv rows
   D, C         result, na x nv: horizontal distance and class (surfaces.py) */
typedef struct {
    double a, b;
    int k;
} hit;
static int cmp(const void* x, const void* y) {
    double d = ((const hit*)x)->a - ((const hit*)y)->a;
    return d < 0 ? -1 : d > 0;
}
static int span(const double* b, double cx, double sx, double* t0, double* t1) {
    double u = b[2], v = b[3], px = -b[0], py = -b[1];
    double o1 = px * u + py * v, d1 = cx * u + sx * v, o2 = -px * v + py * u, d2 = -cx * v + sx * u,
           lo = 0, hi = 1e9;
    int k;
    for (k = 0; k < 2; k++) {
        double o = k ? o2 : o1, d = k ? d2 : d1, h = b[4 + k];
        if (fabs(d) < 1e-9) {
            if (fabs(o) > h) return 0;
            continue;
        }
        double p = (-h - o) / d, q = (h - o) / d;
        if (p > q) {
            double t = p;
            p = q;
            q = t;
        }
        if (p > lo) lo = p;
        if (q < hi) hi = q;
        if (lo >= hi) return 0;
    }
    *t0 = lo;
    *t1 = hi;
    return hi > 0;
}
void cast(int nb, const double* B, const int* c, int nh, const double* Hb, int no, const double* O,
          double HC, double Hc, int na, const double* ca, const double* sa, int nv,
          const double* ta, float* D, unsigned char* C) {
    hit* L = malloc(sizeof(hit) * (nb + 1));
    double *h0 = malloc(sizeof(double) * (nh + 1)), *h1 = malloc(sizeof(double) * (nh + 1));
    int i, j, v, n, m;
    for (i = 0; i < na; i++) {
        double out = 1e9;
        n = m = 0;
        for (j = 0; j < no; j++) {
            double d = O[3 * j] * ca[i] + O[3 * j + 1] * sa[i];
            if (d > 1e-9 && O[3 * j + 2] / d < out) out = O[3 * j + 2] / d;
        }
        for (j = 0; j < nb; j++) {
            double a, b;
            if (span(B + 8 * j, ca[i], sa[i], &a, &b) && b > 0) {
                L[n].a = a > 0 ? a : 0;
                L[n].b = b;
                L[n++].k = j;
            }
        }
        for (j = 0; j < nh; j++) {
            double a, b;
            if (span(Hb + 8 * j, ca[i], sa[i], &a, &b)) {
                h0[m] = a;
                h1[m++] = b;
            }
        }
        qsort(L, n, sizeof(hit), cmp);
        for (v = 0; v < nv; v++) {
            double s = -ta[v], best = 1e9;
            int cl = 255;
            double g = s < 0 ? -HC / s : s > 0 ? (Hc - HC) / s : 1e9;
            int in = g <= out;
            for (j = 0; j < m; j++)
                if (g >= h0[j] && g <= h1[j]) in = 0;
            if (in) {
                best = g;
                cl = s < 0 ? 4 : 1;
            }
            for (j = 0; j < n && L[j].a < best; j++) {
                const double* b = B + 8 * L[j].k;
                double z = HC + s * L[j].a, t;
                if (L[j].a <= 0) continue;
                if (z >= b[6] && z <= b[7]) {
                    best = L[j].a;
                    cl = c[L[j].k];
                    break;
                }
                if (z > b[7] && s < 0) {
                    t = (b[7] - HC) / s;
                    if (t > L[j].a && t <= L[j].b && t < best) {
                        best = t;
                        cl = c[L[j].k];
                    }
                } else if (z < b[6] && s > 0) {
                    t = (b[6] - HC) / s;
                    if (t > L[j].a && t <= L[j].b && t < best) {
                        best = t;
                        cl = c[L[j].k];
                    }
                }
            }
            D[i * nv + v] = (float)best;
            C[i * nv + v] = (unsigned char)cl;
        }
    }
    free(L);
    free(h0);
    free(h1);
}
