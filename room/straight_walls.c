#include <math.h>
#include <stdlib.h>
/* Cheapest closed sequence of walls over N directions (see straight_walls.py).

   E[N*S]     cost of wall s in direction i
   R[N*S]     distance of wall s on the ray between the directions i and i+1, 1e12 if not reached
   U[2N]      unit vector of that ray
   A[2S], c   normal and offset of every wall
   sg         sense in which the directions turn
   g[S], rel  group of the wall; 0 walls that face each other, 1 parallel, 2 others
   en[S]      cost of every stretch of a wall that is not parallel to the main directions
   lam        cost of a corner
   wh         cost of a square metre of unseen floor

   One corner is needed where two walls are equally far on a ray. Otherwise the nearer wall ends
   there, and the space behind it, which the camera cannot see, is closed at right angles: two
   corners between parallel walls (ks more if the step is smaller than the error of the distance,
   j0 or the share j1), three between others. A nearer wall that has to be followed back on its rear
   side needs three and two. */
void dp(int N, int S, int turns, const double* E, const double* R, const double* U, const double* A,
        const double* c, double sg, const int* g, const int* rel, int ng, double lam, double wh,
        double j0, double j1, double ks, const double* en, int* z) {
    int n3 = turns * N, k, a, b;
    int* F = malloc(sizeof(int) * (size_t)n3 * S);
    double *V = malloc(sizeof(double) * S), *W = malloc(sizeof(double) * S),
           *cr = malloc(sizeof(double) * S), *tr = malloc(sizeof(double) * S),
           *X = malloc(sizeof(double) * 2 * (size_t)S * S);
    for (a = 0; a < S; a++)
        for (b = 0; b < S; b++) {
            double d = A[2 * a] * A[2 * b + 1] - A[2 * a + 1] * A[2 * b];
            double* x = X + 2 * ((size_t)a * S + b);
            if (fabs(d) < .05) {
                x[0] = x[1] = 0;
                continue;
            }
            x[0] = (c[a] * A[2 * b + 1] - c[b] * A[2 * a + 1]) / d;
            x[1] = (A[2 * a] * c[b] - A[2 * b] * c[a]) / d;
        }
    for (a = 0; a < S; a++) V[a] = E[a];
    for (k = 1; k < n3; k++) {
        int i = (k - 1) % N;
        const double *r = R + (size_t)i * S, *e = E + (size_t)(k % N) * S;
        int* f = F + (size_t)k * S;
        double ux = U[2 * i], uy = U[2 * i + 1];
        for (a = 0; a < S; a++) {
            cr[a] = sg * (ux * A[2 * a + 1] - uy * A[2 * a]);
            tr[a] = .5 * wh * fabs(cr[a] * (ux * A[2 * a] + uy * A[2 * a + 1]));
        }
        for (b = 0; b < S; b++) {
            double best = V[b], rb = r[b], eb = en[b];
            int ib = b;
            const int* q = rel + g[b];
            if (rb < 1e9)
                for (a = 0; a < S; a++) {
                    double va = V[a] + eb;
                    if (va + lam >= best) continue;
                    int t = q[g[a] * ng];
                    if (!t) continue;
                    double ra = r[a];
                    if (ra > 1e9) continue;
                    double j = fabs(ra - rb), w;
                    int first = ra <= rb, hid; /* first: the nearer wall comes first, the unseen
                                                  side is that of the smaller directions */
                    if (t == 1) {
                        hid = first ? cr[a] < 0 : cr[b] > 0;
                        w = (hid ? 2 : 3) * lam +
                            (j < fmax(j0, j1 * (first ? ra : rb)) ? ks * lam : 0) +
                            j * j * tr[first ? a : b];
                    } else if (j < fmax(j0, j1 * (first ? ra : rb)))
                        w = lam;
                    else {
                        const double* x = X + 2 * ((size_t)a * S + b);
                        double s = sg * (ux * x[1] - uy * x[0]);
                        hid = first ? s < 0 : s > 0;
                        w = (hid ? 2 : 3) * lam + j * j * tr[first ? a : b];
                    }
                    if (va + w < best) {
                        best = va + w;
                        ib = a;
                    }
                }
            W[b] = best + e[b];
            f[b] = ib;
        }
        double* x = V;
        V = W;
        W = x;
    }
    int s = 0;
    for (a = 1; a < S; a++)
        if (V[a] < V[s]) s = a;
    int m = (turns / 2) * N;
    for (k = n3 - 1; k >= 0; k--) {
        if (k >= m && k < m + N) z[k - m] = s;
        if (k) s = F[(size_t)k * S + s];
    }
    free(F);
    free(V);
    free(W);
    free(cr);
    free(tr);
    free(X);
}
