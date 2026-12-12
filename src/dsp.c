#include "dsp.h"

#include <math.h>

static const float PI_F = 3.14159265358979323846f;
static const float FMIN = 40.0f;
static const float FLOOR_DB = -70.0f;
static const float CEIL_DB = -5.0f;
static const float EPS = 1e-9f;

static cpx c_add(cpx a, cpx b) { return (cpx){a.re + b.re, a.im + b.im}; }
static cpx c_sub(cpx a, cpx b) { return (cpx){a.re - b.re, a.im - b.im}; }
static cpx c_mul(cpx a, cpx b) {
    return (cpx){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

static unsigned bitrev(unsigned x, int log2n) {
    unsigned r = 0;
    for (int i = 0; i < log2n; i++) {
        r = (r << 1) | (x & 1u);
        x >>= 1u;
    }
    return r;
}

void dsp_fft(cpx *a, int n) {
    int log2n = 0;
    for (int t = n; t > 1; t >>= 1) log2n++;

    for (unsigned i = 0; i < (unsigned)n; i++) {
        unsigned j = bitrev(i, log2n);
        if (j > i) {
            cpx tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
        }
    }

    for (int len = 2; len <= n; len <<= 1) {
        float ang = -2.0f * PI_F / (float)len;
        cpx wlen = {cosf(ang), sinf(ang)};
        for (int i = 0; i < n; i += len) {
            cpx w = {1.0f, 0.0f};
            for (int j = 0; j < len / 2; j++) {
                cpx u = a[i + j];
                cpx v = c_mul(a[i + j + len / 2], w);
                a[i + j] = c_add(u, v);
                a[i + j + len / 2] = c_sub(u, v);
                w = c_mul(w, wlen);
            }
        }
    }
}

void dsp_hann(float *w, int n) {
    for (int i = 0; i < n; i++)
        w[i] = 0.5f - 0.5f * cosf(2.0f * PI_F * (float)i / (float)(n - 1));
}

static float power(cpx c) { return c.re * c.re + c.im * c.im; }

static float to_level(float p) {
    float v = (10.0f * log10f(p + EPS) - FLOOR_DB) / (CEIL_DB - FLOOR_DB);
    return v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v;
}

void dsp_bands(const cpx *spec, int n, unsigned rate, float *bars, int cols) {
    int top = n / 2 - 1;
    float fmax = (float)rate * 0.5f * 0.95f;
    /* Peak bin magnitude of a full-scale sine under a Hann window (0 dB). */
    float ref = (float)(n - 1) / 4.0f;

    for (int x = 0; x < cols; x++) {
        float f0 = FMIN * powf(fmax / FMIN, (float)x / (float)cols);
        float f1 = FMIN * powf(fmax / FMIN, (float)(x + 1) / (float)cols);

        float binw = (float)rate / (float)n;
        float p;
        if (f1 - f0 < binw) {
            /* Narrower than one bin: interpolate at the column's centre. */
            float pos = sqrtf(f0 * f1) / binw;
            int k = (int)pos;
            if (k < 1) k = 1;
            if (k > top - 1) k = top - 1;
            float t = pos - (float)k;
            if (t < 0.0f) t = 0.0f;
            p = power(spec[k]) * (1.0f - t) + power(spec[k + 1]) * t;
        } else {
            int b0 = (int)floorf(f0 / binw);
            int b1 = (int)ceilf(f1 / binw);
            if (b0 < 1) b0 = 1;
            if (b1 > top) b1 = top;

            float acc = 0.0f;
            for (int k = b0; k <= b1; k++) acc += power(spec[k]);
            p = acc / (float)(b1 - b0 + 1);
        }
        bars[x] = to_level(p / (ref * ref));
    }
}

void dsp_levels(const float *x, int n, float *peak_db, float *rms_db) {
    float peak = 0.0f, sum = 0.0f;
    for (int i = 0; i < n; i++) {
        float v = fabsf(x[i]);
        if (v > peak) peak = v;
        sum += v * v;
    }
    *peak_db = 20.0f * log10f(peak + EPS);
    *rms_db = 10.0f * log10f(sum / (float)n + EPS);
}

float dsp_dominant_hz(const cpx *spec, int n, unsigned rate) {
    int best = 1;
    for (int k = 2; k < n / 2 - 1; k++)
        if (power(spec[k]) > power(spec[best])) best = k;

    /* Fit a parabola through the peak and its neighbours for sub-bin accuracy. */
    float a = log10f(power(spec[best - 1]) + EPS);
    float b = log10f(power(spec[best]) + EPS);
    float c = log10f(power(spec[best + 1]) + EPS);
    float d = a - 2.0f * b + c;
    float shift = d < 0.0f ? 0.5f * (a - c) / d : 0.0f;
    if (shift > 0.5f) shift = 0.5f;
    if (shift < -0.5f) shift = -0.5f;
    return ((float)best + shift) * (float)rate / (float)n;
}
