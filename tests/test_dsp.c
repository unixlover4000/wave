#include "../src/dsp.h"

#include <math.h>
#include <stdio.h>

#define N 2048
#define COLS 80
#define RATE 44100u

static int failures = 0;
#define EXPECT(cond, msg) \
    do { if (!(cond)) { printf("FAIL: %s\n", msg); failures++; } } while (0)

/* Peak bar level for a sine of the given amplitude. */
static float peak_level(float amp) {
    static cpx spec[N];
    static float win[N];
    float bars[COLS], peak = 0.0f;
    dsp_hann(win, N);
    for (int i = 0; i < N; i++) {
        float t = (float)i / (float)RATE;
        spec[i] = (cpx){amp * sinf(2.0f * 3.14159265f * 1000.0f * t) * win[i], 0.0f};
    }
    dsp_fft(spec, N);
    dsp_bands(spec, N, RATE, bars, COLS);
    for (int x = 0; x < COLS; x++)
        if (bars[x] > peak) peak = bars[x];
    return peak;
}

static void test_levels(void) {
    EXPECT(peak_level(0.0f) == 0.0f, "silence is empty");
    EXPECT(peak_level(0.01f) < 0.7f, "a -40 dB tone does not max out");
    EXPECT(peak_level(1.0f) > peak_level(0.1f), "louder tone is taller");
}

static void test_low_columns_differ(void) {
    static cpx spec[N];
    float bars[COLS];
    for (int k = 0; k < N; k++) spec[k] = (cpx){(float)k * 0.5f, 0.0f};
    dsp_bands(spec, N, RATE, bars, COLS);
    for (int x = 8; x < 20; x++)
        EXPECT(bars[x] != bars[x - 1], "neighbouring low columns differ");
}

static void test_telemetry(void) {
    static float x[N], win[N];
    static cpx spec[N];
    float peak, rms;
    dsp_hann(win, N);
    for (int i = 0; i < N; i++) {
        x[i] = 0.5f * sinf(2.0f * 3.14159265f * 1000.0f * (float)i / (float)RATE);
        spec[i] = (cpx){x[i] * win[i], 0.0f};
    }
    dsp_levels(x, N, &peak, &rms);
    EXPECT(fabsf(peak + 6.02f) < 0.1f, "peak of a half-scale sine is -6 dB");
    EXPECT(fabsf(rms + 9.03f) < 0.1f, "rms of a half-scale sine is -9 dB");
    dsp_fft(spec, N);
    EXPECT(fabsf(dsp_dominant_hz(spec, N, RATE) - 1000.0f) < 5.0f,
           "dominant frequency of a 1 kHz sine");
}

int main(void) {
    test_levels();
    test_telemetry();
    test_low_columns_differ();
    if (!failures) puts("all tests passed");
    return failures != 0;
}
