#ifndef WAVE_DSP_H
#define WAVE_DSP_H

typedef struct { float re, im; } cpx;

/* In-place radix-2 FFT. n must be a power of 2. */
void dsp_fft(cpx *a, int n);
void dsp_hann(float *w, int n);
/* Map a spectrum of n points to cols log-spaced bars, each in [0, 1]. */
void dsp_bands(const cpx *spec, int n, unsigned rate, float *bars, int cols);

/* Peak and RMS level of n samples in [-1, 1], in dB below full scale. */
void dsp_levels(const float *x, int n, float *peak_db, float *rms_db);
/* Frequency of the strongest bin of a spectrum of n points. */
float dsp_dominant_hz(const cpx *spec, int n, unsigned rate);

#endif
