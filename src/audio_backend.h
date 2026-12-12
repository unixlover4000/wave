#ifndef WAVE_AUDIO_BACKEND_H
#define WAVE_AUDIO_BACKEND_H

#include "audio.h"

typedef struct {
    int (*read)(void *state, int16_t *dst, int max);
    void (*close)(void *state);
} backend_t;

struct audio {
    const backend_t *backend;
    void *state;
    unsigned rate;
    char desc[256];
    char error[256];
};

/* Each returns 0 on success, or -1 with a->error set. */
int audio_pulse_open(audio_t *a);
int audio_alsa_open(audio_t *a, const char *device);

/* Append n samples to dst, keeping only the newest max. */
void audio_keep_newest(int16_t *dst, int *len, int max, const int16_t *src, int n);

#endif
