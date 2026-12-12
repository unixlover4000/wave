#include "audio_backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void audio_keep_newest(int16_t *dst, int *len, int max, const int16_t *src, int n) {
    if (n >= max) {
        memcpy(dst, src + (n - max), (size_t)max * sizeof(*dst));
        *len = max;
        return;
    }
    int drop = *len + n - max;
    if (drop > 0) {
        memmove(dst, dst + drop, (size_t)(*len - drop) * sizeof(*dst));
        *len -= drop;
    }
    memcpy(dst + *len, src, (size_t)n * sizeof(*dst));
    *len += n;
}

audio_t *audio_open(unsigned rate, char *err, size_t errlen) {
    audio_t *a = calloc(1, sizeof(*a));
    if (!a) {
        snprintf(err, errlen, "out of memory");
        return NULL;
    }
    a->rate = rate;

    /* Setting ARECORD_DEVICE forces ALSA. */
    const char *device = getenv("ARECORD_DEVICE");
    if (!device && audio_pulse_open(a) == 0) return a;

    char first[128];
    snprintf(first, sizeof(first), "%.127s", a->error);
    if (audio_alsa_open(a, device ? device : "default") == 0) return a;

    snprintf(err, errlen, "%s%s%s", first, first[0] ? "; " : "", a->error);
    free(a);
    return NULL;
}

int audio_read(audio_t *a, int16_t *dst, int max) {
    return a->backend->read(a->state, dst, max);
}

const char *audio_describe(const audio_t *a) { return a->desc; }
const char *audio_error(const audio_t *a) { return a->error; }
unsigned audio_rate(const audio_t *a) { return a->rate; }

void audio_close(audio_t *a) {
    if (!a) return;
    a->backend->close(a->state);
    free(a);
}
