#include "audio_backend.h"

#include <alsa/asoundlib.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    audio_t *owner;
    snd_pcm_t *pcm;
} alsa_t;

static void alsa_close(void *state) {
    alsa_t *s = state;
    if (s->pcm) snd_pcm_close(s->pcm);
    free(s);
}

static int alsa_read(void *state, int16_t *dst, int max) {
    alsa_t *s = state;
    int16_t chunk[512];
    int len = 0;

    /* Bounded so a device that always has data cannot stall the display. */
    for (int i = 0; i < 16; i++) {
        snd_pcm_sframes_t r = snd_pcm_readi(s->pcm, chunk, 512);
        if (r == -EAGAIN || r == 0) break;
        if (r < 0) {
            int err = snd_pcm_recover(s->pcm, (int)r, 1);
            if (err >= 0) err = snd_pcm_start(s->pcm);
            if (err < 0) {
                snprintf(s->owner->error, sizeof(s->owner->error), "ALSA: %s",
                         snd_strerror(err));
                return -1;
            }
            break;
        }
        audio_keep_newest(dst, &len, max, chunk, (int)r);
    }
    return len;
}

static const backend_t alsa_backend = {alsa_read, alsa_close};

int audio_alsa_open(audio_t *a, const char *device) {
    alsa_t *s = calloc(1, sizeof(*s));
    if (!s) return -1;
    s->owner = a;

    int err = snd_pcm_open(&s->pcm, device, SND_PCM_STREAM_CAPTURE,
                           SND_PCM_NONBLOCK);
    if (err >= 0)
        err = snd_pcm_set_params(s->pcm, SND_PCM_FORMAT_S16,
                                 SND_PCM_ACCESS_RW_INTERLEAVED, 1, a->rate, 1,
                                 100000);
    if (err >= 0) err = snd_pcm_start(s->pcm);
    if (err < 0) {
        snprintf(a->error, sizeof(a->error), "ALSA %s: %s", device,
                 snd_strerror(err));
        alsa_close(s);
        return -1;
    }

    snprintf(a->desc, sizeof(a->desc), "ALSA: %s", device);
    a->backend = &alsa_backend;
    a->state = s;
    return 0;
}
