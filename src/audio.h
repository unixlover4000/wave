#ifndef WAVE_AUDIO_H
#define WAVE_AUDIO_H

#include <alsa/asoundlib.h>
#include <signal.h>
#include <stdint.h>

typedef struct {
    snd_pcm_t *handle;
    unsigned sample_rate;
} capture_t;

/* Open a mono S16 capture device. Exits with a message on failure. */
void audio_open(capture_t *cap, const char *device, unsigned rate);
/* Read up to frames samples; returns the number read, or a negative ALSA
 * error if the device cannot be recovered. */
int audio_read(capture_t *cap, int16_t *dst, int frames,
               const volatile sig_atomic_t *stop);
void audio_close(capture_t *cap);

#endif
