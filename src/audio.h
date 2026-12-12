#ifndef WAVE_AUDIO_H
#define WAVE_AUDIO_H

#include <stddef.h>
#include <stdint.h>

/* Mono S16 capture through PulseAudio (or PipeWire's Pulse server), falling
 * back to ALSA when no sound server answers. Reads never block. */
typedef struct audio audio_t;

/* Returns NULL and fills err on failure. */
audio_t *audio_open(unsigned rate, char *err, size_t errlen);
/* Copy the newest samples (at most max) into dst. Returns the number copied,
 * 0 if none are waiting, or -1 if capture has failed. */
int audio_read(audio_t *a, int16_t *dst, int max);
/* What is being captured, e.g. "PipeWire: <sink>.monitor". */
const char *audio_describe(const audio_t *a);
const char *audio_error(const audio_t *a);
unsigned audio_rate(const audio_t *a);
void audio_close(audio_t *a);

#endif
