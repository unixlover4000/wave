#include "audio.h"

#include <stdio.h>
#include <stdlib.h>

static void check(int err, const char *msg) {
    if (err >= 0) return;
    fprintf(stderr, "%s: %s\n", msg, snd_strerror(err));
    exit(1);
}

void audio_open(capture_t *cap, const char *device, unsigned rate) {
    check(snd_pcm_open(&cap->handle, device, SND_PCM_STREAM_CAPTURE, 0),
          "snd_pcm_open failed");

    snd_pcm_hw_params_t *hw = NULL;
    check(snd_pcm_hw_params_malloc(&hw), "hw_params_malloc failed");
    check(snd_pcm_hw_params_any(cap->handle, hw), "hw_params_any failed");
    check(snd_pcm_hw_params_set_access(cap->handle, hw,
                                       SND_PCM_ACCESS_RW_INTERLEAVED),
          "set_access failed");
    check(snd_pcm_hw_params_set_format(cap->handle, hw, SND_PCM_FORMAT_S16_LE),
          "set_format failed (need S16_LE)");
    check(snd_pcm_hw_params_set_rate_near(cap->handle, hw, &rate, 0),
          "set_rate_near failed");
    check(snd_pcm_hw_params_set_channels(cap->handle, hw, 1),
          "set_channels failed");

    snd_pcm_uframes_t period = 1024;
    snd_pcm_uframes_t buffer = 4096;
    snd_pcm_hw_params_set_period_size_near(cap->handle, hw, &period, 0);
    snd_pcm_hw_params_set_buffer_size_near(cap->handle, hw, &buffer);

    check(snd_pcm_hw_params(cap->handle, hw), "snd_pcm_hw_params failed");
    snd_pcm_hw_params_free(hw);
    check(snd_pcm_prepare(cap->handle), "snd_pcm_prepare failed");
    cap->sample_rate = rate;
}

int audio_read(capture_t *cap, int16_t *dst, int frames,
               const volatile sig_atomic_t *stop) {
    int got = 0;
    int failures = 0;
    while (got < frames && !*stop) {
        snd_pcm_sframes_t r =
            snd_pcm_readi(cap->handle, dst + got, (snd_pcm_uframes_t)(frames - got));
        if (r == -EAGAIN) continue;
        if (r < 0) {
            /* Recovers from overruns and suspend; other errors are fatal. */
            int err = snd_pcm_recover(cap->handle, (int)r, 1);
            if (err < 0) return err;
            if (++failures >= 5) return (int)r;
            continue;
        }
        failures = 0;
        got += (int)r;
    }
    return got;
}

void audio_close(capture_t *cap) {
    if (cap->handle) snd_pcm_close(cap->handle);
    cap->handle = NULL;
}
