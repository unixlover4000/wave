// wave - terminal audio visualiser (ALSA capture + FFT + ncurses)
// Device override: ARECORD_DEVICE="hw:1,0" ./wave

#include "audio.h"
#include "dsp.h"
#include "ui.h"

#include <alsa/asoundlib.h>
#include <ncurses.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define RATE 44100u
#define FFT_N 2048
#define HOP 1024

static const float ATTACK = 0.55f;
static const float RELEASE = 0.18f;

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) { (void)sig; g_stop = 1; }

static void sleep_ms(long ms) {
    struct timespec req = {ms / 1000, (ms % 1000) * 1000000L};
    nanosleep(&req, NULL);
}

int main(void) {
    static int16_t pcm[HOP];
    static float ring[FFT_N], win[FFT_N];
    static cpx spec[FFT_N];
    float *bars = NULL, *smooth = NULL;
    int last_cols = 0, err = 0, oom = 0;

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    const char *dev = getenv("ARECORD_DEVICE");
    if (!dev) dev = "default";

    capture_t cap;
    audio_open(&cap, dev, RATE);
    ui_init();
    dsp_hann(win, FFT_N);

    while (!g_stop) {
        int key = getch();
        if (key == 'q' || key == 'Q') break;

        int rows, cols;
        getmaxyx(stdscr, rows, cols);
        if (cols < 10 || rows < 5) {
            erase();
            mvaddstr(0, 0, "Terminal too small. Resize or press q.");
            refresh();
            sleep_ms(50);
            continue;
        }

        if (cols != last_cols) {
            free(bars);
            free(smooth);
            bars = calloc((size_t)cols, sizeof(*bars));
            smooth = calloc((size_t)cols, sizeof(*smooth));
            if (!bars || !smooth) {
                oom = 1;
                break;
            }
            last_cols = cols;
        }

        int got = audio_read(&cap, pcm, HOP, &g_stop);
        if (got < 0) err = got;
        if (got < HOP) break;

        memmove(ring, ring + HOP, (FFT_N - HOP) * sizeof(*ring));
        for (int i = 0; i < HOP; i++)
            ring[FFT_N - HOP + i] = (float)pcm[i] / 32768.0f;

        for (int i = 0; i < FFT_N; i++)
            spec[i] = (cpx){ring[i] * win[i], 0.0f};
        dsp_fft(spec, FFT_N);
        dsp_bands(spec, FFT_N, cap.sample_rate, bars, cols);

        for (int x = 0; x < cols; x++) {
            float a = bars[x] > smooth[x] ? ATTACK : RELEASE;
            smooth[x] += a * (bars[x] - smooth[x]);
        }

        char header[256];
        snprintf(header, sizeof(header),
                 "wave  | device: %s  | SR: %u  | N:%d HOP:%d  | q=quit",
                 dev, cap.sample_rate, FFT_N, HOP);
        ui_draw(header, smooth, cols);
        sleep_ms(10);
    }

    ui_end();
    audio_close(&cap);
    free(bars);
    free(smooth);
    if (oom) {
        fprintf(stderr, "wave: out of memory\n");
        return 1;
    }
    if (err < 0) {
        fprintf(stderr, "wave: capture failed: %s\n", snd_strerror(err));
        return 1;
    }
    return 0;
}
