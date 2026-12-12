// wave - terminal audio visualiser
// Overrides: WAVE_SOURCE=<pulse source>, ARECORD_DEVICE=<alsa device>

#include "audio.h"
#include "dsp.h"
#include "ui.h"

#include <ncurses.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define RATE 44100u
#define FFT_N 2048

static const float ATTACK = 0.55f;
static const float RELEASE = 0.18f;

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) { (void)sig; g_stop = 1; }

static void sleep_ms(long ms) {
    struct timespec req = {ms / 1000, (ms % 1000) * 1000000L};
    nanosleep(&req, NULL);
}

int main(void) {
    static int16_t pcm[FFT_N];
    static float ring[FFT_N], win[FFT_N];
    static cpx spec[FFT_N];
    float *bars = NULL, *smooth = NULL;
    int last_cols = 0, failed = 0, oom = 0, idle = 0, quiet = 0;

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    char error[512];
    audio_t *audio = audio_open(RATE, error, sizeof(error));
    if (!audio) {
        fprintf(stderr, "wave: %s\n", error);
        return 1;
    }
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

        int got = audio_read(audio, pcm, FFT_N);
        if (got < 0) {
            failed = 1;
            break;
        }
        if (got > 0) {
            int peak = 0;
            for (int i = 0; i < got; i++)
                if (abs(pcm[i]) > peak) peak = abs(pcm[i]);
            quiet = peak > 16 ? 0 : quiet + 1;
            idle = 0;
        } else if (++idle > 12) { /* about 200 ms with nothing: go silent */
            memset(ring, 0, sizeof(ring));
            quiet++;
        }

        memmove(ring, ring + got, (size_t)(FFT_N - got) * sizeof(*ring));
        for (int i = 0; i < got; i++)
            ring[FFT_N - got + i] = (float)pcm[i] / 32768.0f;

        for (int i = 0; i < FFT_N; i++)
            spec[i] = (cpx){ring[i] * win[i], 0.0f};
        dsp_fft(spec, FFT_N);
        dsp_bands(spec, FFT_N, audio_rate(audio), bars, cols);

        for (int x = 0; x < cols; x++) {
            float a = bars[x] > smooth[x] ? ATTACK : RELEASE;
            smooth[x] += a * (bars[x] - smooth[x]);
        }

        char header[320];
        snprintf(header, sizeof(header), "wave | %s | q=quit%s",
                 audio_describe(audio), quiet > 60 ? " | no sound" : "");
        ui_draw(header, smooth, cols);
        sleep_ms(16);
    }

    ui_end();
    free(bars);
    free(smooth);
    if (oom) {
        fprintf(stderr, "wave: out of memory\n");
        audio_close(audio);
        return 1;
    }
    if (failed) fprintf(stderr, "wave: %s\n", audio_error(audio));
    audio_close(audio);
    return failed;
}
