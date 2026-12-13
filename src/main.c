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

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void sleep_ms(long ms) {
    struct timespec req = {ms / 1000, (ms % 1000) * 1000000L};
    nanosleep(&req, NULL);
}

int main(void) {
    static int16_t pcm[FFT_N];
    static float ring[FFT_N], win[FFT_N];
    static cpx spec[FFT_N];
    float *bars = NULL, *smooth = NULL;
    int last_count = 0, failed = 0, oom = 0, idle = 0, quiet = 0;

    ui_mode_t mode = UI_LINES;
    double last_frame = now_sec();
    float fps = 0.0f;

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
        if (key == 'm' || key == 'M') mode = mode == UI_LINES ? UI_BOXES : UI_LINES;

        int rows, cols;
        getmaxyx(stdscr, rows, cols);
        if (cols < 10 || rows < 5) {
            erase();
            mvaddstr(0, 0, "Terminal too small. Resize or press q.");
            refresh();
            sleep_ms(50);
            continue;
        }

        int count = ui_bar_count(mode, cols);
        if (count != last_count) {
            free(bars);
            free(smooth);
            bars = calloc((size_t)count, sizeof(*bars));
            smooth = calloc((size_t)count, sizeof(*smooth));
            if (!bars || !smooth) {
                oom = 1;
                break;
            }
            last_count = count;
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
        dsp_bands(spec, FFT_N, audio_rate(audio), bars, count);

        for (int x = 0; x < count; x++) {
            float a = bars[x] > smooth[x] ? ATTACK : RELEASE;
            smooth[x] += a * (bars[x] - smooth[x]);
        }

        double now = now_sec();
        if (now > last_frame) {
            float instant = (float)(1.0 / (now - last_frame));
            fps = fps > 0.0f ? fps + 0.05f * (instant - fps) : instant;
        }
        last_frame = now;

        float peak_db, rms_db;
        dsp_levels(ring, FFT_N, &peak_db, &rms_db);
        char levels[96];
        if (quiet > 60)
            snprintf(levels, sizeof(levels), "no sound");
        else
            snprintf(levels, sizeof(levels), "pk %.0fdB rms %.0fdB dom %.0fHz",
                     peak_db, rms_db, dsp_dominant_hz(spec, FFT_N, audio_rate(audio)));

        /* Readings first: a narrow terminal cuts off the end of the row. */
        char header[512];
        snprintf(header, sizeof(header),
                 "wave | %s | %.0ffps | %.1fkHz fft %d | %s | m=mode q=quit | %s",
                 levels, fps, (double)audio_rate(audio) / 1000.0, FFT_N,
                 mode == UI_BOXES ? "boxes" : "lines", audio_describe(audio));
        ui_draw(header, smooth, count, mode);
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
