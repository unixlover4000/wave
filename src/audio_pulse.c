#include "audio_backend.h"

#include <pulse/pulseaudio.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    audio_t *owner;
    pa_mainloop *loop;
    pa_context *ctx;
    pa_stream *stream;
    char server[96];
    char sink[128];
    int have_info;
} pulse_t;

static void on_server_info(pa_context *c, const pa_server_info *i, void *data) {
    pulse_t *p = data;
    (void)c;
    if (i) {
        snprintf(p->server, sizeof(p->server), "%s", i->server_name);
        if (i->default_sink_name)
            snprintf(p->sink, sizeof(p->sink), "%s", i->default_sink_name);
    }
    p->have_info = 1;
}

static void pulse_close(void *state) {
    pulse_t *p = state;
    if (p->stream) {
        pa_stream_disconnect(p->stream);
        pa_stream_unref(p->stream);
    }
    if (p->ctx) {
        pa_context_disconnect(p->ctx);
        pa_context_unref(p->ctx);
    }
    if (p->loop) pa_mainloop_free(p->loop);
    free(p);
}

static int pulse_read(void *state, int16_t *dst, int max) {
    pulse_t *p = state;
    int len = 0;

    while (pa_mainloop_iterate(p->loop, 0, NULL) > 0) {}

    if (!PA_CONTEXT_IS_GOOD(pa_context_get_state(p->ctx)) ||
        !PA_STREAM_IS_GOOD(pa_stream_get_state(p->stream)))
        goto fail;

    while (pa_stream_readable_size(p->stream) > 0) {
        const void *data = NULL;
        size_t bytes = 0;
        if (pa_stream_peek(p->stream, &data, &bytes) < 0) goto fail;
        if (!bytes) break;
        if (data) /* NULL data is a gap in the stream */
            audio_keep_newest(dst, &len, max, data, (int)(bytes / sizeof(*dst)));
        pa_stream_drop(p->stream);
    }
    return len;

fail:
    snprintf(p->owner->error, sizeof(p->owner->error), "sound server: %s",
             pa_strerror(pa_context_errno(p->ctx)));
    return -1;
}

static const backend_t pulse_backend = {pulse_read, pulse_close};

int audio_pulse_open(audio_t *a) {
    pulse_t *p = calloc(1, sizeof(*p));
    if (!p) return -1;
    p->owner = a;
    p->loop = pa_mainloop_new();
    if (!p->loop) goto fail;
    p->ctx = pa_context_new(pa_mainloop_get_api(p->loop), "wave");
    if (!p->ctx ||
        pa_context_connect(p->ctx, NULL, PA_CONTEXT_NOAUTOSPAWN, NULL) < 0)
        goto fail;

    for (;;) {
        pa_context_state_t s = pa_context_get_state(p->ctx);
        if (s == PA_CONTEXT_READY) break;
        if (!PA_CONTEXT_IS_GOOD(s) || pa_mainloop_iterate(p->loop, 1, NULL) < 0)
            goto fail;
    }

    pa_operation *op = pa_context_get_server_info(p->ctx, on_server_info, p);
    if (!op) goto fail;
    pa_operation_unref(op);
    while (!p->have_info)
        if (pa_mainloop_iterate(p->loop, 1, NULL) < 0) goto fail;

    /* WAVE_SOURCE picks a source; the default is what the speakers play. */
    char source[160];
    const char *env = getenv("WAVE_SOURCE");
    if (env)
        snprintf(source, sizeof(source), "%s", env);
    else if (p->sink[0])
        snprintf(source, sizeof(source), "%s.monitor", p->sink);
    else
        snprintf(source, sizeof(source), "@DEFAULT_MONITOR@");

    pa_sample_spec spec = {PA_SAMPLE_S16NE, a->rate, 1};
    p->stream = pa_stream_new(p->ctx, "visualiser", &spec, NULL);
    if (!p->stream) goto fail;

    pa_buffer_attr attr;
    memset(&attr, 0xff, sizeof(attr)); /* server defaults */
    attr.fragsize = 512 * sizeof(int16_t);
    if (pa_stream_connect_record(p->stream, source, &attr,
                                 PA_STREAM_ADJUST_LATENCY) < 0)
        goto fail;

    for (;;) {
        pa_stream_state_t s = pa_stream_get_state(p->stream);
        if (s == PA_STREAM_READY) break;
        if (!PA_STREAM_IS_GOOD(s) || pa_mainloop_iterate(p->loop, 1, NULL) < 0)
            goto fail;
    }

    snprintf(a->desc, sizeof(a->desc), "%s: %s",
             strstr(p->server, "PipeWire") ? "PipeWire" : "PulseAudio", source);
    a->backend = &pulse_backend;
    a->state = p;
    return 0;

fail:
    snprintf(a->error, sizeof(a->error), "sound server: %s",
             p->ctx ? pa_strerror(pa_context_errno(p->ctx)) : "unavailable");
    pulse_close(p);
    return -1;
}
