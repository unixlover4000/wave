CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra
CFLAGS += -std=c11 -D_POSIX_C_SOURCE=200809L
LDLIBS = -lasound -lpulse -lncurses -lm

SRC = src/main.c src/audio.c src/audio_pulse.c src/audio_alsa.c src/dsp.c src/ui.c

wave: $(SRC) $(wildcard src/*.h)
	$(CC) $(CFLAGS) $(SRC) -o $@ $(LDFLAGS) $(LDLIBS)

clean:
	rm -f wave test_dsp

.PHONY: clean test

test: tests/test_dsp.c src/dsp.c src/dsp.h
	$(CC) $(CFLAGS) tests/test_dsp.c src/dsp.c -o test_dsp -lm
	./test_dsp
