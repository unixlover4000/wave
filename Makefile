CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra
CFLAGS += -std=c11 -D_POSIX_C_SOURCE=200809L
LDLIBS = -lasound -lncurses -lm

SRC = src/main.c src/audio.c src/dsp.c src/ui.c

wave: $(SRC) $(wildcard src/*.h)
	$(CC) $(CFLAGS) $(SRC) -o $@ $(LDFLAGS) $(LDLIBS)

clean:
	rm -f wave

.PHONY: clean
