# wave
TUI audio visualiser for Linux.

## Build

Needs `alsa-lib` and `ncurses`.

    make
    ./wave

Set `ARECORD_DEVICE` to pick an input, e.g. `ARECORD_DEVICE="hw:1,0" ./wave`.
