# wave
TUI audio visualiser for Linux.

## Build

Needs `alsa-lib`, `libpulse` and `ncurses`.

    make
    ./wave

wave shows what your speakers are playing, through PipeWire or PulseAudio,
and falls back to ALSA if neither is running.

- `WAVE_SOURCE=<name>` picks another source (`pactl list short sources`).
- `ARECORD_DEVICE=hw:1,0` forces an ALSA device.
