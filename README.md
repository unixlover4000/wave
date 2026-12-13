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

Keys: `m` switches between line and box mode, `q` quits.

The top row shows peak and RMS level (dB below full scale), the dominant
frequency, frame rate, sample rate and FFT size.
