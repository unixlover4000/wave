#include "ui.h"

#include <math.h>
#include <ncurses.h>

void ui_init(void) {
    initscr();
    cbreak();
    noecho();
    nodelay(stdscr, TRUE);
    keypad(stdscr, TRUE);
    curs_set(0);
}

void ui_end(void) { endwin(); }

/* Box mode: each bar is BOX_W cells wide with a one-cell gap. */
#define BOX_W 3

int ui_bar_count(ui_mode_t mode, int cols) {
    return mode == UI_BOXES ? (cols + 1) / (BOX_W + 1) : cols;
}

void ui_draw(const char *header, const float *bars, int count, ui_mode_t mode) {
    int rows, cols;
    getmaxyx(stdscr, rows, cols);
    int max_h = rows - 2;

    erase();
    mvaddnstr(0, 0, header, cols);
    mvhline(rows - 1, 0, '_', cols); /* baseline: visible even in silence */
    for (int i = 0; i < count; i++) {
        int h = (int)lroundf(bars[i] * (float)max_h);
        if (h < 0) h = 0;
        if (h > max_h) h = max_h;
        for (int y = 0; y < h; y++) {
            if (mode == UI_BOXES)
                /* Underline separates the stacked boxes. */
                mvhline(rows - 1 - y, i * (BOX_W + 1), ' ' | A_REVERSE | A_UNDERLINE,
                        BOX_W);
            else
                mvaddch(rows - 1 - y, i, '|');
        }
    }
    refresh();
}
