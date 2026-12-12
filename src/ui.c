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

void ui_draw(const char *header, const float *bars, int cols) {
    int rows = getmaxy(stdscr);
    int max_h = rows - 2;

    erase();
    mvaddnstr(0, 0, header, cols);
    mvhline(rows - 1, 0, '_', cols); /* baseline: visible even in silence */
    for (int x = 0; x < cols; x++) {
        int h = (int)lroundf(bars[x] * (float)max_h);
        if (h < 0) h = 0;
        if (h > max_h) h = max_h;
        for (int y = 0; y < h; y++) mvaddch(rows - 1 - y, x, '|');
    }
    refresh();
}
