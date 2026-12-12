#ifndef WAVE_UI_H
#define WAVE_UI_H

void ui_init(void);
void ui_end(void);
typedef enum { UI_LINES, UI_BOXES } ui_mode_t;

/* How many bars fit across cols columns in the given mode. */
int ui_bar_count(ui_mode_t mode, int cols);
/* Draw a header line and the bars (levels in [0, 1]). */
void ui_draw(const char *header, const float *bars, int count, ui_mode_t mode);

#endif
