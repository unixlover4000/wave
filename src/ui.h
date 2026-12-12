#ifndef WAVE_UI_H
#define WAVE_UI_H

void ui_init(void);
void ui_end(void);
/* Draw a header line and one column per bar (levels in [0, 1]). */
void ui_draw(const char *header, const float *bars, int cols);

#endif
