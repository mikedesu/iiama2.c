// The screen's text, in three sizes: small for labels and hints, body for the story and for what the player
// picks, title for the app's name.
//
// It is drawn in raylib's built-in font until text_load() finds a font file to take its place. raylib draws
// a font's letters into a texture once, at one size, and a texture drawn at another size turns blurry or
// blocky. So a font from a file is loaded three times, once per size.
#ifndef UI_TEXT_H
#define UI_TEXT_H

#include <raylib.h>

enum { TEXT_SMALL, TEXT_BODY, TEXT_TITLE, TEXT_KINDS };

// Loads a TTF or OTF file in the three sizes. Returns 0 when all three came out: from then on text_draw()
// uses them. Otherwise nothing changes, and text_note() says what went wrong.
//
// Call it between two frames, and only once the model is loaded and its weights are uploaded. The textures
// and tables of the three sizes take about 1 MB. Asked for that late, the memory comes from MEM2, and the
// weights keep the MEM1 they need.
int text_load(const char *path);

// After text_load(): one line about what was loaded, or about why nothing was.
const char *text_note(void);

// Gives the three sizes' textures and tables back. The text is in raylib's built-in font again, and
// text_load() can be called anew.
void text_unload(void);

int text_height(int kind);                  // of a line of that kind, in pixels
int text_width(int kind, const char *text); // of one line of text
void text_draw(int kind, const char *text, int x, int y, Color color);

#endif
