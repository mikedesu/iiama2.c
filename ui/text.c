// The screen's text in three sizes, in raylib's built-in font or in a font from a file (see text.h).
#include "text.h"

#include <stdio.h>

// raylib's built-in font is 10 pixels tall, and stays crisp at multiples of that.
static const int BUILTIN_HEIGHTS[TEXT_KINDS] = {10, 20, 30};

// For a font from a file: how tall a line is, from the top of its tallest letter to the bottom of its lowest.
// The letters themselves come out smaller than in the built-in font at the same number, hence the bigger
// numbers. They are even on purpose: a monospaced font whose letters are half as wide as its lines are tall
// then moves on by a whole number of pixels per letter (6, 7 and 9), and every letter lands on the pixel
// grid.
static const int FILE_HEIGHTS[TEXT_KINDS] = {12, 14, 18};

// What the body text can show: ASCII, the accented letters of Latin-1, and the dashes, quotes, bullet and
// dots of typeset text. Anything else in a story comes out as a question mark. The other two sizes only ever
// draw the app's own words, which are ASCII.
#define BODY_GLYPHS (95 + 64 + 8)
static const int TYPESET[8] = {0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2026};

static Font fonts[TEXT_KINDS];
static int from_file; // text_load() worked, and fonts[] holds the three sizes
static char note[200];

// raylib keeps a picture of every letter next to the texture, for drawing text into images. Nothing here
// does that, and at these sizes the pictures add up to several hundred KB.
static void drop_glyph_images(Font *font) {
    for (int i = 0; i < font->glyphCount; i++) {
        UnloadImage(font->glyphs[i].image);
        font->glyphs[i].image = (Image){0};
    }
}

int text_load(const char *path) {
    if (from_file) return 0;

    int bytes = 0;
    unsigned char *file = LoadFileData(path, &bytes);
    if (!file) {
        snprintf(note, sizeof(note), "could not read %s", path);
        return -1;
    }

    int body[BODY_GLYPHS], n = 0;
    for (int c = 32; c <= 126; c++) body[n++] = c;
    for (int c = 0xC0; c <= 0xFF; c++) body[n++] = c;
    for (int i = 0; i < 8; i++) body[n++] = TYPESET[i];

    Font loaded[TEXT_KINDS] = {0};
    int ok = 1;
    for (int kind = 0; kind < TEXT_KINDS && ok; kind++) {
        int is_body = kind == TEXT_BODY;
        Font font = LoadFontFromMemory(".ttf", file, bytes, FILE_HEIGHTS[kind], is_body ? body : NULL, is_body ? n : 0);
        // When raylib cannot read the file as a font, it hands back its built-in font.
        ok = font.texture.id > 0 && font.texture.id != GetFontDefault().texture.id && IsFontValid(font);
        loaded[kind] = font;
    }
    UnloadFileData(file);

    if (!ok) {
        for (int kind = 0; kind < TEXT_KINDS; kind++)
            if (loaded[kind].texture.id > 0) UnloadFont(loaded[kind]); // leaves the built-in font alone
        snprintf(note, sizeof(note), "%s is not a font raylib can load", path);
        return -1;
    }

    int advance[TEXT_KINDS];
    for (int kind = 0; kind < TEXT_KINDS; kind++) {
        drop_glyph_images(&loaded[kind]);
        fonts[kind] = loaded[kind];
        advance[kind] = fonts[kind].glyphs[GetGlyphIndex(fonts[kind], 'M')].advanceX;
    }
    from_file = 1;
    snprintf(note, sizeof(note),
             "%s, %d bytes: lines %d, %d and %d pixels tall, an M %d, %d and %d wide, textures %dx%d, %dx%d and %dx%d", path,
             bytes, FILE_HEIGHTS[0], FILE_HEIGHTS[1], FILE_HEIGHTS[2], advance[0], advance[1], advance[2],
             fonts[0].texture.width, fonts[0].texture.height, fonts[1].texture.width, fonts[1].texture.height,
             fonts[2].texture.width, fonts[2].texture.height);
    return 0;
}

const char *text_note(void) { return note; }

void text_unload(void) {
    if (!from_file) return;
    for (int kind = 0; kind < TEXT_KINDS; kind++) {
        UnloadFont(fonts[kind]);
        fonts[kind] = (Font){0};
    }
    from_file = 0;
}

int text_height(int kind) { return from_file ? FILE_HEIGHTS[kind] : BUILTIN_HEIGHTS[kind]; }

int text_width(int kind, const char *text) {
    if (!from_file) return MeasureText(text, BUILTIN_HEIGHTS[kind]);
    return (int)(MeasureTextEx(fonts[kind], text, (float)FILE_HEIGHTS[kind], 0.0f).x + 0.5f);
}

void text_draw(int kind, const char *text, int x, int y, Color color) {
    if (!from_file) DrawText(text, x, y, BUILTIN_HEIGHTS[kind], color);
    else DrawTextEx(fonts[kind], text, (Vector2){(float)x, (float)y}, (float)FILE_HEIGHTS[kind], 0.0f, color);
}
