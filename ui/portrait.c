// The portrait's pictures, from files on the card (see portrait.h).
#include "portrait.h"

#include <stdio.h>

#include <raylib.h>

static Texture2D pictures[PORTRAIT_MAX];
static int count;
static char note[200];

int portrait_load(const char *folder) {
    char path[96];
    note[0] = '\0';
    while (count < PORTRAIT_MAX) {
        snprintf(path, sizeof(path), "%s/portrait-%d.png", folder, count);
        FILE *f = fopen(path, "rb");
        if (!f) break;
        fclose(f);
        Texture2D picture = LoadTexture(path);
        if (picture.id == 0 || picture.width < PORTRAIT_W || picture.height < PORTRAIT_H) {
            if (picture.id) UnloadTexture(picture);
            snprintf(note, sizeof(note), "%s is not a picture of %dx%d or more", path, PORTRAIT_W, PORTRAIT_H);
            return count;
        }
        pictures[count++] = picture;
    }
    if (count)
        snprintf(note, sizeof(note), "%d from %s/portrait-N.png, textures %dx%d, %dx%d of each on screen", count, folder,
                 pictures[0].width, pictures[0].height, PORTRAIT_W, PORTRAIT_H);
    else snprintf(note, sizeof(note), "no %s", path);
    return count;
}

const char *portrait_note(void) { return note; }

void portrait_unload(void) {
    while (count > 0) UnloadTexture(pictures[--count]);
}

void portrait_draw(int number, int x, int y) {
    if (!count) return;
    if (number >= count) number = count - 1;
    DrawTextureRec(pictures[number], (Rectangle){0, 0, PORTRAIT_W, PORTRAIT_H}, (Vector2){(float)x, (float)y}, WHITE);
}
