// story.h: the story's text, and where its lines break once it is wrapped to a width. Plain C with no
// raylib and no libogc in it, so tests/story_test.c can run it on a PC.
#ifndef STORY_H
#define STORY_H

#include <stddef.h>

#define STORY_MAX 8192   // characters kept; a longer story loses its end
#define STORY_LINES 1024 // lines kept apart; whatever comes after that stays in the last one

typedef int (*StoryMeasureFn)(const char *text); // the width of text on screen

typedef struct {
    char text[STORY_MAX];
    int len;
    int line_start[STORY_LINES]; // where in text each line begins
    int lines;                   // at least 1
} Story;

void story_clear(Story *s);
void story_append(Story *s, const char *piece);

// Breaks the text into lines no wider than max_w, at spaces and after newlines, and returns how many
// there are. Cheap to call again after every append: only the last line is laid out again, since the
// lines before it cannot change. Always call it with the same max_w and measure.
int story_wrap(Story *s, int max_w, StoryMeasureFn measure);

// Copies line `line` to buf (n bytes), without the spaces or the newline at its ends.
void story_line(const Story *s, int line, char *buf, size_t n);

#endif
