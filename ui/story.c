#include "story.h"

#include <limits.h>
#include <string.h>

void story_clear(Story *s) {
    s->len = 0;
    s->text[0] = '\0';
    s->lines = 1;
    s->line_start[0] = 0;
}

void story_append(Story *s, const char *piece) {
    while (*piece && s->len < STORY_MAX - 1) s->text[s->len++] = *piece++;
    s->text[s->len] = '\0';
}

// The width of text[from, to). Text too long for the buffer counts as wider than any line.
static int width(const Story *s, int from, int to, StoryMeasureFn measure) {
    char buf[256];
    int n = to - from;
    if (n > (int)sizeof(buf) - 1) return INT_MAX;
    memcpy(buf, s->text + from, n);
    buf[n] = '\0';
    return measure(buf);
}

int story_wrap(Story *s, int max_w, StoryMeasureFn measure) {
    // The last line is laid out again: its last word may have grown since, and may not fit any more.
    // Earlier lines stay. Each ended at a newline, or at a word that did not fit and never will.
    int line = s->lines - 1;
    int p = s->line_start[line];
    int first = -1; // where this line's first word begins, once it has one
    while (p < s->len) {
        char c = s->text[p];
        if (c == '\n') { // ends the line
            p++;
            if (line + 1 < STORY_LINES) {
                s->line_start[++line] = p;
                first = -1;
            }
            continue;
        }
        if (c == ' ') {
            p++;
            continue;
        }
        int end = p; // the word is text[p, end)
        while (end < s->len && s->text[end] != ' ' && s->text[end] != '\n') end++;
        if (first < 0) {
            first = p; // a line's first word stays on it, however wide
        } else if (line + 1 < STORY_LINES && width(s, first, end, measure) > max_w) {
            s->line_start[++line] = p; // does not fit behind the others: it begins the next line
            first = p;
        }
        p = end;
    }
    s->lines = line + 1;
    return s->lines;
}

void story_line(const Story *s, int line, char *buf, size_t n) {
    size_t len = 0;
    if (line >= 0 && line < s->lines) {
        int from = s->line_start[line], to = line + 1 < s->lines ? s->line_start[line + 1] : s->len;
        while (from < to && s->text[from] == ' ') from++;
        while (to > from && (s->text[to - 1] == ' ' || s->text[to - 1] == '\n')) to--;
        for (int i = from; i < to && len + 1 < n && s->text[i] != '\n'; i++) buf[len++] = s->text[i];
    }
    if (n) buf[len] = '\0';
}
