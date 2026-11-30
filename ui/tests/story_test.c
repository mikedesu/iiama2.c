// Host test for ../story.c: build and run it with ./run.sh.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../story.h"

static int checks, failures;

#define CHECK(ok, ...)                                 \
    do {                                               \
        checks++;                                      \
        if (!(ok)) {                                   \
            failures++;                                \
            printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            printf(__VA_ARGS__);                       \
            printf("\n");                              \
        }                                              \
    } while (0)

// 10 wide per character, so a width of 70 holds 7 characters.
static int fixed(const char *text) { return 10 * (int)strlen(text); }

// Like a proportional font: every character has its own width, plus 1 between characters.
static int proportional(const char *text) {
    int w = 0;
    for (const char *c = text; *c; c++) w += 3 + (unsigned char)*c % 5 + (c[1] ? 1 : 0);
    return w;
}

static Story story, scratch;

static void expect_lines(const char *text, int max_w, const char *const *want, int n) {
    story_clear(&story);
    story_append(&story, text);
    int lines = story_wrap(&story, max_w, fixed);
    CHECK(lines == n, "\"%s\": %d lines, expected %d", text, lines, n);
    for (int i = 0; i < n && i < lines; i++) {
        char buf[64];
        story_line(&story, i, buf, sizeof(buf));
        CHECK(strcmp(buf, want[i]) == 0, "\"%s\" line %d: \"%s\", expected \"%s\"", text, i, buf, want[i]);
    }
}

#define EXPECT(text, max_w, ...)                                                   \
    do {                                                                           \
        const char *const want[] = {__VA_ARGS__};                                  \
        expect_lines(text, max_w, want, (int)(sizeof(want) / sizeof(want[0])));    \
    } while (0)

static unsigned rng = 12345;

static unsigned rnd(unsigned n) {
    rng = rng * 1664525u + 1013904223u;
    return (rng >> 8) % n;
}

// Words of 1 to 12 letters with one or two spaces between them, and a newline now and then.
static int random_text(char *text, int max) {
    int len = 0, words = 1 + rnd(120);
    for (int w = 0; w < words && len < max - 16; w++) {
        for (int i = 1 + rnd(12); i > 0; i--) text[len++] = 'a' + rnd(26);
        unsigned gap = rnd(20);
        if (gap == 0) text[len++] = '\n';
        else if (gap == 1) { text[len++] = ' '; text[len++] = '\n'; text[len++] = ' '; }
        else if (gap == 2) { text[len++] = ' '; text[len++] = ' '; }
        else text[len++] = ' ';
    }
    text[len] = '\0';
    return len;
}

int main(void) {
    story_clear(&story);
    CHECK(story.lines == 1 && story.len == 0, "a cleared story has one empty line");
    CHECK(story_wrap(&story, 70, fixed) == 1, "an empty story wraps to one line");

    EXPECT("aaa bbb ccc", 70, "aaa bbb", "ccc");
    EXPECT("aaa bbb ccc", 110, "aaa bbb ccc");
    EXPECT("aaa bbb ccc", 30, "aaa", "bbb", "ccc");
    EXPECT("aaa\nbbb ccc", 110, "aaa", "bbb ccc");
    EXPECT("aaa \n bbb", 110, "aaa", "bbb");
    EXPECT("aaa\n\nbbb", 110, "aaa", "", "bbb");
    EXPECT("aaa\n", 110, "aaa", "");
    EXPECT("abcdefghijkl mn", 70, "abcdefghijkl", "mn"); // a word wider than the line stays whole
    EXPECT("ab abcdefghijkl mn", 70, "ab", "abcdefghijkl", "mn");
    EXPECT("aaa  bbb", 70, "aaa", "bbb");                // two spaces: 8 characters do not fit in 7
    EXPECT("  aaa", 70, "aaa");

    // A word that grows after it was laid out moves to the next line once it no longer fits.
    story_clear(&story);
    story_append(&story, "aaa bb");
    CHECK(story_wrap(&story, 70, fixed) == 1, "\"aaa bb\" fits one line");
    story_append(&story, "bb");
    CHECK(story_wrap(&story, 70, fixed) == 2, "\"aaa bbbb\" needs two lines");
    char buf[64];
    story_line(&story, 1, buf, sizeof(buf));
    CHECK(strcmp(buf, "bbbb") == 0, "the grown word is on line 1, got \"%s\"", buf);

    // Wrapped piece by piece, a story breaks where it does when wrapped in one go.
    static char text[2048];
    for (int round = 0; round < 3000; round++) {
        int len = random_text(text, sizeof(text));
        int max_w = 40 + rnd(300);
        StoryMeasureFn measure = round % 2 ? proportional : fixed;
        story_clear(&scratch);
        story_append(&scratch, text);
        story_wrap(&scratch, max_w, measure);

        story_clear(&story);
        for (int at = 0; at < len;) {
            char piece[16];
            int n = 1 + rnd(8);
            if (n > len - at) n = len - at;
            memcpy(piece, text + at, n);
            piece[n] = '\0';
            story_append(&story, piece);
            at += n;
            if (rnd(3) == 0) story_wrap(&story, max_w, measure);
        }
        story_wrap(&story, max_w, measure);

        int same = story.lines == scratch.lines;
        for (int i = 0; same && i < story.lines; i++) same = story.line_start[i] == scratch.line_start[i];
        CHECK(same, "round %d: piece by piece gives %d lines, in one go %d", round, story.lines, scratch.lines);

        // No line is wider than asked, unless it is a single word.
        for (int i = 0; i < scratch.lines; i++) {
            char line[512];
            story_line(&scratch, i, line, sizeof(line));
            CHECK(measure(line) <= max_w || !strchr(line, ' '), "round %d line %d is too wide: \"%s\"", round, i, line);
        }
    }

    // More text than fits is cut off, and more lines than fit stay in the last one.
    story_clear(&story);
    for (int i = 0; i < 3 * STORY_MAX; i++) story_append(&story, i % 7 ? "x" : "\n");
    CHECK(story.len == STORY_MAX - 1, "a story stops at %d characters, got %d", STORY_MAX - 1, story.len);
    CHECK(story_wrap(&story, 70, fixed) == STORY_LINES, "a story stops at %d lines, got %d", STORY_LINES, story.lines);
    story_line(&story, STORY_LINES - 1, buf, sizeof(buf));
    CHECK(strlen(buf) < sizeof(buf), "the last line fits its buffer");
    story_line(&story, STORY_LINES, buf, sizeof(buf));
    CHECK(buf[0] == '\0', "a line past the end is empty");

    printf("%d checks, %d failed\n", checks, failures);
    return failures != 0;
}
