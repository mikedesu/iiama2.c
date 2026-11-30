// iiama2-ui: iiama2.c with a raylib screen.
//
// What the console app (source/main.c) does, drawn with raylib: pick a prompt, a temperature and an
// engine, watch the story appear, see the speed. raylib and the GPU engine share the graphics chip, and
// handover.h says how.
//
// Controls
//   LEFT / RIGHT  pick a prompt
//   UP / DOWN     temperature. After a story: scroll it
//   + / -         engine: CPU, split (GPU classifier), GPU fast or GPU exact
//   A             tell a story
//   B             stop the current story
//   1             back to the menu after a story. In the menu, when the card has pictures for a portrait:
//                 the demo, where every engine tells the same short story and a table shows their speeds
//   2             save a screenshot to SD:/llama/screenshot_001.bmp, then _002 and so on
//   HOME          back to the Homebrew Channel
//
// A GameCube pad in any port works too: D-pad, A and B as above, R / L for + / -, Y for 1, Z for 2,
// and START held for a second for HOME.
//
// Expects SD:/llama/model.bin and SD:/llama/tokenizer.bin, like the console app (USB storage works too).
// If there is a font at SD:/llama/ui/font.ttf, the menu and the story are drawn in it (see text.h).
// Every run writes SD:/llama/ui_log.txt: the model, free memory, and each story with its speed. If
// SD:/llama/autoplay.txt exists, it tells one story at boot without waiting for a button (see
// read_autoplay).

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <SDL.h> // renames main(): SDL's own Wii main() sets up the Wii Remotes and mounts the SD card first
#include <raylib.h>

#include "engine.h"
#include "handover.h"
#include "portrait.h"
#include "story.h"
#include "text.h"
#include "wii.h"

#define SCREEN_W 640
#define SCREEN_H 480
#define MARGIN 40 // TVs crop the edges
#define STORY_W (SCREEN_W - 2 * MARGIN - 12) // the scroll bar has the 12 pixels on the right
#define REDRAW_MS 250      // between two redraws of a story being told. A redraw costs the engine 2 to 4 ms
#define START_HOLD_MS 1000 // START has to stay down this long to exit: a tap that ends the app looks like a crash
#define NOTE_MS 3000
#define EXIT_HINT "HOME, or hold START: exit"

static const Color BACKGROUND = {0, 0, 0, 255}; // solid black, and no effects on it: this screen is for reading
static const Color BAND = {40, 40, 40, 255};    // behind the fastest engine's row in the demo's table

// Where things sit, from the top of the screen down. BUILTIN_FONT is for raylib's built-in font. For a font
// from the card the numbers are worked out from its line heights, in card_font_layout().
typedef struct {
    int subtitle_y;                          // the line under the app's name
    int info_y, info_step, menu_rule_y;      // menu: two lines about the model and the memory, and the rule under them
    int option_y, option_step, option_value; // menu: the first choice, from one to the next, from a label to its value
    int go_y;                                // menu: "A: tell a story"
    int status_y, story_rule_y;              // story: its second line, and the rule under it
    int story_y, row_h, rows;                // story: its text
    int hint_y, hint_step;                   // the two lines at the bottom
    int gap[2];                              // between two items on one line, in small and in body text
    int story_x, story_w;                    // story: its text's left edge, and how wide a line may be
} Layout;

static const Layout BUILTIN_FONT = {74, 96, 14, 130, 146, 60,     14,     340, 64,
                                    92, 102, 24, 12, 408, 14, {32, 40}, MARGIN, STORY_W};
static Layout card_font; // card_font_layout() fills it once the font is loaded
static const Layout *at = &BUILTIN_FONT;

// A font from the card: everything follows from how tall its three kinds of line are (text.c has the
// numbers), so another size there needs no new numbers here. The story gets as many rows as fit above the
// hints, and the menu's choices spread out over the room that smaller letters leave.
static void card_font_layout(Layout *l) {
    int small = text_height(TEXT_SMALL), body = text_height(TEXT_BODY), title = text_height(TEXT_TITLE);

    l->subtitle_y = MARGIN + title + 4;
    l->info_y = l->subtitle_y + small + 8;
    l->info_step = small + 2;
    l->menu_rule_y = l->info_y + 2 * l->info_step + 6;
    l->hint_step = small + 1;
    l->hint_y = SCREEN_H - MARGIN - 1 - small - l->hint_step;

    // menu: three choices, each a label with its value under it, then "A: tell a story" and 30 pixels of nothing
    l->option_y = l->menu_rule_y + 12;
    l->option_value = small + 2;
    l->option_step = l->option_value + body + 14;
    int spare = l->hint_y - 30 - (l->option_y + 3 * l->option_step + 10 + body);
    if (spare > 0) l->option_step += spare / 3;
    l->go_y = l->option_y + 3 * l->option_step + 10;

    // story: two lines on top, a rule, the text
    l->status_y = MARGIN + body + 2;
    l->story_rule_y = l->status_y + body + 5;
    l->story_y = l->story_rule_y + 7;
    l->row_h = body;
    l->rows = (l->hint_y - 12 - l->story_y) / body;
    if (l->rows < 1) l->rows = 1;

    // three letters wide, in a monospaced font whose letters are half as wide as its lines are tall
    l->gap[TEXT_SMALL] = 3 * small / 2;
    l->gap[TEXT_BODY] = 3 * body / 2;
    l->story_x = MARGIN;
    l->story_w = STORY_W;
}

// With pictures for a portrait on the card (portrait.h), the screens after the loading are laid out in two
// framed panels under a line with the app's name: the menu or the story on the left, the portrait on the
// right with a box of two lines under it. Under the panels a story has a bar that shows how full the
// model's context is. The panels are made for a font from the card: its small letters leave the room.
#define PANEL_TOP 72
#define PANEL_BOTTOM 374
#define PANEL_PAD 8                                     // between a panel's frame and what is in it
#define PORTRAIT_X (SCREEN_W - MARGIN - PORTRAIT_W - 2) // the picture's left edge. Its frame is 2 pixels wider all round
#define LEFT_PANEL_W (PORTRAIT_X - 2 - 8 - MARGIN)      // 8 pixels between the two panels

static int panels; // the screens are laid out that way
static Layout panel_font;

static void panel_layout(Layout *l) {
    int small = text_height(TEXT_SMALL), body = text_height(TEXT_BODY);
    *l = card_font; // the hints and the gaps stay as they are

    // menu: a line each about the model, the memory and the GPU, a rule, the three choices, "A: tell a story"
    l->info_y = PANEL_TOP + PANEL_PAD;
    l->info_step = small + 2;
    l->menu_rule_y = l->info_y + 3 * l->info_step + 4;
    l->option_y = l->menu_rule_y + 12;
    l->option_value = small + 2;
    l->option_step = l->option_value + body + 14;
    int spare = PANEL_BOTTOM - PANEL_PAD - (l->option_y + 3 * l->option_step + 10 + body);
    if (spare > 0) l->option_step += spare / 3;
    l->go_y = l->option_y + 3 * l->option_step + 10;

    // story: the engine's name, a rule, the text
    l->story_rule_y = PANEL_TOP + 6 + body + 4;
    l->story_y = l->story_rule_y + 5;
    l->story_x = MARGIN + PANEL_PAD;
    l->story_w = LEFT_PANEL_W - 2 * PANEL_PAD - 10; // the scroll bar has the 10 pixels on the right
    l->row_h = body;
    l->rows = (PANEL_BOTTOM - 6 - l->story_y) / body;
    if (l->rows < 1) l->rows = 1;
}

static const char *const PROMPTS[] = {
    "Once upon a time",
    "The grumpy turtle king",
    "One day, a little girl named Lily",
    "Tom and his dog went to the park",
    "There was a brave little robot",
    "", // the model picks
};
#define PROMPT_COUNT ((int)(sizeof(PROMPTS) / sizeof(PROMPTS[0])))

// What the player picked in the menu.
static int prompt_index, engine;
static int temperature = 8; // in tenths, 0 to 15

// autoplay.txt, see read_autoplay.
static struct {
    int on, screenshot, poweroff, selftest, midshot, stop, shots, demo;
} autoplay;

// ----------------------------------------------------------------------------
// the log on the card

static FILE *log_file;

// Written through to the card line by line, so a crash or hang still leaves the log.
static void log_text(const char *prefix, const char *text) {
    if (!log_file) return;
    fputs(prefix, log_file);
    fputs(text, log_file);
    fputc('\n', log_file);
    fflush(log_file);
    fsync(fileno(log_file));
}

static void say(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void say(const char *fmt, ...) {
    char text[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(text, sizeof(text), fmt, args);
    va_end(args);
    log_text("", text);
}

static void log_raylib(int level, const char *text, va_list args) {
    char line[512];
    vsnprintf(line, sizeof(line), text, args);
    log_text(level >= LOG_WARNING ? "raylib warning: " : "raylib: ", line);
}

static void log_memory(const char *when) {
    unsigned mem1, mem2;
    wii_free_memory(&mem1, &mem2);
    say("memory %s: free MEM1 %u KB, MEM2 %u KB", when, mem1, mem2);
}

// ----------------------------------------------------------------------------
// frames and buttons

static unsigned held, pressed;    // buttons down at the latest read, and those that were up at the read before
static unsigned long start_since; // when START went down, 0 while it is up
static const char *quit;          // what asked to leave, for the log. Once it is set, leave at the next chance
static const char BY_AUTOPLAY[] = "the poweroff line in autoplay.txt";

static void read_buttons(void) {
    unsigned now = wii_buttons();
    unsigned long ms = wii_clock_ms();
    pressed = now & ~held;
    held = now;
    if (!(held & BTN_START)) start_since = 0;
    else if (!start_since) start_since = ms ? ms : 1;
    if (quit) return;
    if (pressed & BTN_HOME) quit = "HOME";
    else if (start_since && ms - start_since >= START_HOLD_MS) quit = "START, held";
    else if (WindowShouldClose()) quit = "the console's reset button";
}

// Every frame goes through these two. gpu_ui_turn() takes the graphics chip back from the engine.
static void begin_frame(void) {
    gpu_ui_turn();
    BeginDrawing();
    ClearBackground(BACKGROUND);
}

static void end_frame(void) {
    EndDrawing(); // shows the frame and polls for input, which has SDL scan the controllers
    read_buttons();
}

static void leave(void) {
    say("leaving after %.1f s: %s", GetTime(), quit ? quit : BY_AUTOPLAY);
    gpu_ui_turn();
    CloseWindow();
    if (log_file) fclose(log_file);
    if (autoplay.poweroff) wii_poweroff();
    exit(0);
}

static const char *card_path(const char *name) { return TextFormat("%s/llama/%s", engine_root(), name); }

static int save_screen(const char *name) {
    const char *path = card_path(name);
    int failed = wii_save_screen(path);
    say(failed ? "could not save %s" : "saved %s", path);
    return failed;
}

static char note[96]; // a line shown above the hints for a moment
static unsigned long note_until;

// The button's pictures are numbered, screenshot_001.bmp and up. A number whose file is on the card already is
// skipped, so a picture never replaces an older one.
static void screenshot_button(void) {
    static int number;
    char name[32];
    int taken;
    do {
        snprintf(name, sizeof(name), "screenshot_%03d.bmp", ++number);
        FILE *f = number < 999 ? fopen(card_path(name), "rb") : NULL;
        taken = f != NULL;
        if (f) fclose(f);
    } while (taken);
    snprintf(note, sizeof(note), save_screen(name) ? "could not save %s" : "saved %s", card_path(name));
    note_until = wii_clock_ms() + NOTE_MS;
}

// Draws a line of items, small or body text. A tab in the text parts two items, and they get the same gap in
// every font: a row of spaces is wide in a monospaced font and narrow in raylib's own.
static void draw_items(int kind, const char *text, int x, int y, Color color) {
    char item[96];
    for (const char *end; *text; text = *end ? end + 1 : end) {
        end = strchr(text, '\t');
        if (!end) end = text + strlen(text);
        snprintf(item, sizeof(item), "%.*s", (int)(end - text), text);
        text_draw(kind, item, x, y, color);
        x += text_width(kind, item) + at->gap[kind];
    }
}

// Two lines at the bottom say what the buttons do. A note takes the first one's place while it shows.
static void draw_hints(const char *first, const char *second) {
    if (note_until && wii_clock_ms() < note_until) text_draw(TEXT_SMALL, note, MARGIN, at->hint_y, YELLOW);
    else draw_items(TEXT_SMALL, first, MARGIN, at->hint_y, GRAY);
    draw_items(TEXT_SMALL, second, MARGIN, at->hint_y + at->hint_step, GRAY);
}

static void draw_title(void) {
    text_draw(TEXT_TITLE, "iiama2.c", MARGIN, MARGIN, GREEN);
    text_draw(TEXT_SMALL, "a tiny language model on a 2006 game console", MARGIN, at->subtitle_y, GRAY);
}

static int measure(const char *text) { return text_width(TEXT_BODY, text); }

// ----------------------------------------------------------------------------
// the parts of the screens with panels

static void draw_box(int x, int y, int w, int h) {
    DrawRectangle(x, y, w, 1, DARKGRAY);
    DrawRectangle(x, y + h - 1, w, 1, DARKGRAY);
    DrawRectangle(x, y + 1, 1, h - 2, DARKGRAY);
    DrawRectangle(x + w - 1, y + 1, 1, h - 2, DARKGRAY);
}

// The line on top: the app's name, what it is, and on the right what it is doing.
static void draw_panel_title(const char *doing, Color color) {
    text_draw(TEXT_TITLE, "iiama2.c", MARGIN, MARGIN, GREEN);
    text_draw(TEXT_SMALL, "a tiny language model on a 2006 game console", MARGIN + text_width(TEXT_TITLE, "iiama2.c") + 14,
              MARGIN + text_height(TEXT_TITLE) - text_height(TEXT_SMALL) - 1, GRAY);
    text_draw(TEXT_BODY, doing, SCREEN_W - MARGIN - text_width(TEXT_BODY, doing),
              MARGIN + text_height(TEXT_TITLE) - text_height(TEXT_BODY), color);
    DrawRectangle(MARGIN, PANEL_TOP - 8, SCREEN_W - 2 * MARGIN, 1, DARKGRAY);
}

// The right panel: a picture, and a box under it with a word and a line.
static void draw_portrait_panel(int picture, const char *word, Color color, const char *line) {
    int x = PORTRAIT_X - 2, w = PORTRAIT_W + 4, box_y = PANEL_TOP + PORTRAIT_H + 4 + 4;
    draw_box(x, PANEL_TOP, w, PORTRAIT_H + 4);
    portrait_draw(picture, PORTRAIT_X, PANEL_TOP + 2);
    draw_box(x, box_y, w, PANEL_BOTTOM - box_y);
    text_draw(TEXT_SMALL, word, x + PANEL_PAD, box_y + 7, color);
    text_draw(TEXT_BODY, line, x + PANEL_PAD, box_y + 7 + text_height(TEXT_SMALL) + 3, RAYWHITE);
}

// Under the panels: a bar that is full at `total`, with a label in front of it and its percentage behind it, and
// on the right the temperature the story is told at.
static void draw_bar(const char *label, int filled, int total, double told_at) {
    int y = PANEL_BOTTOM + 10, x = MARGIN + 100, w = 300;
    if (filled > total) filled = total;
    text_draw(TEXT_SMALL, label, MARGIN, y, GRAY);
    draw_box(x, y + 1, w, 10);
    DrawRectangle(x + 2, y + 3, (w - 4) * filled / total, 6, GREEN);
    text_draw(TEXT_SMALL, TextFormat("%d%%", 100 * filled / total), x + w + 10, y, GRAY);
    const char *right = TextFormat("TEMPERATURE %.1f", told_at);
    text_draw(TEXT_SMALL, right, SCREEN_W - MARGIN - text_width(TEXT_SMALL, right), y, GRAY);
}

// How much of the model's context the story has used.
static void draw_context_bar(int tokens) {
    int context = engine_context();
    if (tokens > context) tokens = context;
    draw_bar(TextFormat("TOKENS %d/%d", tokens, context), tokens, context, temperature / 10.0);
}

// The model's size, which is how engine_model_note() begins: "15.2M params".
static const char *model_size(void) {
    static char size[32];
    snprintf(size, sizeof(size), "%.*s", (int)strcspn(engine_model_note(), ","), engine_model_note());
    return size;
}

// ----------------------------------------------------------------------------
// screens before the menu

static Story story; // also wraps the message on the screen below

// Shows why the app cannot go on, until the player leaves.
static void fail(const char *message) {
    say("giving up: %s", message);
    SDL_GL_SetSwapInterval(1); // back to one frame per TV frame, whatever was going on
    story_clear(&story);
    story_append(&story, message);
    int lines = story_wrap(&story, SCREEN_W - 2 * MARGIN, measure);
    for (int frame = 0;; frame++) {
        begin_frame();
        draw_title();
        text_draw(TEXT_BODY, "Cannot go on", MARGIN, 130, RED);
        for (int i = 0; i < lines && i < 8; i++) {
            char line[256];
            story_line(&story, i, line, sizeof(line));
            text_draw(TEXT_BODY, line, MARGIN, 142 + text_height(TEXT_BODY) + i * at->row_h, RAYWHITE);
        }
        draw_hints("", EXIT_HINT);
        end_frame();
        if (frame == 0 && autoplay.screenshot) save_screen("ui_error.bmp");
        if (quit || (frame > 0 && autoplay.poweroff)) leave();
    }
}

static void draw_loading(const char *what, int percent) {
    begin_frame();
    draw_title();
    text_draw(TEXT_BODY, what, MARGIN, 200, RAYWHITE);
    if (percent >= 0) {
        int w = SCREEN_W - 2 * MARGIN, y = 212 + text_height(TEXT_BODY);
        DrawRectangleLines(MARGIN, y, w, 24, GRAY);
        DrawRectangle(MARGIN + 3, y + 3, (w - 6) * percent / 100, 18, GREEN);
        text_draw(TEXT_BODY, TextFormat("%d%%", percent), MARGIN, y + 32, GRAY);
    }
    draw_hints("", EXIT_HINT);
    end_frame();
    if (quit) leave();
}

static void on_load_progress(int percent) {
    static int shown = -1, shot;
    if (percent == shown) return;
    shown = percent;
    draw_loading("Loading the model", percent);
    if (autoplay.screenshot && percent >= 50 && !shot) {
        shot = 1;
        save_screen("ui_loading.bmp");
    }
}

// ----------------------------------------------------------------------------
// the menu

// One of the menu's choices, between the left and the right edge of where the menu is.
static void draw_option(int row, int left, int right, const char *label, const char *buttons, const char *value) {
    int y = at->option_y + row * at->option_step;
    text_draw(TEXT_SMALL, label, left, y, GRAY);
    text_draw(TEXT_SMALL, buttons, right - text_width(TEXT_SMALL, buttons), y, GRAY);
    text_draw(TEXT_BODY, value, left, y + at->option_value, RAYWHITE);
}

static void draw_menu(void) {
    unsigned mem1, mem2;
    int left = MARGIN, right = SCREEN_W - MARGIN;
    wii_free_memory(&mem1, &mem2);
    begin_frame();
    if (panels) {
        left = at->story_x;
        right = MARGIN + LEFT_PANEL_W - PANEL_PAD;
        draw_panel_title("", GRAY);
        draw_box(MARGIN, PANEL_TOP, LEFT_PANEL_W, PANEL_BOTTOM - PANEL_TOP);
        // the memory and the GPU get a line each here: the panel is too narrow for both in one
        text_draw(TEXT_SMALL, engine_model_note(), left, at->info_y, LIGHTGRAY);
        text_draw(TEXT_SMALL, TextFormat("free: MEM1 %u KB, MEM2 %u KB", mem1, mem2), left, at->info_y + at->info_step,
                  LIGHTGRAY);
        text_draw(TEXT_SMALL, engine_gpu_note(), left, at->info_y + 2 * at->info_step, LIGHTGRAY);
        DrawRectangle(left, at->menu_rule_y, right - left, 1, DARKGRAY);
        draw_portrait_panel(0, "READY", GREEN, model_size());
    } else {
        draw_title();
        text_draw(TEXT_SMALL, engine_model_note(), MARGIN, at->info_y, LIGHTGRAY);
        text_draw(TEXT_SMALL, TextFormat("free: MEM1 %u KB, MEM2 %u KB  |  %s", mem1, mem2, engine_gpu_note()), MARGIN,
                  at->info_y + at->info_step, LIGHTGRAY);
        DrawLine(MARGIN, at->menu_rule_y, SCREEN_W - MARGIN, at->menu_rule_y, DARKGRAY);
    }

    draw_option(0, left, right, "PROMPT", "LEFT / RIGHT",
                TextFormat("<  %s  >", PROMPTS[prompt_index][0] ? PROMPTS[prompt_index] : "(surprise me)"));
    draw_option(1, left, right, "TEMPERATURE", "UP / DOWN",
                TextFormat("%.1f%s", temperature / 10.0, temperature ? "" : "   greedy: the same story every time"));
    draw_option(2, left, right, "ENGINE", "+ / -   or   R / L", TextFormat("<  %s  >", engine_name(engine)));

    text_draw(TEXT_BODY, "A: tell a story", left, at->go_y, YELLOW);
    draw_hints(panels ? "1 / Y: every engine in turn, and a table of their speeds" : "", "2 / Z: screenshot\t" EXIT_HINT);
    end_frame();
}

static void step_engine(int step) {
    do engine = (engine + step + ENGINE_COUNT) % ENGINE_COUNT;
    while (!engine_available(engine));
}

static void menu_buttons(void) {
    if (pressed & BTN_LEFT) prompt_index = (prompt_index + PROMPT_COUNT - 1) % PROMPT_COUNT;
    if (pressed & BTN_RIGHT) prompt_index = (prompt_index + 1) % PROMPT_COUNT;
    if ((pressed & BTN_UP) && temperature < 15) temperature++;
    if ((pressed & BTN_DOWN) && temperature > 0) temperature--;
    if (pressed & BTN_PLUS) step_engine(1);
    if (pressed & BTN_MINUS) step_engine(-1);
    if (pressed & BTN_TWO) screenshot_button();
}

// ----------------------------------------------------------------------------
// the story

enum { TELLING, DONE, STOPPED };

static int top; // the first line of the story on screen

static void draw_story(int state, int tokens, double tok_s) {
    static const char *const STATES[] = {"telling", "done", "stopped"};
    int lines = story_wrap(&story, at->story_w, measure), rows = at->rows;
    int last_top = lines > rows ? lines - rows : 0;
    if (state == TELLING || top > last_top) top = last_top; // a story being told shows its end
    if (top < 0) top = 0;

    begin_frame();
    Color state_color = state == TELLING ? YELLOW : GRAY;
    int right = SCREEN_W - MARGIN; // where the scroll bar ends
    if (panels) {
        // which picture goes with a story being told, a finished one, and one that was stopped
        static const int PICTURES[] = {1, 2, 0};
        static const char *const WORDS[] = {"TELLING", "DONE", "STOPPED"};
        right = MARGIN + LEFT_PANEL_W - PANEL_PAD;
        draw_panel_title(STATES[state], state_color);
        draw_box(MARGIN, PANEL_TOP, LEFT_PANEL_W, PANEL_BOTTOM - PANEL_TOP);
        text_draw(TEXT_BODY, engine_name(engine), at->story_x, PANEL_TOP + 6, GREEN);
        DrawRectangle(at->story_x, at->story_rule_y, right - at->story_x, 1, DARKGRAY);
        draw_portrait_panel(PICTURES[state], WORDS[state], state == TELLING ? YELLOW : state == DONE ? GREEN : GRAY,
                            TextFormat("%.1f tok/s", tok_s));
        draw_context_bar(tokens);
    } else {
        text_draw(TEXT_BODY, engine_name(engine), MARGIN, MARGIN, GREEN);
        text_draw(TEXT_BODY, STATES[state], SCREEN_W - MARGIN - text_width(TEXT_BODY, STATES[state]), MARGIN, state_color);
        draw_items(TEXT_BODY, TextFormat("%d tokens\t%.1f tok/s\ttemperature %.1f", tokens, tok_s, temperature / 10.0),
                   MARGIN, at->status_y, YELLOW);
        DrawLine(MARGIN, at->story_rule_y, SCREEN_W - MARGIN, at->story_rule_y, DARKGRAY);
    }

    for (int row = 0; row < rows && top + row < lines; row++) {
        char line[256];
        story_line(&story, top + row, line, sizeof(line));
        text_draw(TEXT_BODY, line, at->story_x, at->story_y + row * at->row_h, RAYWHITE);
    }
    if (lines > rows) { // a scroll bar: how much of the story is on screen, and which part
        int track = rows * at->row_h - 4, x = right - 4;
        DrawRectangle(x, at->story_y, 4, track, DARKGRAY);
        DrawRectangle(x, at->story_y + track * top / lines, 4, track * rows / lines, LIGHTGRAY);
    }

    if (state == TELLING) draw_hints("", "B: stop\t" EXIT_HINT);
    else
        draw_hints(lines > rows ? "A: another story\t1 / Y: menu\tUP / DOWN: scroll" : "A: another story\t1 / Y: menu",
                   "2 / Z: screenshot\t" EXIT_HINT);
    end_frame();
}

// The story being told: who draws it, and what telling it cost besides the engine's own work.
static struct {
    void (*show)(int tokens, double tok_s); // puts the story so far on the screen: the story's screen, or the demo's
    const char *shot_name;           // autoplay's "midshot": the screen is saved under this name ...
    int shot_at;                     // ... once the story has this many pieces. 0: never
    int stop_at;                     // autoplay's "stop": the story is stopped at this many pieces. 0: never
    unsigned long called_ms;         // when the engine was asked for the story
    int pieces;                      // so far
    unsigned long first_ms;          // when the first piece came. The speed counts from there, as the engine's does
    unsigned long drawn_ms;          // when the story was last redrawn
    int stopped;                     // by B
    int redraws, polls;              // after the first piece: the engine's clock starts there
    unsigned long long redraw_us, worst_us, poll_us;
    int midshot_done;
} telling;

// The engine calls this with every piece of the story.
static int on_piece(const char *piece, void *user) {
    (void)user;
    unsigned long now = wii_clock_ms();
    unsigned long long t0 = wii_clock_us();
    story_append(&story, piece);
    if (telling.pieces++ == 0) telling.first_ms = now;
    int redraw = telling.pieces == 1 || now - telling.drawn_ms >= REDRAW_MS;
    if (redraw) {
        telling.show(telling.pieces, now > telling.first_ms ? (telling.pieces - 1) * 1000.0 / (now - telling.first_ms) : 0.0);
    } else {
        // Between redraws only the controllers are read, so that a short tap on B is not missed.
        PollInputEvents();
        read_buttons();
    }
    unsigned long long us = wii_clock_us() - t0;
    if (telling.pieces > 1 && redraw) {
        telling.redraws++;
        telling.redraw_us += us;
        if (us > telling.worst_us) telling.worst_us = us;
    } else if (telling.pieces > 1) {
        telling.polls++;
        telling.poll_us += us;
    }
    if (redraw && telling.shot_at && telling.pieces >= telling.shot_at && !telling.midshot_done) {
        telling.midshot_done = 1;
        save_screen(telling.shot_name);
    }
    if (redraw) telling.drawn_ms = wii_clock_ms();
    if ((pressed & BTN_B) || (telling.stop_at && telling.pieces >= telling.stop_at)) telling.stopped = 1;
    return telling.stopped || quit != NULL;
}

static int stories;
static EngineRun run; // the latest story's

static void show_story(int tokens, double tok_s) { draw_story(TELLING, tokens, tok_s); }

static void tell_story(void) {
    story_clear(&story);
    memset(&telling, 0, sizeof(telling));
    telling.show = show_story;
    telling.shot_name = "ui_telling.bmp";
    telling.shot_at = autoplay.on ? autoplay.midshot : 0;
    telling.stop_at = autoplay.on ? autoplay.stop : 0;
    say("story %d: engine %d \"%s\", prompt \"%s\", temperature %.1f", ++stories, engine, engine_name(engine),
        PROMPTS[prompt_index], temperature / 10.0);
    SDL_GL_SetSwapInterval(0);   // no wait for the TV's next frame: the story should not stall on it
    draw_story(TELLING, 0, 0.0); // the screen changes at once, though the first piece can take a while
    telling.called_ms = wii_clock_ms();
    engine_tell(engine, PROMPTS[prompt_index], temperature / 10.0f, 0, on_piece, NULL, &run);
    SDL_GL_SetSwapInterval(1);
    if (run.tokens < 0) fail(engine_error());

    say("  %d tokens, %lu ms after the first one, %.2f tok/s, %s", run.tokens, run.gen_ms, run.tok_s,
        telling.stopped || quit ? "stopped by the player" : run.tokens >= engine_context() ? "the context is full" : "ended by the model");
    if (engine_gpu_stats()[0]) say("  %s", engine_gpu_stats());
    double ui_ms = (telling.redraw_us + telling.poll_us) / 1000.0;
    say("  redraws: %d, %.2f ms each, worst %.2f ms | reads of the controllers between them: %d, %.3f ms each | "
        "the engine without both: %.2f tok/s",
        telling.redraws, telling.redraws ? telling.redraw_us / 1000.0 / telling.redraws : 0.0, telling.worst_us / 1000.0,
        telling.polls, telling.polls ? telling.poll_us / 1000.0 / telling.polls : 0.0,
        run.tokens > 1 && run.gen_ms > ui_ms ? (run.tokens - 1) * 1000.0 / (run.gen_ms - ui_ms) : 0.0);
    log_text("  text: ", story.text);
}

// The finished story stays up. Returns 1 for another story, 0 for the menu.
static int after_story(void) {
    int state = telling.stopped ? STOPPED : DONE, scroll_held = 0, scrolled = 0, shots = 0, next = -1, frames = 0;
    unsigned long start = wii_clock_ms();
    for (int frame = 0; next < 0 && !quit; frame++) {
        draw_story(state, run.tokens, run.tok_s);
        frames++;
        if (frame == 0 && autoplay.on) {
            autoplay.on = 0;
            if (autoplay.screenshot) save_screen("ui_story.bmp");
            for (; shots < autoplay.shots; shots++) screenshot_button();
            if (autoplay.poweroff && !quit) quit = BY_AUTOPLAY; // leave() turns the console off
        }
        if (pressed & BTN_A) next = 1;
        else if (pressed & BTN_ONE) next = 0;
        if (pressed & BTN_TWO) {
            screenshot_button();
            shots++;
        }
        // One line per press, and after a third of a second a line every 4 frames while the button stays down.
        int step = (held & BTN_DOWN ? 1 : 0) - (held & BTN_UP ? 1 : 0);
        if (step && (scroll_held == 0 || (scroll_held >= 20 && scroll_held % 4 == 0))) {
            top += step;
            scrolled++;
        }
        scroll_held = step ? scroll_held + 1 : 0;
    }
    if (quit) next = -1;
    // for whoever reads the log: which of this screen's buttons got used, and whether its frames kept up with
    // the TV's 60 a second (16.7 ms each)
    say("  afterwards: %d scroll steps, %d screenshots, then %s | %d frames, %.1f ms each", scrolled, shots,
        next == 1 ? "another story" : next == 0 ? "the menu" : "the exit", frames,
        frames ? (wii_clock_ms() - start) / (double)frames : 0.0);
    if (next < 0) leave();
    return next;
}

// ----------------------------------------------------------------------------
// the demo: every engine tells the same short story, and a table shows their speeds

#define DEMO_TOKENS 64 // a story's length here, the console app's bench's

enum { DEMO_RUNNING, DEMO_DONE, DEMO_STOPPED };

typedef struct {
    int ran; // the row has its numbers
    int tokens;
    unsigned long first_ms; // from asking the engine for the story to its first token
    double tok_s;
} DemoRow;

static struct {
    DemoRow rows[ENGINE_COUNT]; // the CPU's is the first: the others' time for a token is compared with its
    int engines, done;          // how many engines there are, and how many have told their story
    int now;                    // the engine at work, or the one that was stopped
    int best;                   // the row with the most tokens a second so far, -1 before the first
    int told;                   // tokens of the engines that are done
    int shot;                   // autoplay's midshot is taken
} demo;

// A number of the table. It ends at x.
static void draw_cell(const char *text, int x, int y, Color color) {
    text_draw(TEXT_BODY, text, x - text_width(TEXT_BODY, text), y, color);
}

// The left panel has the table and, under it, the story of the engine at work. `tokens` and `tok_s` are that
// story's so far.
static void draw_demo(int state, int tokens, double tok_s) {
    static const char *const STATES[] = {"bench", "results", "stopped"};
    static const char *const HEADINGS[] = {"1ST MS", "TOK/S", "D MS", "N"};
    static const int ENDS[] = {19, 29, 38, 45}; // where each column ends, in letters from the left
    int small = text_height(TEXT_SMALL), body = text_height(TEXT_BODY), letter = text_width(TEXT_BODY, "0");
    int left = at->story_x, right = MARGIN + LEFT_PANEL_W - PANEL_PAD;

    begin_frame();
    draw_panel_title(STATES[state], state == DEMO_RUNNING ? YELLOW : GRAY);
    draw_box(MARGIN, PANEL_TOP, LEFT_PANEL_W, PANEL_BOTTOM - PANEL_TOP);
    text_draw(TEXT_BODY, TextFormat("Every engine, %d tokens each, greedy", DEMO_TOKENS), left, PANEL_TOP + 6, GREEN);
    DrawRectangle(left, at->story_rule_y, right - left, 1, DARKGRAY);

    int y = at->story_rule_y + 6;
    text_draw(TEXT_SMALL, "ENGINE", left, y, GRAY);
    for (int c = 0; c < 4; c++)
        text_draw(TEXT_SMALL, HEADINGS[c], left + ENDS[c] * letter - text_width(TEXT_SMALL, HEADINGS[c]), y, GRAY);
    y += small + 4;
    for (int e = 0; e < ENGINE_COUNT; e++) {
        if (!engine_available(e)) continue;
        const DemoRow *row = &demo.rows[e];
        int at_work = state == DEMO_RUNNING && e == demo.now;
        Color color = row->ran ? RAYWHITE : at_work ? YELLOW : GRAY;
        if (row->ran && e == demo.best) DrawRectangle(left - 3, y - 1, right - left + 6, body + 2, BAND);
        text_draw(TEXT_BODY, engine_short_name(e), left, y, color);
        if (row->ran) {
            draw_cell(TextFormat("%lu", row->first_ms), left + ENDS[0] * letter, y, color);
            draw_cell(TextFormat("%.2f", row->tok_s), left + ENDS[1] * letter, y, e == demo.best ? GREEN : color);
            // how many ms a token takes more or less than the CPU's
            double base = demo.rows[0].tok_s;
            double d_ms = e > 0 && row->tok_s > 0.0 && base > 0.0 ? 1000.0 / row->tok_s - 1000.0 / base : 0.0;
            Color d_color = d_ms <= -0.05 ? GREEN : d_ms >= 0.05 ? YELLOW : color;
            if (e == 0) draw_cell("base", left + ENDS[2] * letter, y, GRAY);
            else draw_cell(TextFormat("%+.1f", d_ms), left + ENDS[2] * letter, y, d_color);
            draw_cell(TextFormat("%d", row->tokens), left + ENDS[3] * letter, y, color);
        } else if (at_work && tokens > 0) {
            draw_cell(TextFormat("%lu", telling.first_ms - telling.called_ms), left + ENDS[0] * letter, y, color);
            draw_cell(TextFormat("%.2f", tok_s), left + ENDS[1] * letter, y, color);
            draw_cell(TextFormat("%d", tokens), left + ENDS[3] * letter, y, color);
        } else if (state == DEMO_STOPPED && e == demo.now) {
            draw_cell("stopped", left + ENDS[3] * letter, y, GRAY);
        }
        y += body + 3;
    }
    DrawRectangle(left, y + 2, right - left, 1, DARKGRAY);
    y += 8;

    int lines = story_wrap(&story, at->story_w, measure), rows = (PANEL_BOTTOM - 6 - y) / at->row_h;
    int first = lines > rows ? lines - rows : 0; // too long for the room: its end shows
    for (int i = 0; i < rows && first + i < lines; i++) {
        char line[256];
        story_line(&story, first + i, line, sizeof(line));
        text_draw(TEXT_BODY, line, left, y + i * at->row_h, RAYWHITE);
    }

    const char *fastest =
        demo.best < 0 ? "" : TextFormat("%s, %.2f tok/s", engine_short_name(demo.best), demo.rows[demo.best].tok_s);
    if (state == DEMO_RUNNING) {
        const char *which = TextFormat("ENGINE %d OF %d", demo.done + 1, demo.engines);
        draw_portrait_panel(1, which, YELLOW, TextFormat("%.1f tok/s", tok_s));
    } else if (state == DEMO_DONE) {
        draw_portrait_panel(2, "BEST", GREEN, fastest);
    } else {
        draw_portrait_panel(0, "STOPPED", GRAY, fastest);
    }
    int total = demo.engines * DEMO_TOKENS, filled = state == DEMO_DONE ? total : demo.told + tokens;
    draw_bar(TextFormat("ENGINES %d/%d", demo.done, demo.engines), filled, total, 0.0);

    if (state == DEMO_RUNNING) draw_hints("", "B: stop\t" EXIT_HINT);
    else draw_hints("A: again\t1 / Y: menu", "2 / Z: screenshot\t" EXIT_HINT);
    end_frame();
}

static void show_demo(int tokens, double tok_s) { draw_demo(DEMO_RUNNING, tokens, tok_s); }

// Every engine in turn, the CPU first. Returns how it ended: DEMO_DONE or DEMO_STOPPED.
static int run_demo(void) {
    static int demos;
    static char cpu_story[1024]; // for the log: how long the other engines tell the CPU's story
    memset(&demo, 0, sizeof(demo));
    demo.best = -1;
    for (int e = 0; e < ENGINE_COUNT; e++) demo.engines += engine_available(e);
    say("demo %d: %d engines, prompt \"%s\", %d tokens each, greedy", ++demos, demo.engines, PROMPTS[prompt_index],
        DEMO_TOKENS);
    SDL_GL_SetSwapInterval(0); // as for a story: no wait for the TV's next frame

    int state = DEMO_DONE;
    for (int e = 0; e < ENGINE_COUNT; e++) {
        if (!engine_available(e)) continue;
        demo.now = e;
        story_clear(&story);
        memset(&telling, 0, sizeof(telling));
        telling.show = show_demo;
        telling.shot_name = "ui_demo_running.bmp";
        // autoplay's "midshot N" and "stop N" count all the demo's tokens: they can fall into any engine's story
        if (autoplay.on && !demo.shot && autoplay.midshot > demo.told) telling.shot_at = autoplay.midshot - demo.told;
        if (autoplay.on && autoplay.stop > demo.told) telling.stop_at = autoplay.stop - demo.told;
        draw_demo(DEMO_RUNNING, 0, 0.0);
        telling.called_ms = wii_clock_ms();
        engine_tell(e, PROMPTS[prompt_index], 0.0f, DEMO_TOKENS, on_piece, NULL, &run);
        if (run.tokens < 0) fail(engine_error());
        demo.shot |= telling.midshot_done;
        if (telling.stopped || quit) {
            say("  engine %d \"%s\": stopped by the player after %d tokens", e, engine_name(e), run.tokens);
            state = DEMO_STOPPED;
            break;
        }

        DemoRow *row = &demo.rows[e];
        row->ran = 1;
        row->tokens = run.tokens;
        row->tok_s = run.tok_s;
        row->first_ms = telling.pieces ? telling.first_ms - telling.called_ms : 0;
        if (demo.best < 0 || row->tok_s > demo.rows[demo.best].tok_s) demo.best = e;
        demo.done++;
        demo.told += run.tokens;

        double ui_ms = (telling.redraw_us + telling.poll_us) / 1000.0;
        say("  engine %d \"%s\": %d tokens, the first after %lu ms, then %lu ms, %.2f tok/s", e, engine_name(e), run.tokens,
            row->first_ms, run.gen_ms, run.tok_s);
        if (engine_gpu_stats()[0]) say("    %s", engine_gpu_stats());
        say("    redraws: %d, %.2f ms each, worst %.2f ms | the engine without the screen and the controllers: %.2f tok/s",
            telling.redraws, telling.redraws ? telling.redraw_us / 1000.0 / telling.redraws : 0.0, telling.worst_us / 1000.0,
            run.tokens > 1 && run.gen_ms > ui_ms ? (run.tokens - 1) * 1000.0 / (run.gen_ms - ui_ms) : 0.0);
        if (e == 0) {
            snprintf(cpu_story, sizeof(cpu_story), "%.*s", (int)sizeof(cpu_story) - 1, story.text);
        } else {
            int same = 0;
            while (cpu_story[same] && cpu_story[same] == story.text[same]) same++;
            if (!cpu_story[same] && !story.text[same]) say("    the CPU's story, letter for letter");
            else say("    the CPU's story for the first %d of %d letters", same, story.len);
        }
        log_text("    text: ", story.text);
    }
    SDL_GL_SetSwapInterval(1);
    if (demo.best >= 0)
        say("  the fastest: \"%s\", %.2f tok/s", engine_name(demo.best), demo.rows[demo.best].tok_s);
    return state;
}

// The table stays up. Returns 1 for another run, 0 for the menu.
static int after_demo(int state) {
    int shots = 0, next = -1, frames = 0;
    unsigned long start = wii_clock_ms();
    for (int frame = 0; next < 0 && !quit; frame++) {
        draw_demo(state, 0, 0.0);
        frames++;
        if (frame == 0 && autoplay.on) {
            autoplay.on = 0;
            if (autoplay.screenshot) save_screen("ui_demo.bmp");
            for (; shots < autoplay.shots; shots++) screenshot_button();
            if (autoplay.poweroff && !quit) quit = BY_AUTOPLAY; // leave() turns the console off
        }
        if (pressed & BTN_A) next = 1;
        else if (pressed & BTN_ONE) next = 0;
        if (pressed & BTN_TWO) {
            screenshot_button();
            shots++;
        }
    }
    if (quit) next = -1;
    say("  afterwards: %d screenshots, then %s | %d frames, %.1f ms each", shots,
        next == 1 ? "the demo again" : next == 0 ? "the menu" : "the exit", frames,
        frames ? (wii_clock_ms() - start) / (double)frames : 0.0);
    if (next < 0) leave();
    return next;
}

// ----------------------------------------------------------------------------

// The font is optional, and it comes last: by now the weights have the MEM1 they need, and what the font
// asks for comes from MEM2 (see text.h). So the screens before the menu are in raylib's built-in font.
static void load_font(void) {
    char path[64];
    snprintf(path, sizeof(path), "%s", card_path("ui/font.ttf"));
    FILE *f = fopen(path, "rb");
    if (!f) {
        say("font: no %s, so the text stays in raylib's built-in font", path);
        return;
    }
    fclose(f);
    unsigned long long start = wii_clock_us();
    int failed = text_load(path);
    say("font: %s", text_note());
    if (failed) return;
    card_font_layout(&card_font);
    at = &card_font;
    say("font: the story has %d rows of %d pixels", at->rows, at->row_h);
    say("font: loaded in %llu ms", (wii_clock_us() - start) / 1000);
    log_memory("with the font loaded");
}

// The portrait's pictures are optional too, and come after the font for the same reason. With them the
// screens get their panels.
static void load_portraits(void) {
    if (at != &card_font) return; // the panels are made for the card's font
    unsigned long long start = wii_clock_us();
    int count = portrait_load(card_path("ui"));
    say("portrait: %s", portrait_note());
    if (!count) return;
    panel_layout(&panel_font);
    at = &panel_font;
    panels = 1;
    say("portrait: loaded in %llu ms. The story has %d rows, %d pixels wide", (wii_clock_us() - start) / 1000, at->rows,
        at->story_w);
    log_memory("with the portrait loaded");
}

// autoplay.txt: optional lines "engine N" and "prompt N" (0-based, in menu order) and "temp X", as in the
// console app. "screenshot" saves pictures on the way: ui_loading.bmp, ui_menu.bmp, and ui_story.bmp once
// the story has ended. "poweroff" then turns the console off, which ends a run in the Dolphin emulator.
// For tests: "selftest" logs the sums of the bench's GPU selftest before the menu comes up, "midshot N"
// also saves ui_telling.bmp once that story has N tokens, "stop N" stops it there as B would, and "shots N"
// presses the screenshot button N times on the finished story. "demo" runs the demo in the story's place: its
// pictures are ui_demo_running.bmp and ui_demo.bmp, and the N of "midshot" and "stop" counts the tokens of all
// its engines together.
static void read_autoplay(void) {
    char line[64];
    FILE *f = fopen(card_path("autoplay.txt"), "r");
    if (!f) return;
    autoplay.on = 1;
    while (fgets(line, sizeof(line), f)) {
        int n;
        float x;
        if (sscanf(line, "engine %d", &n) == 1 && n >= 0 && n < ENGINE_COUNT) engine = n;
        if (sscanf(line, "prompt %d", &n) == 1 && n >= 0 && n < PROMPT_COUNT) prompt_index = n;
        if (sscanf(line, "temp %f", &x) == 1 && x >= 0.0f && x <= 1.5f) temperature = (int)(x * 10.0f + 0.5f);
        if (sscanf(line, "midshot %d", &n) == 1 && n > 0) autoplay.midshot = n;
        if (sscanf(line, "stop %d", &n) == 1 && n > 0) autoplay.stop = n;
        if (sscanf(line, "shots %d", &n) == 1 && n > 0) autoplay.shots = n;
        if (strncmp(line, "screenshot", 10) == 0) autoplay.screenshot = 1;
        if (strncmp(line, "poweroff", 8) == 0) autoplay.poweroff = 1;
        if (strncmp(line, "selftest", 8) == 0) autoplay.selftest = 1;
        if (strncmp(line, "demo", 4) == 0) autoplay.demo = 1;
    }
    fclose(f);
}

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;
    int found = engine_find() == 0;
    if (found) log_file = fopen(card_path("ui_log.txt"), "w");
    SetTraceLogCallback(log_raylib);
    engine = -1; // until the GPU is set up: then the fastest engine there is, unless autoplay.txt names one
    if (found) read_autoplay();

    SetConfigFlags(FLAG_VSYNC_HINT); // without it raylib turns vsync off, and SDL then loses the GameCube pad
    InitWindow(SCREEN_W, SCREEN_H, "iiama2.c");
    if (!IsWindowReady()) {
        say("no window, giving up");
        return 1;
    }
    HideCursor(); // SDL draws a pointer into the frame whenever a Wii Remote points at the screen
    say("video: %s", wii_progressive() ? "whole frames (480p)" : "fields (480i)");
    say("video: %s", wii_video_note());
    read_buttons();
    if (!found) fail(engine_error());

    log_memory("at the start");
    SDL_GL_SetSwapInterval(0); // the progress bar should not wait for the TV either
    if (engine_load(on_load_progress)) fail(engine_error());
    say("model: %s", engine_model_note());
    if (engine_folder()[0]) say("model folder: llama/%s", engine_folder());
    log_memory("with the model loaded");
    draw_loading("Uploading the weights to the GPU", -1);
    engine_start_gpu();
    SDL_GL_SetSwapInterval(1);
    say("%s", engine_gpu_note());
    log_memory("with the weights uploaded");
    if (autoplay.selftest) say("%s", engine_selftest());
    load_font();
    load_portraits();
    if (engine < 0 || !engine_available(engine)) engine = engine_fastest();
    if (autoplay.demo && !panels) {
        say("autoplay: no demo without the portrait's pictures, so a story");
        autoplay.demo = 0;
    }

    for (;;) {
        draw_menu();
        if (quit) leave();
        menu_buttons();
        // the demo's table is made for the panels
        int story_wanted = autoplay.on ? !autoplay.demo : (pressed & BTN_A) != 0;
        int demo_wanted = panels && (autoplay.on ? autoplay.demo : (pressed & BTN_ONE) != 0);
        if (!story_wanted && !demo_wanted) continue;
        if (autoplay.on && autoplay.screenshot) save_screen("ui_menu.bmp");
        if (demo_wanted) {
            while (after_demo(run_demo())) {}
        } else {
            do tell_story();
            while (after_story());
        }
    }
}
