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
//   1             back to the menu after a story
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
} Layout;

static const Layout BUILTIN_FONT = {74, 96, 14, 130, 146, 60, 14, 340, 64, 92, 102, 24, 12, 408, 14, {32, 40}};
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
    int on, screenshot, poweroff, selftest, midshot, stop, shots;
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

static void draw_option(int row, const char *label, const char *buttons, const char *value) {
    int y = at->option_y + row * at->option_step;
    text_draw(TEXT_SMALL, label, MARGIN, y, GRAY);
    text_draw(TEXT_SMALL, buttons, SCREEN_W - MARGIN - text_width(TEXT_SMALL, buttons), y, GRAY);
    text_draw(TEXT_BODY, value, MARGIN, y + at->option_value, RAYWHITE);
}

static void draw_menu(void) {
    unsigned mem1, mem2;
    wii_free_memory(&mem1, &mem2);
    begin_frame();
    draw_title();
    text_draw(TEXT_SMALL, engine_model_note(), MARGIN, at->info_y, LIGHTGRAY);
    text_draw(TEXT_SMALL, TextFormat("free: MEM1 %u KB, MEM2 %u KB  |  %s", mem1, mem2, engine_gpu_note()), MARGIN,
              at->info_y + at->info_step, LIGHTGRAY);
    DrawLine(MARGIN, at->menu_rule_y, SCREEN_W - MARGIN, at->menu_rule_y, DARKGRAY);

    draw_option(0, "PROMPT", "LEFT / RIGHT",
                TextFormat("<  %s  >", PROMPTS[prompt_index][0] ? PROMPTS[prompt_index] : "(surprise me)"));
    draw_option(1, "TEMPERATURE", "UP / DOWN",
                TextFormat("%.1f%s", temperature / 10.0, temperature ? "" : "   greedy: the same story every time"));
    draw_option(2, "ENGINE", "+ / -   or   R / L", TextFormat("<  %s  >", engine_name(engine)));

    text_draw(TEXT_BODY, "A: tell a story", MARGIN, at->go_y, YELLOW);
    draw_hints("", "2 / Z: screenshot\t" EXIT_HINT);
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
    int lines = story_wrap(&story, STORY_W, measure), rows = at->rows;
    int last_top = lines > rows ? lines - rows : 0;
    if (state == TELLING || top > last_top) top = last_top; // a story being told shows its end
    if (top < 0) top = 0;

    begin_frame();
    text_draw(TEXT_BODY, engine_name(engine), MARGIN, MARGIN, GREEN);
    text_draw(TEXT_BODY, STATES[state], SCREEN_W - MARGIN - text_width(TEXT_BODY, STATES[state]), MARGIN,
              state == TELLING ? YELLOW : GRAY);
    draw_items(TEXT_BODY, TextFormat("%d tokens\t%.1f tok/s\ttemperature %.1f", tokens, tok_s, temperature / 10.0), MARGIN,
               at->status_y, YELLOW);
    DrawLine(MARGIN, at->story_rule_y, SCREEN_W - MARGIN, at->story_rule_y, DARKGRAY);

    for (int row = 0; row < rows && top + row < lines; row++) {
        char line[256];
        story_line(&story, top + row, line, sizeof(line));
        text_draw(TEXT_BODY, line, MARGIN, at->story_y + row * at->row_h, RAYWHITE);
    }
    if (lines > rows) { // a scroll bar: how much of the story is on screen, and which part
        int track = rows * at->row_h - 4, x = SCREEN_W - MARGIN - 4;
        DrawRectangle(x, at->story_y, 4, track, DARKGRAY);
        DrawRectangle(x, at->story_y + track * top / lines, 4, track * rows / lines, LIGHTGRAY);
    }

    if (state == TELLING) draw_hints("", "B: stop\t" EXIT_HINT);
    else
        draw_hints(lines > rows ? "A: another story\t1 / Y: menu\tUP / DOWN: scroll" : "A: another story\t1 / Y: menu",
                   "2 / Z: screenshot\t" EXIT_HINT);
    end_frame();
}

// What telling the story cost besides the engine's own work.
static struct {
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
        draw_story(TELLING, telling.pieces, now > telling.first_ms ? (telling.pieces - 1) * 1000.0 / (now - telling.first_ms) : 0.0);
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
    if (redraw && autoplay.on && autoplay.midshot && telling.pieces >= autoplay.midshot && !telling.midshot_done) {
        telling.midshot_done = 1;
        save_screen("ui_telling.bmp");
    }
    if (redraw) telling.drawn_ms = wii_clock_ms();
    if ((pressed & BTN_B) || (autoplay.on && autoplay.stop && telling.pieces >= autoplay.stop)) telling.stopped = 1;
    return telling.stopped || quit != NULL;
}

static int stories;
static EngineRun run; // the latest story's

static void tell_story(void) {
    story_clear(&story);
    memset(&telling, 0, sizeof(telling));
    say("story %d: engine %d \"%s\", prompt \"%s\", temperature %.1f", ++stories, engine, engine_name(engine),
        PROMPTS[prompt_index], temperature / 10.0);
    SDL_GL_SetSwapInterval(0);   // no wait for the TV's next frame: the story should not stall on it
    draw_story(TELLING, 0, 0.0); // the screen changes at once, though the first piece can take a while
    engine_tell(engine, PROMPTS[prompt_index], temperature / 10.0f, on_piece, NULL, &run);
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

// autoplay.txt: optional lines "engine N" and "prompt N" (0-based, in menu order) and "temp X", as in the
// console app. "screenshot" saves pictures on the way: ui_loading.bmp, ui_menu.bmp, and ui_story.bmp once
// the story has ended. "poweroff" then turns the console off, which ends a run in the Dolphin emulator.
// For tests: "selftest" logs the sums of the bench's GPU selftest before the menu comes up, "midshot N"
// also saves ui_telling.bmp once that story has N tokens, "stop N" stops it there as B would, and "shots N"
// presses the screenshot button N times on the finished story.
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
    if (engine < 0 || !engine_available(engine)) engine = engine_fastest();

    for (;;) {
        draw_menu();
        if (quit) leave();
        menu_buttons();
        if (!(pressed & BTN_A) && !autoplay.on) continue;
        if (autoplay.on && autoplay.screenshot) save_screen("ui_menu.bmp");
        do tell_story();
        while (after_story());
    }
}
