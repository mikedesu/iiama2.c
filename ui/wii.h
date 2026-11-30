// wii.h: the parts of the UI that talk to libogc directly: controllers, the clock, the screen buffer.
// They live apart from main.c so that raylib's names and libogc's never meet in one file.
#ifndef WII_H
#define WII_H

// One set of buttons for the Wii Remote and the GameCube pad, named after the Wii Remote's.
enum {
    BTN_LEFT = 1 << 0,
    BTN_RIGHT = 1 << 1,
    BTN_UP = 1 << 2,
    BTN_DOWN = 1 << 3,
    BTN_A = 1 << 4,
    BTN_B = 1 << 5,
    BTN_PLUS = 1 << 6,   // R on a GameCube pad
    BTN_MINUS = 1 << 7,  // L
    BTN_ONE = 1 << 8,    // Y
    BTN_TWO = 1 << 9,    // Z
    BTN_HOME = 1 << 10,  // Wii Remote only
    BTN_START = 1 << 11, // GameCube pad only
};

// The buttons that are down on any Wii Remote or GameCube pad, as of the latest scan. SDL scans the
// controllers whenever raylib polls for input, which EndDrawing() does: nothing here scans them again.
// A Wii Remote button tapped and let go between two scans still shows as down in the first of them.
unsigned wii_buttons(void);

unsigned long wii_clock_ms(void);
unsigned long long wii_clock_us(void);

// Memory not handed out yet, in KB, in the Wii's two banks.
void wii_free_memory(unsigned *mem1_kb, unsigned *mem2_kb);

// Saves what the TV shows after the latest EndDrawing() as a 24-bit BMP. Returns nonzero on failure.
int wii_save_screen(const char *path);

// Whether the TV gets whole frames (480p), and not two fields of every other line (480i).
int wii_progressive(void);
// One line for the log about why: what the console is set to, and whether it sees a component cable. It
// sends whole frames only with both.
const char *wii_video_note(void);

void wii_poweroff(void);

#endif
