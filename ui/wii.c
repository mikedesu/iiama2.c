#include "wii.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <gccore.h>
#include <ogc/lwp_watchdog.h>
#include <wiikeyboard/keyboard.h>
#include <wiiuse/wpad.h>

// ----------------------------------------------------------------------------
// controllers

unsigned wii_buttons(void) {
    static const unsigned REMOTE[][2] = {
        {WPAD_BUTTON_LEFT, BTN_LEFT}, {WPAD_BUTTON_RIGHT, BTN_RIGHT}, {WPAD_BUTTON_UP, BTN_UP},
        {WPAD_BUTTON_DOWN, BTN_DOWN}, {WPAD_BUTTON_A, BTN_A},         {WPAD_BUTTON_B, BTN_B},
        {WPAD_BUTTON_PLUS, BTN_PLUS}, {WPAD_BUTTON_MINUS, BTN_MINUS}, {WPAD_BUTTON_1, BTN_ONE},
        {WPAD_BUTTON_2, BTN_TWO},     {WPAD_BUTTON_HOME, BTN_HOME},
    };
    static const unsigned PAD[][2] = {
        {PAD_BUTTON_LEFT, BTN_LEFT}, {PAD_BUTTON_RIGHT, BTN_RIGHT}, {PAD_BUTTON_UP, BTN_UP},
        {PAD_BUTTON_DOWN, BTN_DOWN}, {PAD_BUTTON_A, BTN_A},         {PAD_BUTTON_B, BTN_B},
        {PAD_TRIGGER_R, BTN_PLUS},   {PAD_TRIGGER_L, BTN_MINUS},    {PAD_BUTTON_Y, BTN_ONE},
        {PAD_TRIGGER_Z, BTN_TWO},    {PAD_BUTTON_START, BTN_START},
    };
    unsigned remote = 0, pad = 0, buttons = 0;
    for (int i = 0; i < 4; i++) {
        remote |= WPAD_ButtonsHeld(i);
        pad |= PAD_ButtonsHeld(i);
    }
    for (unsigned i = 0; i < sizeof(REMOTE) / sizeof(REMOTE[0]); i++)
        if (remote & REMOTE[i][0]) buttons |= REMOTE[i][1];
    for (unsigned i = 0; i < sizeof(PAD) / sizeof(PAD[0]); i++)
        if (pad & PAD[i][0]) buttons |= PAD[i][1];
    return buttons;
}

// SDL's Wii video driver asks libwiikeyboard for events every frame, without checking that
// KEYBOARD_Init worked. When it did not, the event queue was never set up and that read
// crashes. The wii-jolt project found this. The Makefile's --wrap options route both calls here.
s32 __real_KEYBOARD_Init(keyPressCallback keypress_cb);
s32 __real_KEYBOARD_GetEvent(keyboard_event *event);

static int keyboard_ok;

s32 __wrap_KEYBOARD_Init(keyPressCallback keypress_cb) {
    s32 rc = __real_KEYBOARD_Init(keypress_cb);
    keyboard_ok = rc >= 0;
    return rc;
}

s32 __wrap_KEYBOARD_GetEvent(keyboard_event *event) { return keyboard_ok ? __real_KEYBOARD_GetEvent(event) : 0; }

// ----------------------------------------------------------------------------
// clock, memory, power

unsigned long wii_clock_ms(void) { return (unsigned long)ticks_to_millisecs(gettime()); }
unsigned long long wii_clock_us(void) { return ticks_to_microsecs(gettime()); }

void wii_free_memory(unsigned *mem1_kb, unsigned *mem2_kb) {
    *mem1_kb = SYS_GetArena1Size() / 1024;
    *mem2_kb = SYS_GetArena2Size() / 1024;
}

void wii_poweroff(void) { SYS_ResetSystem(SYS_POWEROFF, 0, 0); }

int wii_progressive(void) {
    return (VIDEO_GetPreferredMode(NULL)->viTVMode & 3) == VI_PROGRESSIVE; // the mode SDL picked too
}

const char *wii_video_note(void) {
    static char note[200];
    const GXRModeObj *mode = VIDEO_GetPreferredMode(NULL);
    snprintf(note, sizeof(note),
             "the console's settings: TV resolution %s, a %s picture | component cable: %s | "
             "the mode: %dx%d drawn, %dx%d sent, as %dx%d",
             CONF_GetProgressiveScan() > 0 ? "480p" : "480i", CONF_GetAspectRatio() == CONF_ASPECT_16_9 ? "16:9" : "4:3",
             VIDEO_HaveComponentCable() ? "found" : "not found", mode->fbWidth, mode->efbHeight, mode->fbWidth,
             mode->xfbHeight, mode->viWidth, mode->viHeight);
    return note;
}

// ----------------------------------------------------------------------------
// the screen buffer

// The buffer is YUV 4:2:2: Y1 Cb Y2 Cr per pixel pair. From the console app's screenshot.
int wii_save_screen(const char *path) {
    GXRModeObj *mode = VIDEO_GetPreferredMode(NULL); // the one SDL picked too
    int w = mode->fbWidth, h = mode->xfbHeight, row_bytes = w * 3;
    // The buffer SDL showed last. The GPU wrote it behind the CPU's cache, so the cached copy has to go first.
    const uint8_t *xfb = (const uint8_t *)MEM_K1_TO_K0(VIDEO_GetNextFramebuffer());
    DCInvalidateRange((void *)xfb, ((size_t)w * h * VI_DISPLAY_PIX_SZ + 31) & ~(size_t)31);

    unsigned char *row = (unsigned char *)malloc(row_bytes);
    FILE *f = row ? fopen(path, "wb") : NULL;
    if (!f) {
        free(row);
        return -1;
    }
    unsigned file_size = 54 + (unsigned)row_bytes * h;
    unsigned char header[54] = {'B', 'M'};
    unsigned fields[][2] = {{2, file_size}, {10, 54}, {14, 40}, {18, (unsigned)w}, {22, (unsigned)h}, {34, file_size - 54}};
    for (unsigned i = 0; i < sizeof(fields) / sizeof(fields[0]); i++)
        for (int b = 0; b < 4; b++) header[fields[i][0] + b] = (unsigned char)(fields[i][1] >> (8 * b));
    header[26] = 1;  // planes
    header[28] = 24; // bits per pixel
    int ok = fwrite(header, 1, sizeof(header), f) == sizeof(header);
    for (int y = h - 1; y >= 0 && ok; y--) { // BMP rows go bottom-up
        const uint8_t *src = xfb + (size_t)y * w * 2;
        for (int x = 0; x < w; x++) {
            int luma = src[x * 2], cb = src[(x & ~1) * 2 + 1] - 128, cr = src[(x & ~1) * 2 + 3] - 128;
            float yy = 1.164f * (luma - 16);
            int rgb[3] = {(int)(yy + 1.596f * cr), (int)(yy - 0.813f * cr - 0.391f * cb), (int)(yy + 2.018f * cb)};
            for (int c = 0; c < 3; c++) row[x * 3 + 2 - c] = rgb[c] < 0 ? 0 : rgb[c] > 255 ? 255 : rgb[c];
        }
        ok = fwrite(row, 1, row_bytes, f) == (size_t)row_bytes;
    }
    if (fclose(f)) ok = 0;
    free(row);
    return ok ? 0 : -1;
}
