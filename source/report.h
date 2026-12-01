// report.h: send what a run wrote back to a computer over the network, so that a bench on the Wii needs no
// trip of the SD card. The app is started with a line "report HOST PORT" among its options (main.c), and
// tools/wii_receive.py listens there. An app that was not given that line leaves all of this alone.
//
// What goes over the connection, in this order:
//   WIIREPORT 1 <app>\n
//   FILE <name> <bytes> <crc32 of the bytes, in hex>\n   and then the bytes, for each file
//   END\n
// The listener answers END with OK\n once every file is written and whole.
#ifndef REPORT_H
#define REPORT_H

#include <stddef.h>

// Brings the console's network up and connects to the listener. That takes seconds: after the Homebrew
// Channel has handed over, the wireless has to join again. Returns 0 when connected. Otherwise nothing is
// open, and report_note() says what failed.
int report_open(const char *host, int port, const char *app);

// Sends one file's content. The name is a plain file name: letters, digits, dots, dashes, underscores.
// Returns 0 when all of it went out.
int report_file(const char *name, const void *data, size_t bytes);

// Says that nothing more comes, waits for the listener's OK, and closes. Returns 0 when the OK came:
// the listener then has every file, whole.
int report_close(void);

// One line on how it went so far, for the screen and the log: the console's address and what each step
// took, or the step that failed and libogc's number for why.
const char *report_note(void);

#endif
