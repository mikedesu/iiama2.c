// report.h: send what a run wrote back to a computer over the network, and get a model from there, so that a
// bench on the Wii needs no trip of the SD card. The app is started with a line "report HOST PORT" among its options (main.c), and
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

// The other way round: gets files from tools/wii_send.py listening at host:port and writes them into
// `folder`, which is made if it is not there. `what` is a word for the sender's log. What goes over the
// connection:
//   WIIFETCH 1 <what>\n                                 from here
//   FILE <name> <bytes> <crc32 of the bytes, in hex>\n   from the sender, for each file
//   SEND\n, HAVE\n or NO\n                               from here: SEND and the bytes follow. HAVE: a file of
//                                                        that name with those bytes is there, so none are
//                                                        sent. NO: one with other bytes is there. It stays,
//                                                        and the fetch ends: nothing is ever overwritten
//   END\n                                                from the sender, and OK\n from here
// A file is written under another name and gets its own when it has arrived whole. progress, if given, is
// called with a file's bytes so far and in all. Returns 0 when every file is in the folder.
int report_fetch(const char *host, int port, const char *what, const char *folder,
                 void (*progress)(size_t done, size_t total, void *user));

// One line on how it went so far, for the screen and the log: the console's address and what each step
// took, or the step that failed and libogc's number for why.
const char *report_note(void);

#endif
