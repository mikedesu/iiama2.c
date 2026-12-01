// report.c: see report.h. libogc's network calls go to the Wii's system software (IOS), which has the
// network stack and the wireless driver. Each call is a message to it and blocks until the answer is back.
#include "report.h"

#include <gccore.h>
#include <network.h>
#include <ogc/lwp_watchdog.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static s32 sock = -1;
static char note[200] = "report: not asked for";
static size_t note_len;

static unsigned ms_since(u64 start) { return (unsigned)ticks_to_millisecs(gettime() - start); }

// Adds to the note. A note that is full stays as it is.
static void add_note(const char *format, ...) {
    va_list args;
    va_start(args, format);
    if (note_len < sizeof(note) - 1) {
        int n = vsnprintf(note + note_len, sizeof(note) - note_len, format, args);
        if (n > 0) note_len += (size_t)n < sizeof(note) - note_len ? (size_t)n : sizeof(note) - note_len - 1;
    }
    va_end(args);
}

static void drop(void) {
    if (sock >= 0) net_close(sock);
    sock = -1;
}

// net_send() hands the bytes to IOS in blocks and can come back early.
static int send_all(const void *data, size_t bytes) {
    const u8 *at = data;
    while (bytes > 0) {
        s32 sent = net_send(sock, at, bytes > 16384 ? 16384 : (s32)bytes, 0);
        if (sent <= 0) return sent < 0 ? sent : -1;
        at += sent;
        bytes -= (size_t)sent;
    }
    return 0;
}

static u32 crc32_of(const void *data, size_t bytes) {
    static u32 table[256];
    if (!table[1]) {
        for (u32 i = 0; i < 256; i++) {
            u32 c = i;
            for (int bit = 0; bit < 8; bit++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
    }
    const u8 *at = data;
    u32 crc = 0xFFFFFFFFu;
    while (bytes--) crc = table[(crc ^ *at++) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

int report_open(const char *host, int port, const char *app) {
    note_len = 0;
    note[0] = 0;
    drop();

    // The address this console got, as text. No gateway is asked for: libogc then reads the routing table,
    // which this needs nothing of.
    char own[16] = "";
    u64 start = gettime();
    s32 rc = if_config(own, NULL, NULL, true, 20);
    if (rc < 0) {
        add_note("report: no network (if_config %d after %u ms)", (int)rc, ms_since(start));
        return -1;
    }
    add_note("report: network up in %u ms as %s", ms_since(start), own);

    struct sockaddr_in to;
    memset(&to, 0, sizeof(to));
    to.sin_len = sizeof(to);
    to.sin_family = AF_INET;
    to.sin_port = htons((u16)port);
    if (!inet_aton(host, &to.sin_addr)) {
        add_note(", '%s' is no address", host);
        return -1;
    }
    sock = net_socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
    if (sock < 0) {
        add_note(", no socket (%d)", (int)sock);
        sock = -1;
        return -1;
    }
    start = gettime();
    rc = net_connect(sock, (struct sockaddr *)&to, sizeof(to));
    if (rc < 0) {
        add_note(", no connection to %s:%d (%d after %u ms)", host, port, (int)rc, ms_since(start));
        drop();
        return -1;
    }
    add_note(", connected to %s:%d in %u ms", host, port, ms_since(start));

    char line[80];
    int n = snprintf(line, sizeof(line), "WIIREPORT 1 %.40s\n", app);
    if (send_all(line, (size_t)n)) {
        add_note(", the first line did not go out");
        drop();
        return -1;
    }
    return 0;
}

int report_file(const char *name, const void *data, size_t bytes) {
    if (sock < 0) return -1;
    char line[120];
    u64 start = gettime();
    int n = snprintf(line, sizeof(line), "FILE %.64s %u %08x\n", name, (unsigned)bytes, (unsigned)crc32_of(data, bytes));
    int rc = send_all(line, (size_t)n);
    if (!rc) rc = send_all(data, bytes);
    if (rc) {
        add_note(", %s broke off (%d)", name, rc);
        drop();
        return -1;
    }
    add_note(", %s %u KB in %u ms", name, (unsigned)((bytes + 512) / 1024), ms_since(start));
    return 0;
}

int report_close(void) {
    if (sock < 0) return -1;
    int rc = send_all("END\n", 4);
    // The listener's OK. Until it is here, the last bytes may still be on their way.
    char answer[3] = "";
    int got = 0;
    while (!rc && got < 3) {
        s32 n = net_recv(sock, answer + got, 3 - got, 0);
        if (n <= 0) rc = -1;
        else got += n;
    }
    if (!rc && memcmp(answer, "OK\n", 3) != 0) rc = -1;
    add_note(rc ? ", no OK from the listener" : ", the listener has it all");
    drop();
    return rc;
}

const char *report_note(void) { return note; }
