// report.c: see report.h. libogc's network calls go to the Wii's system software (IOS), which has the
// network stack and the wireless driver. Each call is a message to it and blocks until the answer is back.
#include "report.h"

#include <gccore.h>
#include <network.h>
#include <ogc/lwp_watchdog.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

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

// CRC-32 of some more bytes: start with 0xFFFFFFFF, and the checksum is the last result with every bit turned.
static u32 crc32_more(u32 crc, const void *data, size_t bytes) {
    static u32 table[256];
    if (!table[1]) {
        for (u32 i = 0; i < 256; i++) {
            u32 c = i;
            for (int bit = 0; bit < 8; bit++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
    }
    const u8 *at = data;
    while (bytes--) crc = table[(crc ^ *at++) & 0xFF] ^ (crc >> 8);
    return crc;
}

static u32 crc32_of(const void *data, size_t bytes) { return ~crc32_more(0xFFFFFFFFu, data, bytes); }

// Brings the network up, once, and connects to host:port. `what` starts the note: "report" or "fetch".
static int connect_to(const char *host, int port, const char *what) {
    static int up;
    note_len = 0;
    note[0] = 0;
    drop();

    // The address this console got, as text. No gateway is asked for: libogc then reads the routing table,
    // which this needs nothing of.
    char own[16] = "";
    u64 start = gettime();
    s32 rc = 0;
    if (!up) rc = if_config(own, NULL, NULL, true, 20);
    if (rc < 0) {
        add_note("%s: no network (if_config %d after %u ms)", what, (int)rc, ms_since(start));
        return -1;
    }
    if (up) add_note("%s: network is up", what);
    else add_note("%s: network up in %u ms as %s", what, ms_since(start), own);
    up = 1;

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
    return 0;
}

int report_open(const char *host, int port, const char *app) {
    if (connect_to(host, port, "report")) return -1;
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

// Up to `want` bytes from the connection, waiting at most 20 seconds for the first of them: nobody may be at
// the console to switch it off if the sender has gone. Returns what net_recv returns, or -1 after the wait.
static s32 recv_some(void *buf, s32 want) {
    struct pollsd one = {sock, 0x0001, 0}; // POLLRDNORM: something to read
    s32 rc = net_poll(&one, 1, 20000);
    if (rc <= 0) return -1;
    return net_recv(sock, buf, want, 0);
}

// One line, without its '\n'. Byte by byte: what follows a line may be a file's bytes, which are not a line's.
static int recv_line(char *line, int size) {
    int n = 0;
    for (;;) {
        char c;
        if (recv_some(&c, 1) != 1) return -1;
        if (c == '\n') break;
        if (n + 1 < size) line[n++] = c;
    }
    line[n] = 0;
    return 0;
}

// A plain file name: letters, digits, dots, dashes and underscores, not starting with a dot.
static int plain_name(const char *name) {
    if (!name[0] || name[0] == '.' || strlen(name) > 32) return 0;
    for (const char *c = name; *c; c++)
        if (!((*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') || (*c >= '0' && *c <= '9') || *c == '.' || *c == '-' || *c == '_'))
            return 0;
    return 1;
}

#define FETCH_BLOCK 16384

// Whether the file at `path` is there with exactly these bytes: 1 yes, 0 not there, -1 there with others.
static int have_file(const char *path, unsigned bytes, u32 crc, u8 *block) {
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    if ((unsigned)st.st_size != bytes) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    u32 sum = 0xFFFFFFFFu;
    size_t n;
    while ((n = fread(block, 1, FETCH_BLOCK, f)) > 0) sum = crc32_more(sum, block, n);
    fclose(f);
    return ~sum == crc ? 1 : -1;
}

int report_fetch(const char *host, int port, const char *what, const char *folder,
                 void (*progress)(size_t done, size_t total, void *user)) {
    if (connect_to(host, port, "fetch")) return -1;
    u8 *block = (u8 *)malloc(FETCH_BLOCK);
    char line[160], path[160], part[168];
    int n = snprintf(line, sizeof(line), "WIIFETCH 1 %.40s\n", what), files = 0, rc = -1;
    if (!block || send_all(line, (size_t)n)) {
        add_note(", the first line did not go out");
        goto out;
    }
    mkdir(folder, 0777); // fails when it is there, which is fine
    for (;;) {
        char name[40];
        unsigned bytes, crc;
        if (recv_line(line, sizeof(line))) {
            add_note(", the sender went quiet");
            goto out;
        }
        if (strcmp(line, "END") == 0) break;
        if (sscanf(line, "FILE %39s %u %x", name, &bytes, &crc) != 3 || !plain_name(name)) {
            add_note(", not understood: '%.40s'", line);
            goto out;
        }
        snprintf(path, sizeof(path), "%s/%s", folder, name);
        snprintf(part, sizeof(part), "%s.part", path);
        int have = have_file(path, bytes, (u32)crc, block);
        if (have < 0) { // another file of that name: it stays as it is
            send_all("NO\n", 3);
            add_note(", %s is there with other bytes and stays", path);
            goto out;
        }
        if (have) {
            if (send_all("HAVE\n", 5)) goto out;
            add_note(", %s is there already", name);
            files++;
            continue;
        }
        FILE *f = fopen(part, "wb");
        if (!f || send_all("SEND\n", 5)) {
            add_note(", cannot write %s", part);
            if (f) fclose(f);
            goto out;
        }
        u64 start = gettime();
        u32 sum = 0xFFFFFFFFu;
        unsigned got = 0;
        int bad = 0;
        while (got < bytes && !bad) {
            s32 r = recv_some(block, bytes - got > FETCH_BLOCK ? FETCH_BLOCK : (s32)(bytes - got));
            if (r <= 0 || fwrite(block, 1, (size_t)r, f) != (size_t)r) bad = 1;
            else {
                sum = crc32_more(sum, block, (size_t)r);
                got += (unsigned)r;
                if (progress) progress(got, bytes, NULL);
            }
        }
        if (fclose(f) != 0) bad = 1;
        if (bad || ~sum != (u32)crc) {
            add_note(", %s broke off after %u of %u bytes or arrived damaged", name, got, bytes);
            remove(part); // our own unfinished copy
            goto out;
        }
        if (rename(part, path) != 0) {
            add_note(", cannot name %s", path);
            goto out;
        }
        add_note(", %s %u KB in %u ms", name, (bytes + 512) / 1024, ms_since(start));
        files++;
    }
    send_all("OK\n", 3);
    add_note(", %d files in %s", files, folder);
    rc = 0;
out:
    free(block);
    drop();
    return rc;
}

const char *report_note(void) { return note; }
