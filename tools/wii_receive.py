#!/usr/bin/env python3
"""Take what an app on the Wii sends back over the network when it ends: its log, its screenshots.

    tools/wii_receive.py [--port 4300] [--from ADDRESS] [--wait 300] [--ready FILE] FOLDER

Listens for one connection from the app, started with a line "report HOST PORT" among its options (the
README's "Running it on a real Wii" has the whole way). Every file the app sends is written into FOLDER,
which has to exist, and text files are printed as well. source/report.h has what goes over the connection.

  --port N        the port to listen on (default 4300)
  --from ADDRESS  take a connection from this address only, the Wii's. Others are turned away
  --wait N        give up when no app has connected after N seconds (default 300)
  --ready FILE    write FILE once the port is open, so that whoever starts the app knows when to

Exit status: 0 when the app sent everything and every file arrived whole. 1 when no app connected in time.
2 when the connection ended early, or a file arrived damaged, or the app sent something else than agreed.
"""

import argparse
import re
import socket
import sys
import time
import zlib
from pathlib import Path

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")  # a plain file name: nothing that leaves the folder
MOST_BYTES = 32 << 20  # of one file
MOST_FILES = 64
QUIET = 60  # seconds without a byte after which a connection counts as broken


class Broken(Exception):
    pass


class Reader:
    """Lines and blocks of bytes from one connection."""

    def __init__(self, connection):
        self.connection = connection
        self.held = b""

    def more(self):
        try:
            block = self.connection.recv(65536)
        except socket.timeout:
            raise Broken(f"no byte for {QUIET} seconds") from None
        if not block:
            raise Broken("the app closed the connection early")
        self.held += block

    def line(self):
        while b"\n" not in self.held:
            if len(self.held) > 200:
                raise Broken("a line of more than 200 bytes")
            self.more()
        line, self.held = self.held.split(b"\n", 1)
        try:
            return line.decode("ascii")
        except UnicodeDecodeError:
            raise Broken("a line that is no text") from None

    def block(self, count):
        while len(self.held) < count:
            self.more()
        block, self.held = self.held[:count], self.held[count:]
        return block


def is_text(data):
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return b"\0" not in data


def receive(reader, folder):
    """Reads one report. Returns the number of files written."""
    words = reader.line().split(" ")
    if len(words) != 3 or words[0] != "WIIREPORT" or words[1] != "1":
        raise Broken(f"not a report: {' '.join(words)[:60]!r}")
    print(f"report from the app {words[2]!r}")
    files = 0
    while True:
        words = reader.line().split(" ")
        if words == ["END"]:
            return files
        if len(words) != 4 or words[0] != "FILE":
            raise Broken(f"neither FILE nor END: {' '.join(words)[:60]!r}")
        name = words[1]
        if not NAME.fullmatch(name):
            raise Broken(f"a file name that is not plain: {name[:60]!r}")
        try:
            count, crc = int(words[2]), int(words[3], 16)
        except ValueError:
            raise Broken(f"a size or checksum that is no number: {words[2:]}") from None
        if not 0 <= count <= MOST_BYTES:
            raise Broken(f"{name}: {count} bytes is more than a file may have")
        if files == MOST_FILES:
            raise Broken(f"more than {MOST_FILES} files")
        began = time.monotonic()
        data = reader.block(count)
        took = time.monotonic() - began
        if zlib.crc32(data) != crc:
            raise Broken(f"{name}: arrived damaged (checksum {zlib.crc32(data):08x}, the app said {crc:08x})")
        (folder / name).write_bytes(data)
        files += 1
        speed = f", {count / 1024 / took:.0f} KB/s" if took > 0.05 else ""
        print(f"{name}: {count} bytes, whole{speed}")
        if is_text(data) and count <= 256 * 1024:
            for text_line in data.decode("utf-8").splitlines():
                print(f"    {text_line}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--port", type=int, default=4300)
    parser.add_argument("--from", dest="source", default=None)
    parser.add_argument("--wait", type=float, default=300)
    parser.add_argument("--ready", type=Path, default=None)
    args = parser.parse_args()
    if not args.folder.is_dir():
        sys.exit(f"no folder {args.folder}")

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("", args.port))
    listener.listen(4)
    print(f"listening on port {args.port} for {args.wait:.0f} seconds", flush=True)
    if args.ready:
        args.ready.write_text("listening\n")

    deadline = time.monotonic() + args.wait
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            print("no app connected in time")
            return 1
        listener.settimeout(left)
        try:
            connection, (address, _) = listener.accept()
        except socket.timeout:
            continue
        if args.source and address != args.source:
            print(f"turned away a connection from {address}", flush=True)
            connection.close()
            continue
        break
    listener.close()

    print(f"connection from {address}", flush=True)
    connection.settimeout(QUIET)
    began = time.monotonic()
    try:
        files = receive(Reader(connection), args.folder)
        connection.sendall(b"OK\n")
    except Broken as problem:
        print(f"broken off: {problem}")
        return 2
    except OSError as problem:
        print(f"broken off: {problem}")
        return 2
    finally:
        connection.close()
    print(f"{files} files in {time.monotonic() - began:.1f} seconds, into {args.folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
