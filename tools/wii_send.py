#!/usr/bin/env python3
"""Send files to the app on the Wii when it asks for them: a model, so that it needs no trip of the SD card.

    tools/wii_send.py [--port 4302] [--from ADDRESS] [--wait 300] [--ready FILE] FILE...

Listens for one connection from the app, started with the lines "model NAME" and "fetch HOST PORT" among
its options (the README's "Running it on a real Wii" has the whole way). The app writes every FILE under
its own name into SD:/llama/NAME/. It asks for a file's bytes only if the card has no file of that name. If
it has one with the same bytes, nothing is sent, and if it has one with other bytes, the app says no and
keeps it: nothing on the card is overwritten. source/report.h has what goes over the connection.

  --port N        the port to listen on (default 4302)
  --from ADDRESS  take a connection from this address only, the Wii's. Others are turned away
  --wait N        give up when no app has connected after N seconds (default 300)
  --ready FILE    write FILE once the port is open, so that whoever starts the app knows when to

Exit status: 0 when the app has every file. 1 when no app connected in time. 2 when the connection ended
early, or the app said no to a file, or it sent something else than agreed.
"""

import argparse
import re
import socket
import sys
import time
import zlib
from pathlib import Path

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}")  # a plain file name, as the app checks it too
QUIET = 60  # seconds without a byte after which a connection counts as broken


class Broken(Exception):
    pass


def line_from(connection):
    """One line from the app. It sends nothing but lines, one at a time, and waits for what follows."""
    held = b""
    while not held.endswith(b"\n"):
        if len(held) > 200:
            raise Broken("a line of more than 200 bytes")
        try:
            block = connection.recv(1)
        except socket.timeout:
            raise Broken(f"no byte for {QUIET} seconds") from None
        if not block:
            raise Broken("the app closed the connection early")
        held += block
    try:
        return held[:-1].decode("ascii")
    except UnicodeDecodeError:
        raise Broken("a line that is no text") from None


def send(connection, files):
    """Answers one fetch. Returns how many files were sent and how many the app had already."""
    words = line_from(connection).split(" ")
    if len(words) != 3 or words[0] != "WIIFETCH" or words[1] != "1":
        raise Broken(f"not a fetch: {' '.join(words)[:60]!r}")
    print(f"the app asks for {words[2]!r}", flush=True)
    sent = had = 0
    for path in files:
        data = path.read_bytes()
        connection.sendall(f"FILE {path.name} {len(data)} {zlib.crc32(data):08x}\n".encode("ascii"))
        answer = line_from(connection)
        if answer == "HAVE":
            print(f"{path.name}: the card has it already, with the same bytes")
            had += 1
        elif answer == "SEND":
            began = time.monotonic()
            connection.sendall(data)
            took = time.monotonic() - began
            speed = f", {len(data) / 1024 / took:.0f} KB/s" if took > 0.05 else ""
            print(f"{path.name}: {len(data)} bytes sent{speed}", flush=True)
            sent += 1
        elif answer == "NO":
            raise Broken(f"{path.name}: the card has a file of that name with other bytes, and the app keeps it")
        else:
            raise Broken(f"neither SEND, HAVE nor NO: {answer[:60]!r}")
    connection.sendall(b"END\n")
    if line_from(connection) != "OK":
        raise Broken("no OK from the app at the end")
    return sent, had


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--port", type=int, default=4302)
    parser.add_argument("--from", dest="source", default=None)
    parser.add_argument("--wait", type=float, default=300)
    parser.add_argument("--ready", type=Path, default=None)
    args = parser.parse_args()
    for path in args.files:
        if not path.is_file():
            sys.exit(f"no file {path}")
        if not NAME.fullmatch(path.name):
            sys.exit(f"{path.name}: a file's name may have letters, digits, dots, dashes and underscores, 32 at most")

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
        sent, had = send(connection, args.files)
    except Broken as problem:
        print(f"broken off: {problem}")
        return 2
    except OSError as problem:
        print(f"broken off: {problem}")
        return 2
    finally:
        connection.close()
    print(f"{sent} files sent, {had} were there already, in {time.monotonic() - began:.1f} seconds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
