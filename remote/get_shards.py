"""Fetch 100 more shards from Backblaze as fast as the line allows.

A shard is five files, together about 0.4 GB. loader.py fetches one shard after another over two or three connections.
Here many connections stay open, and each takes the next 16 MB of whatever file is next, so a slow one holds nothing up.
It starts with 16 connections and doubles them for as long as that makes it at least a tenth faster.

A file gets its real name only when all of it is there and its checksum is the one Backblaze has. So the window can be
closed at any time: run again, it goes on with the files that are still missing. What was there before isn't changed,
except that the leftovers in LEFTOVERS are deleted first, unless --keep-leftovers is given.

Reading a shard needs nothing but Python itself. The two keys are typed into the window. They stay inside this
program: they are not saved, not printed, and not in any error message. A key that may only read is enough.
"""
import argparse
import base64
import getpass
import hashlib
import http.client
import importlib
import json
import os
import random
import shutil
import ssl
import sys
import threading
import time
import urllib.parse
from collections import deque
from pathlib import Path

API, BUCKET, RANK = "https://api.backblazeb2.com", "BC-data-rl", "gc"
OLD = 10  # shards 0 to 9 are on the PC already
SHARDS = 100
STATES, LABELS = (".zst", ".json", ".events.bin"), (".idm.npz.zst", ".idm.json")
PIECE, CHUNK = 16 << 20, 1 << 20  # bytes that a connection fetches in one go, and that it writes in one go
CONNECTIONS = 16, 32, 64
SETTLE, MEASURE = 3, 4  # seconds, for each number of connections
SAY = 15  # seconds between two lines
TRIES = 3  # for a file whose checksum is wrong
PATIENCE = 900  # seconds without a single byte until it gives up
# What our own jobs wrote and nothing reads any more, as patterns in data/processed.
LEFTOVERS = {"cleaned-*-lead*": "job 007's rows with repaired timing. The bot that learned from them lost, and no job reads them"}


class Refused(Exception):
    """Trying again doesn't help. The text says what does."""


class Again(Exception):
    """It may go better the next time. at: the first byte that is still missing. wait: seconds, if it is known how long.
    answered: Backblaze itself said no, so the line is fine."""

    def __init__(self, why, at, wait=None, answered=False):
        super().__init__(why)
        self.at, self.wait, self.answered = at, wait, answered


def trust():
    """Windows' own certificates can lack the one that Backblaze uses until a browser has met it, so add Mozilla's."""
    context = ssl.create_default_context()
    for name in ("certifi", "pip._vendor.certifi"):
        try:
            context.load_verify_locations(importlib.import_module(name).where())
            break
        except (ImportError, OSError):
            pass
    return context


class Backblaze:
    """Signing in, listing, reading and adding files. Messages name the call and the answer, never the keys."""

    def __init__(self, key_id, key, api=API):
        self.api, self.context, self.lock, self.token = api, trust(), threading.Lock(), None
        self._login = "Basic " + base64.b64encode(f"{key_id}:{key}".encode()).decode()
        self.sign_in()

    def __repr__(self):
        return "Backblaze"

    def connect(self, url, patience=30):
        where = urllib.parse.urlsplit(url)
        if where.scheme == "https":
            return http.client.HTTPSConnection(where.netloc, timeout=patience, context=self.context, blocksize=CHUNK)
        return http.client.HTTPConnection(where.netloc, timeout=patience, blocksize=CHUNK)

    def ask(self, base, call, login, **what):
        for wait in (1, 2, 4, 8, 16, None):
            try:
                link = self.connect(base)
                try:
                    link.request("POST", f"/b2api/v4/{call}", json.dumps(what), {"Authorization": login, "Content-Type": "application/json"})
                    answer = link.getresponse()
                    status, text = answer.status, answer.read()
                finally:
                    link.close()
            except (OSError, http.client.HTTPException) as e:
                status, text = type(e).__name__, b""
            if status == 200:
                return json.loads(text)
            if status in (400, 401, 403) or wait is None:
                raise Refused(f"Backblaze answered {call} with {status} {code_of(text)}")
            time.sleep(wait)

    def sign_in(self, old=None):
        """A sign-in lasts a day. Many connections notice at once that it is over, but only the first one renews it."""
        with self.lock:
            if old is not None and old != self.token:
                return
            answer = self.ask(self.api, "b2_authorize_account", self._login)
            about = answer["apiInfo"]["storageApi"]
            self.account, self.calls, self.files, self.token = answer["accountId"], about["apiUrl"], about["downloadUrl"], answer["authorizationToken"]
            self.bucket = {b["name"]: b["id"] for b in about["allowed"].get("buckets") or []}.get(BUCKET)  # for a key of one bucket
            self.may = about["allowed"]["capabilities"]

    def find_bucket(self):
        if self.bucket is None:
            found = self.ask(self.calls, "b2_list_buckets", self.token, accountId=self.account, bucketName=BUCKET)["buckets"]
            if not found:
                raise Refused(f"These keys cannot see the bucket {BUCKET}")
            self.bucket = found[0]["bucketId"]

    def add(self, path, name):
        """A new file in the bucket. Whoever calls this has made sure that the bucket has none of that name. A file that is gone gives a FileNotFoundError."""
        self.find_bucket()
        sha1, size = sha1_of(path), path.stat().st_size
        for wait in (1, 2, 4, 8, 16, 30, 60, 60, None):
            token, why = self.token, ""
            try:
                where = self.ask(self.calls, "b2_get_upload_url", token, bucketId=self.bucket)
                link = self.connect(where["uploadUrl"], 300)
                try:
                    with open(path, "rb") as f:
                        link.request("POST", urllib.parse.urlsplit(where["uploadUrl"]).path, f, {
                            "Authorization": where["authorizationToken"], "X-Bz-File-Name": urllib.parse.quote(name), "X-Bz-Content-Sha1": sha1,
                            "Content-Type": "application/octet-stream", "Content-Length": str(size)})
                        answer = link.getresponse()
                        why, text = answer.status, answer.read()
                finally:
                    link.close()
                if why == 200:
                    return
                if "cap_exceeded" in code_of(text) or why in (400, 403):
                    raise Refused(f"Backblaze doesn't take {name} ({why} {code_of(text)}). A limit of the account is set at secure.backblaze.com under Caps & Alerts")
            except Refused as e:
                if "auth_token" not in str(e):
                    raise
                self.sign_in(token)
                why = "the sign-in was over"
            except FileNotFoundError:
                raise
            except (OSError, http.client.HTTPException) as e:
                why = type(e).__name__
            if wait is None:
                raise Refused(f"Backblaze didn't take {name}, the last time because of {why}")
            time.sleep(wait)

    def list(self, folder=None):
        """{name: (size, SHA-1 or None)} of the files right in this folder of the bucket, or of all files in it."""
        self.find_bucket()
        out, start, where = {}, "", {"prefix": ""} if folder is None else {"prefix": folder + "/", "delimiter": "/"}
        while True:
            answer = self.ask(self.calls, "b2_list_file_names", self.token, bucketId=self.bucket, maxFileCount=10000, startFileName=start, **where)
            for file in answer["files"]:
                if file["action"] == "upload":
                    sha1 = str(file.get("contentSha1") or "none")
                    if sha1 == "none":  # sent in several parts
                        sha1 = (file.get("fileInfo") or {}).get("large_file_sha1", "none")
                    sha1 = sha1.removeprefix("unverified:")
                    out[file["fileName"]] = file["contentLength"], sha1 if len(sha1) == 40 else None
            start = answer["nextFileName"]
            if start is None:
                return out


def code_of(text):
    """Backblaze's own word for what went wrong, such as bad_auth_token."""
    try:
        return "".join(c for c in str(json.loads(text)["code"]) if c.isalnum() or c == "_")[:40]
    except (ValueError, KeyError, TypeError):
        return ""


class File:
    def __init__(self, shard, remote, path, size, sha1):
        self.shard, self.remote, self.path, self.size, self.sha1 = shard, remote, path, size, sha1
        self.part, self.tries, self.left = path.with_name(path.name + ".part"), 0, 0

    def there(self):
        return self.path.is_file() and self.path.stat().st_size == self.size


class Download:
    """All pieces of all files, in order, over as many connections as pay off.

    done(shard) is called when all files of a shard are there and right. room(shard) says whether there is room for one more yet."""

    def __init__(self, store, files, done=lambda shard: None, reserve=10e9, connections=CONNECTIONS, say=SAY, room=lambda shard: True):
        self.store, self.done, self.reserve, self.connections, self.say, self.room = store, done, reserve, connections, say, room
        self.lock, self.pieces, self.missing = threading.Lock(), deque(), {}
        self.size, self.bytes, self.reading, self.writing = 0, 0, 0., 0.
        self.failed, self.stopped, self.last, self.fair = {}, None, time.monotonic(), 0
        for file in files:
            if not file.there():
                self.missing.setdefault(file.shard, set()).add(file)
                self.size += file.size
        self.wanted = len(self.missing)
        for shard in self.missing:
            for file in sorted(self.missing[shard], key=lambda file: file.size):
                self.queue(file)
        self.open, self.speeds = connections[0], {}

    def queue(self, file, first=False):
        starts = range(0, max(file.size, 1), PIECE)
        file.left = len(starts)
        for start in reversed(starts) if first else starts:
            (self.pieces.appendleft if first else self.pieces.append)((file, start))

    def take(self):
        """The next piece, or None when there is nothing left to begin."""
        with self.lock:
            while self.pieces and not self.stopped:
                file, start = self.pieces[0]
                if file.shard not in self.failed and not self.room(file.shard):
                    self.last = time.monotonic()
                    return None
                self.pieces.popleft()
                if file.shard in self.failed:
                    continue
                if start == 0:
                    if shutil.disk_usage(file.path.parent).free < self.reserve + file.size:
                        self.stopped = f"only {self.reserve / 1e9:.0f} GB of the disk are left"
                        return None
                    with open(file.part, "wb") as f:
                        f.truncate(file.size)
                return file, start
            return None

    def busy(self):
        return bool(self.missing) and not self.stopped

    def carry(self, number):
        """One connection: piece after piece."""
        link = None
        while self.busy():
            if number >= self.open or (piece := self.take()) is None:
                time.sleep(.1)  # a file with a wrong checksum may come back
                continue
            file, start = piece
            end, bad = min(start + PIECE, file.size), 0
            with open(file.part, "r+b", buffering=0) as out:
                while start < end and self.busy() and file.shard not in self.failed:
                    try:
                        link = link or self.store.connect(self.store.files)
                        out.seek(start)
                        self.fetch(link, file, start, end, out)
                        start = end
                    except Refused as e:
                        self.stopped = str(e)
                    except Again as e:
                        bad = 0 if e.at > start else bad + 1
                        start = e.at
                        link.close()
                        link = None
                        if bad == 12 and e.answered:
                            self.leave_out(file.shard, f"Backblaze doesn't hand out {file.path.name} ({e})")
                        time.sleep(random.uniform(.5, 1) * min(2 ** bad / 2, 30) if e.wait is None else e.wait)
            if start >= end:
                self.finish(file)
        if link:
            link.close()

    def fetch(self, link, file, start, end, out):
        """Bytes start to end of a file, straight to their place on the disk. Raises Again with the byte that is still missing."""
        at, token, began = start, self.store.token, time.perf_counter()
        try:
            head = {"Authorization": token}
            if file.size:
                head["Range"] = f"bytes={start}-{end - 1}"
            link.request("GET", f"/file/{BUCKET}/{urllib.parse.quote(file.remote)}", headers=head)
            answer = link.getresponse()
            if answer.status not in (200, 206) or int(answer.headers["Content-Length"]) != end - start:
                raise self.trouble(answer, token, at)
            buffer = memoryview(bytearray(CHUNK))
            while at < end:
                a = time.perf_counter()
                n = answer.readinto(buffer[:end - at])
                b = time.perf_counter()
                if not n:
                    raise Again("the connection was cut", at)
                out.write(buffer[:n])
                c = time.perf_counter()
                at += n
                with self.lock:
                    self.bytes += n
                    self.reading += b - a
                    self.writing += c - b
                    self.last = time.monotonic()
                if c - began > 10 and (at - start) / (c - began) < self.fair / 8 and at < end:
                    raise Again("much slower than the others", at, wait=.01)
            answer.read()
        except (OSError, http.client.HTTPException, ValueError, TypeError) as e:
            raise Again(type(e).__name__, at) from None

    def trouble(self, answer, token, at):
        """What to do about an answer that isn't the file."""
        code = code_of(answer.read(10000))
        if answer.status == 401 and code in ("expired_auth_token", "bad_auth_token"):
            self.store.sign_in(token)
            return Again(code, at, wait=.1, answered=True)
        if "cap_exceeded" in code:
            return Refused("Backblaze's daily limit for this account is reached. It is set at secure.backblaze.com under Caps & Alerts "
                           "(Daily Download Bandwidth). Raise it there, or go on tomorrow: a new double-click carries on from here")
        if answer.status in (401, 403):
            return Refused(f"Backblaze does not let these keys read the files ({answer.status} {code})")
        wait = answer.headers.get("Retry-After", "")
        return Again(f"{answer.status} {code}", at, wait=min(int(wait), 60) if wait.isdigit() else None, answered=True)

    def finish(self, file):
        with self.lock:
            file.left -= 1
            if file.left:
                return
        if file.sha1 and sha1_of(file.part) != file.sha1:
            file.tries += 1
            if file.tries >= TRIES:
                return self.leave_out(file.shard, f"{file.path.name} came with a wrong checksum {TRIES} times")
            with self.lock:
                self.size += file.size
                self.queue(file, first=True)
            return
        rename(file.part, file.path)
        with self.lock:
            left = self.missing.get(file.shard)
            if left is None:
                return
            left.discard(file)
            if left:
                return
        self.done(file.shard)
        with self.lock:
            del self.missing[file.shard]

    def leave_out(self, shard, why):
        with self.lock:
            if shard not in self.failed:
                self.failed[shard] = why
                self.size -= sum(file.size for file in self.missing.pop(shard, ()))
                print(f"Going on without shard {shard}: {why}.", flush=True)

    def run(self):
        """Returns when all shards are there, or none can be added. Prints the speed and what holds it back."""
        if not self.missing:
            return
        self.folder = next(iter(next(iter(self.missing.values())))).path.parent
        self.start = self.last = time.monotonic()
        threads = [threading.Thread(target=self.carry, args=(n,), daemon=True) for n in range(max(self.connections))]
        for thread in threads:
            thread.start()
        self.tune()
        while self.busy():
            speed = self.measure(self.say)
            if speed is not None:
                self.tell(speed)
            if time.monotonic() - self.last > PATIENCE:
                self.stopped = f"nothing came in for {PATIENCE // 60} minutes. Is the internet down?"
        for thread in threads:
            thread.join()
        for files in self.missing.values():
            for file in files:
                file.part.unlink(missing_ok=True)

    def measure(self, seconds):
        """Bytes a second for this long, or None if it was over before."""
        a, before = time.monotonic(), self.bytes
        while time.monotonic() - a < seconds:
            if not self.busy():
                return None
            time.sleep(.05)
        return (self.bytes - before) / (time.monotonic() - a)

    def tune(self):
        """Twice as many connections, for as long as that is at least a tenth faster."""
        best = 0
        for n in self.connections:
            self.open = n
            if self.measure(SETTLE) is None or (speed := self.measure(MEASURE)) is None:
                return
            self.speeds[n] = speed
            if speed < best * 1.1:
                self.open = max(self.speeds, key=self.speeds.get)
                break
            best = speed
        print("Speed with " + ", ".join(f"{n} connections {v / 1e6:.0f} MB/s" for n, v in self.speeds.items())
              + f". Going on with {self.open}. {self.limit()}", flush=True)
        self.tell(max(self.speeds.values()))

    def limit(self):
        disk = self.writing / max(self.reading + self.writing, 1e-9)
        cpu = time.process_time() / max(time.monotonic() - self.start, 1e-9)
        if disk > .5:
            return "What holds it back is the disk."
        if cpu > .9:
            return "What holds it back is this program itself."
        return (f"What holds it back is the internet connection: writing to the disk takes {disk:.0%} of the time, "
                f"and the program uses {cpu:.0%} of one processor core.")

    def tell(self, speed):
        self.fair = speed / self.open
        there, left = self.wanted - len(self.missing) - len(self.failed), max(self.size - self.bytes, 0)
        print(f"  {there}/{self.wanted} shards | {self.bytes / 1e9:.1f} of {self.size / 1e9:.1f} GB | {speed / 1e6:.0f} MB/s | about "
              f"{left / max(speed, 1) / 60:.0f} minutes left | {shutil.disk_usage(self.folder).free / 1e9:.0f} GB of the disk free", flush=True)


def sha1_of(path):
    h = hashlib.sha1()
    with open(path, "rb", buffering=0) as f:
        while block := f.read(4 << 20):
            h.update(block)
    return h.hexdigest()


def rename(old, new, patience=300):
    """Never over a file that is there. On Windows a virus scanner may hold a new file for a moment."""
    until, wait = time.monotonic() + patience, .05
    while True:
        if new.exists():
            raise FileExistsError(new)
        try:
            return old.rename(new)
        except PermissionError:
            if time.monotonic() > until:
                raise
            time.sleep(wait)
            wait = min(wait * 2, 2)


def paste(what):
    """A line that is typed or pasted into the window. Windows doesn't show it there."""
    print(f"\n>>> Paste the Backblaze {what} and press Enter. The window doesn't show it: ", end="", flush=True)
    if not sys.stdin.isatty():
        return input().strip()
    if os.name != "nt":
        return getpass.getpass("").strip()
    import ctypes
    from ctypes import wintypes
    kernel, mode = ctypes.WinDLL("kernel32"), wintypes.DWORD()
    kernel.GetStdHandle.restype = wintypes.HANDLE
    kernel.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    window = kernel.GetStdHandle(wintypes.DWORD(-10))
    if not kernel.GetConsoleMode(window, ctypes.byref(mode)):
        return input().strip()
    kernel.SetConsoleMode(window, mode.value & ~0x4)  # no echo
    try:
        return input().strip()
    finally:
        kernel.SetConsoleMode(window, mode.value)


def sign_in(api=API):
    """Backblaze, with the keys from the environment or from the window. None without keys."""
    for _ in range(3):
        keys = []
        for name, what in (("B2_APPLICATION_KEY_ID", "key ID"), ("B2_APPLICATION_KEY", "application key")):
            keys.append(os.environ.pop(name, "").strip())
            for _ in range(10):
                if keys[-1]:
                    break
                # A key that was copied with the end of its line answers this question and, with Enter, the next one too.
                keys[-1] = paste(what)
                print(f"\nGot {len(keys[-1])} characters." if keys[-1] else "\nThat was an empty line.", flush=True)
            if not keys[-1]:
                return None
        try:
            return Backblaze(*keys, api)
        except Refused as e:
            print(f"That didn't work: {e}. The key ID and the application key are two different things, please paste both again.", flush=True)
    return None


def choose(store, data, count, first=OLD, states=STATES):
    """The files of `count` shards, from this one on, that Backblaze has with their labels."""
    there = {**store.list(f"v2-15hz/{RANK}"), **store.list(f"v2-15hz-idm-v2/{RANK}")}
    shards, i, most = [], first, max((int(name.rsplit("_", 1)[1][:5]) for name in there if name.endswith(LABELS[0])), default=0)
    while len(shards) < count and i <= most:
        names = [(f"v2-15hz/{RANK}/shard_{i:05d}{e}", data / RANK / "states" / f"shard_{i:05d}{e}") for e in states]
        names += [(f"v2-15hz-idm-v2/{RANK}/shard_{i:05d}{e}", data / RANK / "labels" / f"shard_{i:05d}{e}") for e in LABELS]
        if all(remote in there for remote, _ in names):
            shards.append([File(i, remote, path, *there[remote]) for remote, path in names])
        i += 1
    print(f"Backblaze has {sum(name.endswith(LABELS[0]) for name in there):,} shards of this rank with labels, "
          f"{sum(size for size, _ in there.values()) / 1e9:,.0f} GB.", flush=True)
    return shards, sum(size for size, _ in there.values())


def size_of(folder):
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def tidy(processed, keep=False):
    """Deletes LEFTOVERS and lists what else lies in data/processed."""
    for folder in sorted(processed.iterdir()) if processed.is_dir() else ():
        if not folder.is_dir() or folder.is_symlink():
            continue
        why = next((why for pattern, why in LEFTOVERS.items() if folder.match(pattern)), None)
        print(f"  {size_of(folder) / 1e9:5.1f} GB  {folder.name}" + (f": {'would go' if keep else 'deleted'}, {why}" if why else ": stays"), flush=True)
        if why and not keep:
            shutil.rmtree(folder, ignore_errors=True)
            if folder.exists():
                print("         Windows kept some of it, because another program has it open.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", type=int, default=SHARDS, help="New ones. Those that an earlier run fetched count")
    p.add_argument("--reserve", type=float, default=12, help="GB of the disk that stay free")
    p.add_argument("--keep-leftovers", action="store_true", help="Delete nothing")
    p.add_argument("--api", default=API, help="For testing only")
    args = p.parse_args()
    from retrain_v4 import find_data

    data = find_data()
    print(f"\n=== {args.shards} more shards\nFree on the disk: {shutil.disk_usage(data).free / 1e9:.0f} GB. A shard takes about 0.4 GB, "
          f"so {args.shards} take {args.shards * .4:.0f}. It stops by itself before less than {args.reserve:g} GB are left.\n"
          "In data/processed:", flush=True)
    tidy(data / "processed", args.keep_leftovers)
    print(f"Free on the disk now: {shutil.disk_usage(data).free / 1e9:.0f} GB.", flush=True)

    store = sign_in(args.api)
    if store is None:
        sys.exit("STOPPED: without keys there is nothing to download. Double-click again when you have them.")
    print("Signed in. Nothing more to type.", flush=True)
    try:
        shards, held = choose(store, data, args.shards)
    except Refused as e:
        sys.exit(f"STOPPED: {e}.")
    files = [file for shard in shards for file in shard]
    odd = {file.shard for file in files if file.path.is_file() and not file.there()}
    if odd:
        print(f"Shards {sorted(odd)} have files here that differ in size from Backblaze's. They are left as they are.", flush=True)
        files = [file for file in files if file.shard not in odd]
    for kind in ("states", "labels"):
        (data / RANK / kind).mkdir(parents=True, exist_ok=True)
    get = Download(store, files, reserve=args.reserve * 1e9)
    print(f"{len(shards)} shards wanted, {len(shards) - len(odd) - get.wanted} are complete already. To download: {get.size / 1e9:.1f} GB.\n"
          + (f"Backblaze gives three times what you keep there for free each month, so {3 * held / 1e9:,.0f} GB. This costs nothing."
             if get.size < held else f"Backblaze takes 1 cent for each GB beyond the free ones, so this costs at most {get.size / 1e11:.2f} dollars."), flush=True)
    start = time.monotonic()
    get.run()
    spent = max(time.monotonic() - start, 1e-9)
    ready = [shard for shard in shards if all(file.there() for file in shard)]
    print(f"\n{get.bytes / 1e9:.1f} GB in {spent / 60:.1f} minutes, {get.bytes / spent / 1e6:.0f} MB/s on average.\n"
          f"{len(ready)} of {args.shards} new shards are complete, every file with Backblaze's checksum where it has one. "
          f"Free on the disk: {shutil.disk_usage(data).free / 1e9:.0f} GB.", flush=True)
    if get.stopped:
        sys.exit(f"STOPPED: {get.stopped}. A new double-click goes on from here.")
    if get.failed:
        sys.exit(f"STOPPED: {len(get.failed)} shards are missing. A new double-click tries them again.")


if __name__ == "__main__":
    main()
