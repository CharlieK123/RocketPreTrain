"""get_shards.py against a small stand-in for Backblaze on this computer, with answers that come late and connections that are slow.

    python remote/test_get_shards.py                      # the tests
    python remote/test_get_shards.py --speed 10           # how fast ten made-up shards of the real size come in
"""
import argparse
import base64
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
from collections import Counter
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import get_shards as G

KEYS = "003abcdef0123450000000001", "K003abcdefghijklmnopqrstuvwxyz1"


class Stand(ThreadingHTTPServer):
    """Signs in, lists, hands out and takes files as Backblaze does.

    files: {name: (where to read it, its SHA-1)}. delay: seconds until an answer begins. each, all: bytes a second that one
    connection and all together get. trouble: {name: [answers that come first]}, such as 503, "cut" or "wrong". keeps: the folder for new files, without which the key may only read.
    """
    daemon_threads, request_queue_size = True, 256

    def __init__(self, files, delay=0, each=None, all=None, trouble=(), context=None, listed=1000, port=0, keeps=None):
        super().__init__(("127.0.0.1", port), Answer)
        self.files, self.delay, self.each, self.all, self.trouble = files, delay, each, all, dict(trouble)
        self.listed, self.lock, self.free, self.asked, self.token = listed, threading.Lock(), 0., Counter(), "token-1"
        self.now = self.most = 0
        self.keeps, self.may = keeps, ["listBuckets", "listFiles", "readFiles", *["writeFiles"] * bool(keeps)]
        self.url = f"{'https' if context else 'http'}://127.0.0.1:{self.server_port}"
        if context:
            self.socket = context.wrap_socket(self.socket, server_side=True)

    def __enter__(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.shutdown()
        self.server_close()

    def handle_error(self, *_):
        pass  # a connection that the other side closed

    def turn(self, n):
        """Waits until the line, which all connections share, has room for n more bytes."""
        if self.all:
            with self.lock:
                now = time.perf_counter()
                self.free = max(self.free, now) + n / self.all
                wait = self.free - now
            time.sleep(max(wait - .05, 0))


class Answer(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, *_):
        pass

    def say(self, status, what, **headers):
        body = json.dumps(what).encode()
        self.send_response(status)
        for name, value in {"Content-Type": "application/json", "Content-Length": len(body), **headers}.items():
            self.send_header(name.replace("_", "-"), str(value))
        self.end_headers()
        self.wfile.write(body)

    def no(self, status, code, **headers):
        self.say(status, {"status": status, "code": code, "message": "no"}, **headers)

    def take(self, s, name):
        """A new file. The name must be new too: Backblaze itself would keep both and hand out the second."""
        size, sha1 = int(self.headers["Content-Length"]), self.headers["X-Bz-Content-Sha1"]
        with s.lock:
            s.asked["new " + name] += 1
            number = sum(s.asked.values())
            first = s.trouble.get("new " + name)
            trouble = first.pop(0) if first else None
        if trouble == "cut":
            self.rfile.read(size // 2)
            self.close_connection = True
            return self.connection.close()
        path = s.keeps / f"{number}"
        with path.open("wb") as f:
            while size:
                block = self.rfile.read(min(size, 1 << 18))
                s.turn(len(block))
                f.write(block)
                size -= len(block)
        if trouble:
            return self.no(trouble, {503: "service_unavailable", 403: "storage_cap_exceeded", 401: "expired_auth_token"}[trouble])
        if self.headers["Authorization"] != "upload-" + s.token or G.sha1_of(path) != sha1 or name in s.files:
            return self.no(400, "bad_request")
        s.files[name] = path, sha1
        self.say(200, {"action": "upload", "fileName": name, "contentSha1": sha1})

    def do_POST(self):
        s, call = self.server, self.path.rsplit("/", 1)[1]
        if call == "upload":
            return self.take(s, urllib.parse.unquote(self.headers["X-Bz-File-Name"]))
        what = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        s.asked[call] += 1
        time.sleep(s.delay)
        if call == "b2_authorize_account":
            if self.headers["Authorization"] != "Basic " + base64.b64encode(":".join(KEYS).encode()).decode():
                return self.no(401, "bad_auth_token")
            return self.say(200, {"accountId": "abcdef012345", "authorizationToken": s.token, "apiInfo": {"storageApi": {
                "apiUrl": s.url, "downloadUrl": s.url, "s3ApiUrl": s.url, "absoluteMinimumPartSize": 5_000_000, "recommendedPartSize": 100_000_000,
                "allowed": {"buckets": None, "capabilities": s.may, "namePrefix": None},
                "bucketId": None, "bucketName": None, "capabilities": s.may, "namePrefix": None}}})
        if self.headers["Authorization"] != s.token:
            return self.no(401, "expired_auth_token")
        if call == "b2_list_buckets":
            hidden = {"isClientAuthorizedToRead": False, "value": None}
            return self.say(200, {"buckets": [{"bucketId": "b1", "bucketName": G.BUCKET, "accountId": "abcdef012345", "bucketType": "allPrivate",
                                               "bucketInfo": {}, "corsRules": [], "lifecycleRules": [], "options": [], "revision": 1,
                                               "defaultServerSideEncryption": hidden, "fileLockConfiguration": hidden,
                                               "replicationConfiguration": hidden}]})
        if call == "b2_get_upload_url":
            return self.say(200, {"bucketId": "b1", "uploadUrl": s.url + "/upload", "authorizationToken": "upload-" + s.token})
        inside = len(what["prefix"]) if what.get("delimiter") else 10 ** 9
        names = sorted(n for n in s.files if n.startswith(what["prefix"]) and "/" not in n[inside:] and n >= (what.get("startFileName") or ""))
        page = names[:min(what["maxFileCount"], s.listed)]
        files = [{"action": "upload", "fileName": n, "fileId": "f" + n, "contentLength": s.files[n][0].stat().st_size, "contentSha1": s.files[n][1] or "none",
                  "contentType": "application/octet-stream", "uploadTimestamp": 1, "fileInfo": {}, "accountId": "a", "bucketId": "b1"} for n in page]
        self.say(200, {"files": files, "nextFileName": names[len(page)] if len(names) > len(page) else None})

    def do_GET(self):
        s, name = self.server, urllib.parse.unquote(self.path.split(f"/file/{G.BUCKET}/", 1)[1])
        time.sleep(s.delay)
        with s.lock:
            s.asked[name] += 1
            first = s.trouble.get(name)
            trouble = first.pop(0) if first else None
            s.now += 1
            s.most = max(s.most, s.now)
        try:
            self.hand_out(s, name, trouble)
        finally:
            with s.lock:
                s.now -= 1

    def hand_out(self, s, name, trouble):
        if trouble == 503:
            return self.no(503, "service_unavailable", Retry_After=0)
        if trouble == 403:
            return self.no(403, "download_cap_exceeded")
        if trouble == "expired":
            s.token = "token-2"
        if self.headers["Authorization"] != s.token:
            return self.no(401, "expired_auth_token")
        path, sha1 = s.files[name]
        size = path.stat().st_size
        a, b = 0, size
        if asked := self.headers.get("Range"):
            a, b = (int(x) for x in asked.removeprefix("bytes=").split("-"))
            b = min(b + 1, size)
        self.send_response(206 if asked else 200)
        for key, value in {"Content-Length": b - a, "Content-Type": "application/octet-stream", "x-bz-file-id": "f1", "x-bz-file-name": name,
                           "x-bz-content-sha1": sha1 or "none", "x-bz-upload-timestamp": 1, "Accept-Ranges": "bytes",
                           **({"Content-Range": f"bytes {a}-{b - 1}/{size}"} if asked else {})}.items():
            self.send_header(key, str(value))
        self.end_headers()
        step, start, sent = 1 << 18, time.perf_counter(), 0
        with path.open("rb") as f:
            f.seek(a)
            while a < b:
                block = f.read(min(step, b - a))
                if trouble == "wrong":
                    block, trouble = bytes(len(block)), None
                if trouble == "cut" and sent:
                    self.close_connection = True
                    self.connection.close()
                    return
                s.turn(len(block))
                self.wfile.write(block)
                a, sent = a + len(block), sent + len(block)
                if s.each:
                    time.sleep(max(start + sent / s.each - time.perf_counter(), 0))


def make_files(folder, shards, sizes, sha1=True):
    """Made-up shards in a folder, as the bucket holds them: {name: (file, SHA-1)}."""
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for i in shards:
        for place, ends in (("v2-15hz", G.STATES), ("v2-15hz-idm-v2", G.LABELS)):
            for end in ends:
                path = folder / f"{place}_{i:05d}{end}"
                path.write_bytes(os.urandom(sizes[end]))
                out[f"{place}/{G.RANK}/shard_{i:05d}{end}"] = path, hashlib.sha1(path.read_bytes()).hexdigest() if sha1 else None
    return out


SMALL = {".zst": 700_000, ".json": 500, ".events.bin": 3000, ".idm.npz.zst": 1_100_000, ".idm.json": 0}


class GetShards(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))  # Windows keeps a file that the stand-in is still sending
        self.data = self.folder / "RocketPreTrain/data"
        (self.data / "gc/states").mkdir(parents=True)
        (self.data / "gc/states/shard_00000.zst").write_bytes(b"old")
        self.enterContext(mock.patch.multiple(G, PIECE=200_000, CHUNK=50_000, SETTLE=.05, MEASURE=.1, SAY=.2))
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.folder)

    def run_job(self, stand, *args, keys=KEYS):
        """(exit text or None, what it printed)"""
        out = io.StringIO()
        with (mock.patch.dict(os.environ, dict(zip(("B2_APPLICATION_KEY_ID", "B2_APPLICATION_KEY"), keys))),
              mock.patch.object(sys, "argv", ["get_shards.py", "--api", stand.url, "--reserve", "0", *args]), redirect_stdout(out)):
            try:
                G.main()
                end = None
            except SystemExit as e:
                end = str(e)
        text = out.getvalue() + (end or "")
        for key in KEYS + (base64.b64encode(":".join(KEYS).encode()).decode(), "token-"):
            self.assertNotIn(key, text)
        return end, text

    def check(self, files, shards):
        for name, (source, _) in files.items():
            place, _, file = name.split("/")
            here = self.data / "gc" / {"v2-15hz": "states", "v2-15hz-idm-v2": "labels"}[place] / file
            if int(file[6:11]) in shards:
                self.assertEqual(here.read_bytes(), source.read_bytes(), name)
            elif int(file[6:11]):
                self.assertFalse(here.exists(), name)
        self.assertEqual(list(self.data.rglob("*.part")), [])
        self.assertEqual((self.data / "gc/states/shard_00000.zst").read_bytes(), b"old")

    def test_all_goes_well(self):
        files = make_files(self.folder / "bucket", [0, *range(10, 16)], SMALL)
        del files["v2-15hz-idm-v2/gc/shard_00012.idm.npz.zst"]  # a shard without labels is passed over
        with Stand(files, delay=.02, each=2e6, listed=4) as stand:
            end, text = self.run_job(stand, "--shards", "4")
            self.assertIsNone(end, text)
            self.check(files, {10, 11, 13, 14})
            self.assertGreater(stand.most, 4)
            self.assertIn("4 of 4 new shards are complete", text)
            asked = stand.asked.copy()
            end, text = self.run_job(stand, "--shards", "4")  # again: nothing is fetched twice
            self.assertIsNone(end, text)
            self.assertFalse([name for name in stand.asked - asked if name.startswith("v2-")])

    def test_trouble_on_the_way(self):
        files = make_files(self.folder / "bucket", range(10, 13), SMALL)
        states, labels = "v2-15hz/gc/shard_0001{}.zst", "v2-15hz-idm-v2/gc/shard_0001{}.idm.npz.zst"
        trouble = {states.format(0): [503, "cut", 503], labels.format(0): ["wrong"], states.format(1): ["expired"], labels.format(2): ["cut"] * 5}
        with Stand(files, trouble=trouble) as stand:
            end, text = self.run_job(stand, "--shards", "3")
            self.assertIsNone(end, text)
            self.check(files, {10, 11, 12})
            self.assertGreater(stand.asked["b2_authorize_account"], 1)

    def test_a_shard_that_never_comes_right(self):
        files = make_files(self.folder / "bucket", range(10, 13), SMALL)
        with Stand(files, trouble={"v2-15hz/gc/shard_00011.zst": ["wrong"] * 100}) as stand:
            end, text = self.run_job(stand, "--shards", "3")
            self.assertIn("1 shards are missing", end)
            self.assertIn("wrong checksum", text)
            here = self.data / "gc/states/shard_00011.zst"
            self.assertFalse(here.exists())
        with Stand(files) as stand:  # the next double-click
            end, text = self.run_job(stand, "--shards", "3")
            self.assertIsNone(end, text)
            self.check(files, {10, 11, 12})

    def test_what_a_person_has_to_solve(self):
        files = make_files(self.folder / "bucket", range(10, 12), SMALL)
        with Stand(files, trouble={"v2-15hz/gc/shard_00011.zst": [403] * 100}) as stand:
            end, text = self.run_job(stand, "--shards", "2")
            self.assertIn("Caps & Alerts", end)
            wrong = iter(("another", "pair") * 3)
            with mock.patch.object(G, "paste", lambda what: next(wrong)):
                end, text = self.run_job(stand, "--shards", "2", keys=("", ""))
            self.assertIn("without keys", end)
            self.assertIn("401 bad_auth_token", text)
        disk = shutil.disk_usage(self.folder)
        with Stand(files) as stand, mock.patch.object(G.shutil, "disk_usage", lambda _: disk._replace(free=int(14.5e9))):
            end, text = self.run_job(stand, "--shards", "2", "--reserve", "14.4999")
            self.assertIn("GB of the disk are left", end)

    def test_a_key_copied_with_its_line_end(self):
        """The line end answers the question, and the Enter after it the next one, with nothing. It asks again."""
        files = make_files(self.folder / "bucket", range(10, 11), SMALL)
        typed = iter((KEYS[0], "", "", KEYS[1]))
        with Stand(files) as stand, mock.patch.object(G, "paste", lambda what: next(typed)):
            end, text = self.run_job(stand, "--shards", "1", keys=("", ""))
            self.assertIsNone(end, text)
            self.assertEqual(text.count("That was an empty line"), 2)
            self.check(files, {10})

    def test_stopped_in_the_middle(self):
        """The window is closed: whatever has its real name is whole, and the next run fetches the rest."""
        import subprocess
        files = make_files(self.folder / "bucket", range(10, 20), SMALL)
        with Stand(files, each=1e6, all=3e6) as stand:
            job = subprocess.Popen([sys.executable, "-c", f"import sys; sys.path[:0] = {sys.path[:2]!r}; import get_shards as G; G.PIECE = 200_000; G.main()",
                                    "--shards", "10", "--reserve", "0", "--api", stand.url], stdout=subprocess.DEVNULL,
                                   env={**os.environ, "B2_APPLICATION_KEY_ID": KEYS[0], "B2_APPLICATION_KEY": KEYS[1]})
            here = self.data / "gc/labels"
            while len(list(here.glob("*.zst"))) < 3:
                self.assertIsNone(job.poll())
                time.sleep(.01)
            job.kill()
            job.wait()
            sizes = {source.stat().st_size for source, _ in files.values()}
            whole = [f for f in self.data.rglob("shard_0001*") if f.suffix != ".part"]
            self.assertTrue(whole and all(f.stat().st_size in sizes for f in whole))
            stand.each = stand.all = None
            asked = stand.asked.copy()
            end, text = self.run_job(stand, "--shards", "10")
            self.assertIsNone(end, text)
            self.check(files, set(range(10, 20)))
            self.assertLess(sum((stand.asked - asked).values()), 10 * 13)

    @unittest.skipUnless(os.environ.get("REAL_BACKBLAZE"), "asks Backblaze itself, with a made-up key")
    def test_the_real_one_answers(self):
        """The address, its certificate and what it says to a wrong key."""
        with self.assertRaisesRegex(G.Refused, "b2_authorize_account with 401 [a-z_]+"):
            G.Backblaze(*KEYS)

    def test_leftovers(self):
        processed = self.data / "processed"
        for name in ("cleaned-5d25abcd-lead21", "best-plays-v2-lead1", "0123456789abcdef0123", "cleaned"):
            (processed / name / "gc/shard_00000").mkdir(parents=True)
            (processed / name / "gc/shard_00000/00000.obs.npy").write_bytes(b"x" * 100)
        with redirect_stdout(io.StringIO()) as out:
            G.tidy(processed, keep=True)
            self.assertEqual(len(list(processed.iterdir())), 4)
            G.tidy(processed)
        self.assertEqual({f.name for f in processed.iterdir()}, {"best-plays-v2-lead1", "0123456789abcdef0123", "cleaned"})
        self.assertIn("deleted, job 007", out.getvalue())


REAL = {".zst": 164_352_327, ".json": 212_714, ".events.bin": 5_000_000, ".idm.npz.zst": 232_482_418, ".idm.json": 1021}


def certificate(folder):
    """(for the server, file with it for the other side)"""
    import ssl
    import subprocess
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=here", "-addext",
                    "subjectAltName=IP:127.0.0.1", "-keyout", folder / "key.pem", "-out", folder / "cert.pem"], check=True, capture_output=True)
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    context.load_cert_chain(folder / "cert.pem", folder / "key.pem")
    return context, folder / "cert.pem"


def serve(folder, shards, delay, each, all, url):
    files = make_files(folder, [10], REAL)
    files = {name.replace("00010", f"{i:05d}"): file for i in shards for name, file in files.items()}
    with Stand(files, delay, each, all, context=certificate(folder)[0]) as stand:
        url.put(stand.url)
        url.get()


def speed(shards, delay, each, all, old):
    """Real sizes, encrypted as over the internet, the server in a process of its own. old: loader.py's way as well."""
    import multiprocessing
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        ways = multiprocessing.get_context("spawn")
        url = ways.Queue()
        server = ways.Process(target=serve, args=(folder / "bucket", range(10, 10 + shards), delay, each, all, url), daemon=True)
        server.start()
        where = url.get()
        os.environ["SSL_CERT_FILE"] = os.environ["REQUESTS_CA_BUNDLE"] = str(folder / "bucket/cert.pem")
        print(f"{shards} shards, {shards * sum(REAL.values()) / 1e9:.1f} GB, {delay * 1000:.0f} ms until an answer, at most "
              f"{each / 1e6 if each else float('inf'):.0f} MB/s for one connection and {all / 1e6 if all else float('inf'):.0f} for all", flush=True)
        for way in ("new", "old")[:1 + old]:
            data = folder / way
            (data / "gc/states").mkdir(parents=True)
            (data / "gc/labels").mkdir()
            start = time.monotonic()
            if way == "new":
                store = G.Backblaze(*KEYS, where)
                files = [file for shard in G.choose(store, data, shards)[0] for file in shard]
                G.Download(store, files, reserve=0).run()
            else:
                from b2sdk.v2 import B2Api, InMemoryAccountInfo
                from loader import BackblazeLoader
                api, loader = B2Api(InMemoryAccountInfo()), BackblazeLoader(data)
                api.authorize_account(where, *KEYS)
                loader._bucket = api.get_bucket_by_name(G.BUCKET)
                for i in range(10, 10 + shards):  # one after the other, as in prepare_shards
                    loader._download_shard("gc", i)
            took = time.monotonic() - start
            print(f"{way} way: {took:.1f} s, {shards * sum(REAL.values()) / 1e6 / took:.0f} MB/s", flush=True)
            shutil.rmtree(data)
        url.put("done")
        server.join(5)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--speed", type=int, default=0, metavar="SHARDS")
    p.add_argument("--delay", type=float, default=.2)
    p.add_argument("--each", type=float, default=8, help="MB a second for one connection, 0 = no limit")
    p.add_argument("--all", type=float, default=100, help="MB a second for all together, 0 = no limit")
    p.add_argument("--old", action="store_true", help="loader.py's way as well. Needs b2sdk")
    a, rest = p.parse_known_args()
    if a.speed:
        speed(a.speed, a.delay, a.each * 1e6, a.all * 1e6, a.old)
    else:
        unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
