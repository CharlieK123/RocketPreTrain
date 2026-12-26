"""What the notebook runs inside Google Colab: Drive, the two keys, the packages, then colab.py with its output in the notebook.

    import colab_start; colab_start.go(units=90, nexto=...)

nexto: Nexto's folder as a zip file in base 85, which only the notebook has. The Backblaze keys come from Colab's Secrets
(B2_APPLICATION_KEY_ID and B2_APPLICATION_KEY) and only go to colab.py, in its environment. They are never printed or
saved. At the end the machine is given back, so that it doesn't use up units.
"""
import base64
import io
import os
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK, DRIVE = Path("/content/work"), Path("/content/drive")
KEEP = DRIVE / "MyDrive/RocketPreTrain"
KEYS = "B2_APPLICATION_KEY_ID", "B2_APPLICATION_KEY"
PACKAGES = "zstandard", "rocketsim==2.2.1", "rlgym-api==2.0.0", "rlgym-rocket-league==2.0.1"
SHARDS, WRONG_KEYS = 110, 3  # as in colab.py
WAIT = 600  # seconds that the machine stays after an error, or waits for the keys


def secrets():
    """The keys from Colab's Secrets, "" for one that isn't there or that this notebook may not see."""
    from google.colab import userdata
    found = {}
    for name in KEYS:
        try:
            found[name] = userdata.get(name).strip()
        except Exception:
            found[name] = ""
    return found


def wait_for_keys(refused=None):
    """Asks for the keys until both are in the Secrets, and other ones than those that Backblaze refused. None if nobody adds them."""
    end, asked = time.monotonic() + WAIT, False
    while time.monotonic() < end:
        keys = secrets()
        if all(keys.values()) and keys != refused:
            return keys
        if not asked:
            print("\n>>> " + ("Backblaze refused these two keys. Please correct them:" if refused else "Two Backblaze keys are needed:") +
                  f"\n    1. Click the key symbol on the left (Secrets).\n    2. Add a secret named {KEYS[0]} with your keyID, and one named {KEYS[1]} with your applicationKey."
                  f"\n    3. Switch on Notebook access for both.\n    It goes on by itself then. It waits {WAIT // 60} minutes.\n", flush=True)
            asked = True
        time.sleep(5)


def unpack(nexto):
    """Nexto's folder, or None if the notebook doesn't have it."""
    if not nexto:
        return None
    with zipfile.ZipFile(io.BytesIO(base64.b85decode("".join(nexto.split())))) as saved:
        saved.extractall(WORK / "package")
    return WORK / "package/nexto"


def end(job):
    """Ends it with all the processes that it started."""
    for how in signal.SIGTERM, signal.SIGKILL:
        try:
            os.killpg(job.pid, how)
            job.wait(5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass


def follow(command, env, log):
    """Runs it, shows what it prints and writes that into the log in Drive as well. Returns its exit code."""
    job = subprocess.Popen(command, cwd=WORK, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           errors="replace", bufsize=1, start_new_session=True)
    try:
        with open(log, "a") as out:
            print(time.strftime("\n##### %Y-%m-%d %H:%M UTC", time.gmtime()), file=out, flush=True)
            for line in job.stdout:
                print(line, end="", flush=True)
                out.write(line)
                out.flush()
        return job.wait()
    finally:
        end(job)


def give_back():
    """Waits until everything is in Drive, then ends the session."""
    from google.colab import drive, runtime
    print("Waiting until Google Drive has all files.", flush=True)
    drive.flush_and_unmount()
    print("The machine is given back now, so it uses no more units.", flush=True)
    time.sleep(3)
    runtime.unassign()


def go(units=90, nexto="", passes=0):
    from google.colab import drive

    if not (DRIVE / "MyDrive").is_dir():
        print("Colab now asks for your Google Drive. That is where everything is kept if the machine is taken away.", flush=True)
        drive.mount(str(DRIVE))
    for folder in KEEP, WORK:
        folder.mkdir(parents=True, exist_ok=True)
    keys = {}
    if len(list(KEEP.glob("rows/shard_*.tar"))) < SHARDS:
        keys = wait_for_keys()
        if not keys:
            print("The keys didn't come. Add them, then press Run all again.", flush=True)
            return give_back()
    print("Installing the simulator.", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *PACKAGES], check=True)
    package = unpack(nexto)
    command = [sys.executable, "-u", str(HERE / "colab.py"), "--keep", str(KEEP), "--units", str(units), "--passes", str(passes),
               *(["--nexto-dir", str(package)] if package else [])]
    plain = {name: value for name, value in os.environ.items() if name not in KEYS}
    plain |= {"PYTHONPATH": f"{HERE.parent}:{HERE}", "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
    try:
        while (code := follow(command, {**plain, **keys}, KEEP / "log.txt")) == WRONG_KEYS:
            keys = wait_for_keys(refused=keys)
            if not keys:
                break
        if code:
            print(f"\nIt ended early (exit code {code}). Please send Claude the last lines above, or log.txt from the folder {KEEP.name} in your Drive.\n"
                  f"What is finished is in your Drive. The machine is given back in {WAIT // 60} minutes. The stop button keeps it.", flush=True)
            time.sleep(WAIT)
    except KeyboardInterrupt:
        print("\nStopped. What is finished is in your Drive, and Run all goes on from there. The machine still uses units: Runtime, Disconnect and delete runtime ends that.", flush=True)
        return
    give_back()
