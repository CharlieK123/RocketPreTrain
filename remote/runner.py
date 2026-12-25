"""Run the job in remote/job.json on Charlie's PC and push its output to GitHub.

Started by run_claude.bat from the RocketPreTrain folder. Standard library only.
A job can have another one "beside" it, which runs at the same time in a window of its
own, such as a download beside a training. If the first job is running already, a
double-click starts just the one beside it.

The job's code is unpacked into .claude-runner/, so the working tree, index and
current branch are never touched. Jobs run with the RocketPreTrain folder as the
working directory, so relative paths such as data/ mean the real local data.

Output goes to results/<job id>.txt on RESULTS_BRANCH. The repository is public:
the home folder, user name and secret-looking environment values are removed.
"""
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path.cwd()
WORK = ROOT / ".claude-runner"
CODE_REF = "refs/claude/code"
RESULTS_REF = "refs/claude/results"
RESULTS_BRANCH = "claude/pc-results"
MAX_LOG = 1_000_000
REPORT_SECONDS = float(os.environ.get("CLAUDE_REPORT_SECONDS", 600))
# Backblaze application keys, key IDs and login tokens. A job may ask for them, so they need not be in the environment.
B2_SECRETS = r"\bK00\d[\w+/]{27}(?![\w+/])|\b[34]_00\d[0-9a-f]{12}\S+|\b00\d[0-9a-f]{12}\d{10}\b"


class Problem(Exception):
    pass


def git(*args, data=None, env=None):
    r = subprocess.run(["git", *args], cwd=ROOT, input=data, capture_output=True,
                       env={**os.environ, **(env or {})})
    if r.returncode:
        raise Problem(f"git {args[0]} failed: {r.stderr.decode(errors='replace').strip()}")
    return r.stdout


def lock(name):
    """Held until this process exits, so two windows cannot run the same job. None if another window has it."""
    f = open(WORK / name, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def hide_work_folder():
    """Ignore .claude-runner locally, without editing the tracked .gitignore."""
    path = Path(git("rev-parse", "--git-path", "info/exclude").decode().strip())
    path = path if path.is_absolute() else ROOT / path
    text = path.read_text() if path.exists() else ""
    if "/.claude-runner/" not in text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.rstrip("\n") + "\n/.claude-runner/\n")


def unpack(sha, alone):
    target = WORK / f"code-{sha[:12]}"
    for old in WORK.glob("code-*") if alone else ():  # another window may still need its code
        if old != target:
            shutil.rmtree(old, ignore_errors=True)
    if not target.exists():
        part = WORK / "code-part"
        with zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", sha))) as z:
            z.extractall(part)
        for attempt in range(60):
            try:
                part.rename(target)
                break
            except PermissionError:  # a virus scanner is still reading the new files
                if attempt == 59:
                    raise Problem(f"Windows would not let {part} be renamed. Please try again.") from None
                time.sleep(1)
    return target


def fetch_results():
    """Return the results branch tip, or None when it does not exist yet."""
    ref = f"refs/heads/{RESULTS_BRANCH}"
    if not git("ls-remote", "origin", ref).strip():
        return None
    git("fetch", "--quiet", "origin", f"+{ref}:{RESULTS_REF}")
    return git("rev-parse", RESULTS_REF).decode().strip()


def already_done(tip, path):
    if tip is None or not git("ls-tree", tip, "--", path).strip():
        return False
    return git("show", f"{tip}:{path}").startswith(b"status: ok")


def scrub(text):
    for name, value in os.environ.items():
        if re.search(r"KEY|TOKEN|SECRET|PASS", name, re.I) and len(value) >= 8:
            text = text.replace(value, "[hidden]")
    text = re.sub(B2_SECRETS, "[hidden]", text)
    home = str(Path.home())
    for p in (home, home.replace("\\", "/"), home.replace("\\", "\\\\")):
        text = re.sub(re.escape(p), "~", text, flags=re.I)
    user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    if len(user) >= 3:
        text = re.sub(rf"(?<=[\\/]){re.escape(user)}(?=[\\/])", "[user]", text, flags=re.I)
    if len(text) > MAX_LOG:
        text = text[:MAX_LOG // 10] + "\n[... middle removed ...]\n" + text[-MAX_LOG * 9 // 10:]
    return text


def prepare_console():
    """Windows only: no sleep during a job, and a click in the window cannot pause it."""
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.SetThreadExecutionState.argtypes = [wintypes.DWORD]
    kernel.SetThreadExecutionState(0x80000001)  # CONTINUOUS | SYSTEM_REQUIRED, until this exits
    kernel.GetStdHandle.restype = wintypes.HANDLE
    kernel.GetStdHandle.argtypes = [wintypes.DWORD]
    kernel.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    stdin, mode = kernel.GetStdHandle(0xFFFFFFF6), wintypes.DWORD()
    if kernel.GetConsoleMode(stdin, ctypes.byref(mode)):
        # Extended flags on, quick edit off.
        kernel.SetConsoleMode(stdin, (mode.value | 0x80) & ~0x40)


def run(command, code, report):
    """report(output so far) is called every REPORT_SECONDS while the job prints."""
    env = {**os.environ, "PYTHONPATH": str(code), "PYTHONUTF8": "1",
           "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    process = subprocess.Popen([sys.executable, str(code / command[0]), *command[1:]], cwd=ROOT,
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    chunks = []
    last = time.monotonic()
    try:
        while chunk := os.read(process.stdout.fileno(), 65536):
            chunks.append(chunk)
            print(chunk.decode("utf-8", "replace"), end="", flush=True)
            if time.monotonic() - last > REPORT_SECONDS:
                report(b"".join(chunks).decode("utf-8", "replace"))
                last = time.monotonic()
        exit_code = process.wait()
    except KeyboardInterrupt:
        process.kill()
        process.wait()
        chunks.append(b"\n[stopped by user]\n")
        exit_code = -1
    return exit_code, b"".join(chunks).decode("utf-8", "replace")


def send(path, content, message):
    """Commit one file onto the results branch without a checkout, then push it."""
    index = {"GIT_INDEX_FILE": str(WORK / f"index-{Path(path).stem}")}
    who = {f"GIT_{role}_{k}": v for role in ("AUTHOR", "COMMITTER")
           for k, v in (("NAME", "PC runner"), ("EMAIL", "pc-runner@localhost"))}
    blob = git("hash-object", "-w", "--stdin", data=content.encode("utf-8")).decode().strip()
    for attempt in range(5):  # another window may be sending as well
        try:
            tip = fetch_results()
            git("read-tree", tip or "--empty", env=index)
            git("update-index", "--add", "--cacheinfo", f"100644,{blob},{path}", env=index)
            tree = git("write-tree", env=index).decode().strip()
            commit = git("commit-tree", tree, *(["-p", tip] if tip else []), "-m", message,
                         env=who).decode().strip()
            git("push", "--quiet", "--no-verify", "origin", f"{commit}:refs/heads/{RESULTS_BRANCH}")
            return
        except Problem:
            if attempt == 4:
                raise
            time.sleep(2 + attempt * random.random())


def choose(sha):
    """The jobs to do now, each with its lock, and whether no other window is at work."""
    first = json.loads(git("show", f"{sha}:remote/job.json"))
    jobs = {"lock": first, "lock-beside": first.pop("beside", None)}
    tip, todo, alone = fetch_results(), [], True
    for name, job in jobs.items():
        held = lock(name)
        if held is None:
            alone = False
        elif job is None or ("--beside" in sys.argv and job is first):
            held.close()
        elif not re.fullmatch(r"[\w-]+", job["id"]):
            raise Problem("Bad job id")
        # A job marked "repeat", such as the match viewer, runs on every double-click.
        elif not job.get("repeat") and already_done(tip, f"results/{job['id']}.txt"):
            print(f"Nothing new to run. {job['id']} already finished and its output was sent.")
            held.close()
        else:
            todo.append((job, held))
    if not todo and not alone:
        raise Problem("A job is already running in another window.")
    return todo, alone


def another_window():
    """The job beside this one. It goes on when this window is closed."""
    new = {"creationflags": subprocess.CREATE_NEW_CONSOLE} if os.name == "nt" else {"start_new_session": True}
    subprocess.Popen([sys.executable, "-u", __file__, "--beside"], cwd=ROOT, **new)


def main():
    WORK.mkdir(exist_ok=True)
    hide_work_folder()
    sha = git("rev-parse", CODE_REF).decode().strip()
    todo, alone = choose(sha)
    if not todo:
        return
    code = unpack(sha, alone)
    job, held = todo[0]
    path = f"results/{job['id']}.txt"
    if len(todo) > 1:
        todo[1][1].close()
        print(f"A second window opens for {todo[1][0]['id']}: {todo[1][0]['about']}\n", flush=True)
        another_window()
    print(f"Job {job['id']}: {job['about']}\n", flush=True)
    start = time.monotonic()

    def render(status, exit_code, output):
        return scrub(f"status: {status}\nexit code: {exit_code}\ncode: {sha}\n"
                     f"seconds: {time.monotonic() - start:.0f}\n\n{output.replace(chr(13), '')}")

    def report(output):
        try:
            send(path, render("running", "", output), f"Progress of {job['id']}")
        except Problem:
            pass  # the final send reports any real problem

    prepare_console()
    exit_code, output = run(job["command"], code, report)
    status = "ok" if exit_code == 0 else "failed"
    text = render(status, exit_code, output)
    log = WORK / f"{job['id']}.txt"
    log.write_text(text, encoding="utf-8")
    print("\nJob finished." if exit_code == 0 else "\nThe job hit an error. Claude will get the details.")
    print("Sending the output to GitHub (a sign-in window may open the first time)...", flush=True)
    try:
        send(path, text, f"Result of {job['id']}: {status}")
    except Problem as e:
        raise Problem(f"The output could not be sent. {e}\nIt is saved here instead: {log}") from None
    print("SENT. Tell Claude it's done.")
    held.close()


if __name__ == "__main__":
    problem = None
    try:
        main()
    except Problem as e:
        problem = f"\nPROBLEM: {e}"
        print(problem)
    if "--beside" in sys.argv:
        print("\nThis window can be closed.", flush=True)
        time.sleep(float(os.environ.get("CLAUDE_STAY_SECONDS", 36000)))
    sys.exit(1 if problem else 0)
