"""Run the job in remote/job.json on Charlie's PC and push its output to GitHub.

Started by run_claude.bat from the RocketPreTrain folder. Standard library only.
The job's code is unpacked into .claude-runner/, so the working tree, index and
current branch are never touched. Jobs run with the RocketPreTrain folder as the
working directory, so relative paths such as data/ mean the real local data.

Output goes to results/<job id>.txt on RESULTS_BRANCH. The repository is public:
the home folder, user name and secret-looking environment values are removed.
"""
import io
import json
import os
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


class Problem(Exception):
    pass


def git(*args, data=None, env=None):
    r = subprocess.run(["git", *args], cwd=ROOT, input=data, capture_output=True,
                       env={**os.environ, **(env or {})})
    if r.returncode:
        raise Problem(f"git {args[0]} failed: {r.stderr.decode(errors='replace').strip()}")
    return r.stdout


def lock():
    """Held until this process exits, so two windows cannot run at once."""
    f = open(WORK / "lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise Problem("A job is already running in another window.") from None
    return f


def hide_work_folder():
    """Ignore .claude-runner locally, without editing the tracked .gitignore."""
    path = Path(git("rev-parse", "--git-path", "info/exclude").decode().strip())
    path = path if path.is_absolute() else ROOT / path
    text = path.read_text() if path.exists() else ""
    if "/.claude-runner/" not in text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.rstrip("\n") + "\n/.claude-runner/\n")


def unpack(sha):
    target = WORK / f"code-{sha[:12]}"
    for old in WORK.glob("code-*"):
        if old != target:
            shutil.rmtree(old, ignore_errors=True)
    if not target.exists():
        part = WORK / "code-part"
        with zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", sha))) as z:
            z.extractall(part)
        part.rename(target)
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
    home = str(Path.home())
    for p in (home, home.replace("\\", "/"), home.replace("\\", "\\\\")):
        text = re.sub(re.escape(p), "~", text, flags=re.I)
    user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    if len(user) >= 3:
        text = re.sub(rf"(?<=[\\/]){re.escape(user)}(?=[\\/])", "[user]", text, flags=re.I)
    if len(text) > MAX_LOG:
        text = text[:MAX_LOG // 10] + "\n[... middle removed ...]\n" + text[-MAX_LOG * 9 // 10:]
    return text


def run(command, code):
    env = {**os.environ, "PYTHONPATH": str(code), "PYTHONUTF8": "1",
           "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    process = subprocess.Popen([sys.executable, str(code / command[0]), *command[1:]], cwd=ROOT,
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    chunks = []
    try:
        while chunk := os.read(process.stdout.fileno(), 65536):
            chunks.append(chunk)
            print(chunk.decode("utf-8", "replace"), end="", flush=True)
        exit_code = process.wait()
    except KeyboardInterrupt:
        process.kill()
        process.wait()
        chunks.append(b"\n[stopped by user]\n")
        exit_code = -1
    return exit_code, b"".join(chunks).decode("utf-8", "replace").replace("\r\n", "\n")


def send(path, content, message):
    """Commit one file onto the results branch without a checkout, then push it."""
    index = {"GIT_INDEX_FILE": str(WORK / "index")}
    who = {f"GIT_{role}_{k}": v for role in ("AUTHOR", "COMMITTER")
           for k, v in (("NAME", "PC runner"), ("EMAIL", "pc-runner@localhost"))}
    blob = git("hash-object", "-w", "--stdin", data=content.encode("utf-8")).decode().strip()
    for attempt in range(3):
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
            if attempt == 2:
                raise
            time.sleep(2)


def main():
    WORK.mkdir(exist_ok=True)
    held = lock()
    hide_work_folder()
    sha = git("rev-parse", CODE_REF).decode().strip()
    job = json.loads(git("show", f"{sha}:remote/job.json"))
    if not re.fullmatch(r"[\w-]+", job["id"]):
        raise Problem("Bad job id")
    path = f"results/{job['id']}.txt"
    if already_done(fetch_results(), path):
        print(f"Nothing new to run. {job['id']} already finished and its output was sent.")
        return
    code = unpack(sha)
    print(f"Job {job['id']}: {job['about']}\n", flush=True)
    start = time.monotonic()
    exit_code, output = run(job["command"], code)
    status = "ok" if exit_code == 0 else "failed"
    text = scrub(f"status: {status}\nexit code: {exit_code}\ncode: {sha}\n"
                 f"seconds: {time.monotonic() - start:.0f}\n\n{output}")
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
    try:
        main()
    except Problem as e:
        print(f"\nPROBLEM: {e}")
        sys.exit(1)
