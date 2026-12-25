"""End-to-end test of the launcher against a throwaway origin. On Windows it runs the .bat."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import venv
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CODE = "claude/project-thread-5ftm7g"
RESULTS = "claude/pc-results"


def git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd,
                          check=True, capture_output=True, text=True, encoding="utf-8").stdout


class TestLauncher(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.origin, self.dev, self.pc = base / "origin.git", base / "dev", base / "My PC" / "RocketPreTrain"
        git(base, "init", "-q", "--bare", "-b", "main", str(self.origin))
        git(base, "clone", "-q", str(self.origin), str(self.dev))
        git(self.dev, "checkout", "-q", "-b", "main")
        (self.dev / "remote").mkdir()
        for f in ("run_claude.bat", ".gitattributes", "remote/runner.py"):
            shutil.copy(REPO / f, self.dev / f)
        (self.dev / "main.py").write_text("print('original')\n")
        self.queue("t1", "from pathlib import Path\nprint(Path('data/x.txt').read_text())\n"
                         "print(Path.home() / 'secret')\n")
        git(self.dev, "push", "-q", "origin", "main")
        git(base, "clone", "-q", str(self.origin), str(self.pc))
        venv.create(self.pc / ".venv", with_pip=False)
        (self.pc / "data").mkdir()
        (self.pc / "data/x.txt").write_text("local data")
        (self.pc / "main.py").write_text("print('my local edit')\n")

    def queue(self, job, script, **extra):
        (self.dev / "remote/task.py").write_text(script)
        (self.dev / "remote/job.json").write_text(
            json.dumps({"id": job, "about": "test", "command": ["remote/task.py"], **extra}))
        git(self.dev, "add", "-A")
        git(self.dev, "commit", "-q", "-m", job)
        git(self.dev, "push", "-q", "origin", f"HEAD:{CODE}")

    def command(self):
        if os.name == "nt":
            return ["cmd", "/c", str(self.pc / "run_claude.bat")]
        # The same steps as the .bat
        git(self.pc, "fetch", "-q", "origin", f"+refs/heads/{CODE}:refs/claude/code")
        (self.pc / ".claude-runner").mkdir(exist_ok=True)
        (self.pc / ".claude-runner/runner.py").write_text(
            git(self.pc, "show", "refs/claude/code:remote/runner.py"))
        return [str(self.pc / ".venv/bin/python"), ".claude-runner/runner.py"]

    def click(self):
        r = subprocess.run(self.command(), cwd=self.pc, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=120)
        out = r.stdout.decode("utf-8", "replace")
        print(out)
        return out

    def result(self, job):
        return git(self.origin, "show", f"{RESULTS}:results/{job}.txt")

    def test_two_windows(self):
        """A job and the one beside it run at the same time, and one alone can be started again."""
        os.environ["CLAUDE_STAY_SECONDS"] = "0"
        self.addCleanup(os.environ.pop, "CLAUDE_STAY_SECONDS")
        meet = ("import sys, time\nfrom pathlib import Path\nme, other = sys.argv[1:]\nPath(me).touch()\n"
                "for _ in range(600):\n    if Path(other).exists(): break\n    time.sleep(.1)\nelse: sys.exit('alone')\nprint(me, 'met', other)\n")
        beside = {"id": "b1", "about": "test", "command": ["remote/task.py", "here-2", "here-1"]}
        self.queue("a1", meet, command=["remote/task.py", "here-1", "here-2"], beside=beside)
        out = self.click()
        self.assertIn("A second window opens for b1", out)
        self.assertIn("here-1 met here-2", self.result("a1"))
        for _ in range(300):
            if "here-2 met here-1" in git(self.origin, "log", "-p", RESULTS):
                break
            time.sleep(.1)
        self.assertTrue(self.result("b1").startswith("status: ok"))
        self.assertIn("Nothing new to run. a1", self.click())

        # The first job runs already, so a double-click starts the other one in the window that it opened.
        (self.pc / "here-2").unlink()
        self.queue("a2", meet, command=["remote/task.py", "here-1", "here-2"], beside=None)
        window = subprocess.Popen(self.command(), cwd=self.pc, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        while not list((self.pc / ".claude-runner").glob("code-" + git(self.dev, "rev-parse", "HEAD")[:12])):
            time.sleep(.1)
        time.sleep(1)
        self.assertIn("already running", self.click())
        self.queue("a2", meet + "\n", command=["remote/task.py", "here-1", "here-2"], beside={**beside, "id": "b2"})
        out = self.click()
        self.assertIn("here-2 met here-1", out)
        self.assertIn("SENT", out)
        self.assertIn(b"SENT", window.communicate(timeout=60)[0])
        self.assertIn("here-1 met here-2", self.result("a2"))
        self.assertTrue(self.result("b2").startswith("status: ok"))

    def test_everything(self):
        before = git(self.pc, "rev-parse", "HEAD")
        self.assertIn("SENT", self.click())
        text = self.result("t1")
        self.assertTrue(text.startswith("status: ok"))
        self.assertIn("local data", text)
        self.assertNotIn(str(Path.home()), text)
        # Local edits, branch and index are untouched; the work folder is hidden.
        self.assertEqual(git(self.pc, "rev-parse", "HEAD"), before)
        self.assertIn("my local edit", (self.pc / "main.py").read_text())
        status = git(self.pc, "status", "--porcelain")
        self.assertIn(" M main.py", status)
        self.assertNotIn("claude-runner", status)

        self.assertIn("Nothing new to run", self.click())

        self.queue("t2", "raise ValueError('boom')\n")
        self.assertIn("SENT", self.click())
        self.assertIn("ValueError: boom", self.result("t2"))
        self.queue("t2", "print('fixed')\n")  # a failed job can be run again
        self.assertIn("SENT", self.click())
        self.assertTrue(self.result("t2").startswith("status: ok"))
        self.assertIn("local data", self.result("t1"))

        # Keys that a job was given in the window never reach the public results.
        made_up = "K004" + "aB3+/" * 5 + "xy", "004" + "0a1b2c3d4e5f" + "0000000001"
        made_up += f"4_{made_up[1]}_01a2b3c4_d5e6f7_acct_Ab-c_9=",
        self.queue("t6", "".join(f"print('before', {x!r}, 'after')\n" for x in made_up) + "print('a' * 64, '0' * 64)\n")
        self.assertIn("SENT", self.click())
        self.assertEqual(self.result("t6").count("before [hidden] after"), 3)
        self.assertIn("a" * 64 + " " + "0" * 64, self.result("t6"))

        self.queue("t5", "print('again')\n", repeat=True)
        for _ in range(2):
            self.assertIn("SENT", self.click())

        # Long jobs send progress, and a job that was only running can be started again.
        os.environ["CLAUDE_REPORT_SECONDS"] = "0"
        self.addCleanup(os.environ.pop, "CLAUDE_REPORT_SECONDS")
        self.queue("t4", "import time\nprint('step one', flush=True)\ntime.sleep(2)\nprint('step two')\n")
        self.assertIn("SENT", self.click())
        log = git(self.origin, "log", "--format=%s", RESULTS)
        self.assertIn("Progress of t4", log)
        first = git(self.origin, "log", "--format=%H", "--reverse", "--grep=Progress of t4", RESULTS).split()[0]
        progress = git(self.origin, "show", f"{first}:results/t4.txt")
        self.assertTrue(progress.startswith("status: running"))
        self.assertIn("step one", progress)
        self.assertIn("step two", self.result("t4"))
        self.assertTrue(self.result("t4").startswith("status: ok"))

        git(self.pc, "remote", "set-url", "--push", "origin", str(self.origin) + "-missing")
        self.queue("t3", "print('kept locally')\n")
        self.assertIn("could not be sent", self.click())
        self.assertIn("kept locally", (self.pc / ".claude-runner/t3.txt").read_text())


if __name__ == "__main__":
    unittest.main()
