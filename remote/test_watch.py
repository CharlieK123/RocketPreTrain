"""Run watch.py's menu and two short matches. On Windows this opens the real RLViser."""
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
STEPS = 75
# Stands in for RLViser off Windows: counts frames until told to quit.
FAKE = f"""#!{sys.executable}
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("127.0.0.1", 45243))
s.settimeout(60)
print("noise from the viewer", flush=True)
frames = 0
while len(s.recv(65536)) > 200 or not frames:
    frames += 1
open("frames.txt", "a").write(f"{{frames}}\\n")
"""


def viewer_running():
    return "rlviser.exe" in subprocess.run(["tasklist"], capture_output=True, text=True).stdout


class TestWatch(unittest.TestCase):
    def test_menu_and_matches(self):
        self.watch((), "9\n3g\nq\n", ("type a number from 1 to 4", "BLUE = new V4    ORANGE = new V4",
                                      "BLUE = new V4    ORANGE = Nexto BC"))

    def test_copies_of_people(self):
        self.watch(("no-spin-on-time_cccc-lead21-mean_4", "both-plans-more-games_50-lead1-mean_6", "both-plans-more-games_50-lead1-mean_7"), "9\n3\nq\n",
                   ("type a number from 1 to 8", "BLUE = both plans more games    ORANGE = Nexto BC", "2  no spin on time (blue) vs Nexto BC",
                    "BLUE = both plans more games    ORANGE = both plans more games", "drive a person's run-up"))

    def watch(self, copies, typed, texts):
        """Play the first match and what is typed into the menu, with these copies of people next to the older bots."""
        import torch
        from bc_loader import load_action_table
        from main import Model
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root, env = Path(tmp) / "RocketPreTrain", {**os.environ, "PYTHONPATH": str(REPO), "PYTHONUTF8": "1"}
            inner, nexto = root / "RocketPreTrain", root / "checkpoints/nexto_exact"
            for folder in (inner / "data/gc/states", nexto):
                folder.mkdir(parents=True)
            (inner / "data/gc/states/shard_00000.zst").touch()
            for name in ("checkpoint_v4_1", "checkpoint_v4_orientfix_1"):
                torch.save({"model": Model().state_dict()}, inner / f"{name}.pt")
            for name in copies:
                torch.save({"model": Model().state_dict()}, inner / f"checkpoint_v4_{name}.pt")
            table = torch.from_numpy(load_action_table()[:90])
            torch.save({"model": Model(action_space=90).state_dict(), "action_table": table}, nexto / "epoch_001.pt")
            if os.name != "nt":
                viewer = Path(tmp) / "rocket_league_BC/RocketBC"
                viewer.mkdir(parents=True)
                env["HOME"] = tmp
                (viewer / "rlviser.exe").touch()
                (viewer / "rlviser").write_text(FAKE)
                (viewer / "rlviser").chmod(0o755)
            elif not (Path.home() / "rocket_league_BC/RocketBC/rlviser.exe").is_file():
                self.skipTest("RocketBC is not here")
            process = subprocess.Popen(
                [sys.executable, str(REPO / "remote/watch.py"), "--steps", str(STEPS)], cwd=root, env=env, text=True,
                encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            seen = []
            if os.name == "nt":
                def look():
                    while process.poll() is None:
                        seen.append(viewer_running())
                        time.sleep(.5)
                threading.Thread(target=look, daemon=True).start()
            # Reading to the end proves that the viewer does not keep the output open.
            start = time.monotonic()
            out = process.communicate(typed, timeout=180)[0]
            print(out, f"\n{time.monotonic() - start:.0f}s")
            self.assertEqual(process.returncode, 0)
            for text in texts:
                self.assertIn(text, out)
            self.assertEqual(out.count("STOPPED"), 2)
            self.assertNotIn("noise", out)
            if os.name != "nt":
                # The first frames are lost while the viewer starts, as on a real PC.
                frames = [int(n) for n in (viewer / "frames.txt").read_text().split()]
                self.assertEqual(len(frames), 2)
                self.assertGreater(min(frames), STEPS // 2)
            else:
                self.assertIn(True, seen)
                time.sleep(3)
                self.assertFalse(viewer_running())


if __name__ == "__main__":
    unittest.main()
