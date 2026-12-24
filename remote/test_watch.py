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
        import torch
        from main import Model
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root, env = Path(tmp) / "RocketPreTrain", {**os.environ, "PYTHONPATH": str(REPO), "PYTHONUTF8": "1"}
            inner, nexto = root / "RocketPreTrain", root / "checkpoints/nexto_exact"
            for folder in (inner / "data/gc/states", nexto):
                folder.mkdir(parents=True)
            (inner / "data/gc/states/shard_00000.zst").touch()
            for name in ("checkpoint_v4_1", "checkpoint_v4_orientfix_1"):
                torch.save({"model": Model().state_dict()}, inner / f"{name}.pt")
            table = torch.zeros(90, 8)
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
            out = process.communicate("9\n1\n2g\nq\n", timeout=180)[0]
            print(out, f"\n{time.monotonic() - start:.0f}s")
            self.assertEqual(process.returncode, 0)
            for text in ("type a number from 1 to 3", "BLUE = new V4    ORANGE = old V4",
                         "BLUE = new V4    ORANGE = Nexto BC"):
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
