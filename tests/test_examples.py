import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))


class TestExamples(unittest.TestCase):
    def test_examples_exist(self):
        self.assertGreaterEqual(len(EXAMPLES), 8)
        names = [p.name for p in EXAMPLES]
        self.assertIn("01_aipw_vs_naive.py", names)
        self.assertTrue(all(p.suffix == ".py" for p in EXAMPLES))

    def test_fast_examples_run(self):
        # 03 (SA 3 seeds) and 04 (simulation) are a bit slower but still quick; run all.
        for path in EXAMPLES:
            with self.subTest(example=path.name):
                proc = subprocess.run(
                    [sys.executable, str(path)],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertEqual(proc.returncode, 0, msg=f"{path.name} failed:\n{proc.stderr[-2000:]}")
                self.assertGreater(len(proc.stdout.strip()), 50, msg=f"{path.name} printed too little")

    def test_example_01_semantics(self):
        proc = subprocess.run([sys.executable, str(ROOT / "examples" / "01_aipw_vs_naive.py")],
                              cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        out = proc.stdout
        self.assertIn("true ATE", out)
        self.assertIn("naive difference in means", out)
        self.assertIn("CATE correlation", out)


if __name__ == "__main__":
    unittest.main()
