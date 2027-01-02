import json, tempfile, unittest
from chimera1b.training_logs import TrainingLogger, analyze_log
class TestLogs(unittest.TestCase):
    def test_log_and_analyze(self):
        with tempfile.TemporaryDirectory() as d:
            log = TrainingLogger(d, kind="main")
            log.config({"lr": 3e-4}); log.hardware()
            for i in range(12):
                log.step(i, loss=2.0 - i * 0.1, lr=3e-4)
            summary = log.finish(final_loss=0.9)
            result = analyze_log(summary["log_path"])
            self.assertEqual(result["steps"], 12)
            self.assertLess(result["last_loss"], result["first_loss"])
if __name__ == "__main__":
    unittest.main()
