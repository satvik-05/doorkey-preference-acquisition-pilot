"""Resume interrupted calibration, enforce the archive gate, then complete evaluation."""
import time
from filelock import FileLock, Timeout
import calibrate
from evaluate import evaluate

if __name__ == '__main__':
    root = calibrate.OUT
    with FileLock(str(root / 'replication_supervisor.lock'), timeout=0):
        while not (root / 'decision.json').exists():
            try:
                with FileLock(str(root / 'calibration.lock'), timeout=0):
                    if not (root / 'decision.json').exists():
                        calibrate.main()
            except Timeout:
                time.sleep(30)
        evaluate()
