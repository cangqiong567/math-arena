import subprocess
import sys
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
script_path = os.path.join(script_dir, "smoke_interference.py")

print(f"Running: {script_path}")
result = subprocess.run(
    [sys.executable, script_path],
    cwd=script_dir,
    capture_output=False,
    text=True
)
print(f"\nExit code: {result.returncode}")