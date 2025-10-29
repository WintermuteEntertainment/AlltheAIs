# live_log_watcher.py
import time
import os

def tail_log_file(path="aletheia_debug.log"):
    with open(path, "r") as file:
        file.seek(0, os.SEEK_END)  # Go to end
        while True:
            line = file.readline()
            if not line:
                time.sleep(0.2)
                continue
            print(f"\033[90m[debug] {line.strip()}\033[0m")

if __name__ == "__main__":
    tail_log_file()

