"""Run a command on a private Xvfb display with GLX enabled."""
import os
import select
import subprocess
import sys


def main():
    read_fd, write_fd = os.pipe()
    with subprocess.Popen(
        ["Xvfb", "-displayfd", str(write_fd), "-screen", "0", "1280x1024x24",
         "-nolisten", "tcp", "-noreset", "+extension", "GLX"],
        pass_fds=(write_fd,), stdout=subprocess.DEVNULL,
    ) as server:
        os.close(write_fd)
        try:
            if not select.select([read_fd], [], [], 20)[0]:
                raise RuntimeError("Xvfb did not initialize")
            display = os.read(read_fd, 64).strip().decode()
            if not display.isdecimal():
                raise RuntimeError("Xvfb failed before allocating a display")
            env = dict(os.environ, DISPLAY=":" + display)
            env.setdefault("LP_NUM_THREADS", "2")
            return subprocess.run(sys.argv[1:], env=env).returncode
        finally:
            os.close(read_fd)
            server.terminate()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python scripts/with_display.py COMMAND [ARGS ...]")
    sys.exit(main())
