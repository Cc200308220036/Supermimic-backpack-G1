"""Advise Linux to reclaim only the input pages already read by this FS1 job."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def compressed_position(pid, archive):
    descriptors = Path(f'/proc/{pid}/fd')
    try:
        for path in descriptors.iterdir():
            try:
                if path.resolve() != archive:
                    continue
                for line in (descriptors.parent / 'fdinfo' / path.name).read_text().splitlines():
                    if line.startswith('pos:'):
                        return int(line.split()[1])
            except (OSError, ValueError):
                continue
    except FileNotFoundError:
        pass
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    args = parser.parse_args()
    archive = args.archive.resolve(strict=True)
    command = [sys.executable, '-B', '-m', 'data_tools.fs1', 'convert',
               '--run', str(args.run), '--output', str(args.output)]
    with archive.open('rb') as advice, (args.run / 'cache-advice.jsonl').open('a') as log:
        process = subprocess.Popen(command)
        last = 0
        while process.poll() is None:
            position = compressed_position(process.pid, archive)
            # Read-ahead does not need eviction; the gzip/tar buffers own past bytes.
            safe = max(0, position - 2 * 1024 ** 2) & -os.sysconf('SC_PAGESIZE')
            if safe - last >= 32 * 1024 ** 2:
                os.posix_fadvise(advice.fileno(), last, safe - last, os.POSIX_FADV_DONTNEED)
                log.write(json.dumps(dict(pid=process.pid, offset=last, length=safe-last,
                                          compressed_position=position)) + '\n')
                log.flush()
                last = safe
            time.sleep(1)
        return process.returncode


if __name__ == '__main__':
    sys.exit(main())

