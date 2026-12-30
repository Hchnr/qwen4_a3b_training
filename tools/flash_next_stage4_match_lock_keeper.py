"""Master lock keeper; EOF does not imply remote work has finished."""
import json
import signal
import sys
import time

from flash_next_stage4_match_locks import acquire_locks, release_locks


def main():
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    held = acquire_locks()
    print(json.dumps({'status':'READY','locks':len(held)}), flush=True)
    try:
        while True:
            line = sys.stdin.readline()
            if line == 'RELEASE_AFTER_ECHILD\n':
                break
            if not line:
                # A disconnected controller is not evidence of completion.
                time.sleep(1)
    finally:
        release_locks(held)
    print(json.dumps({'status':'RELEASED'}), flush=True)


if __name__ == '__main__':
    main()
