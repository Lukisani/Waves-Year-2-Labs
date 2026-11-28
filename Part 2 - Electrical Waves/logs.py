import os
import sys

class _Tee:
    # writes everything to the screen AND to the log file
    def __init__(self, *streams):
        self.streams = streams
    def write(self, text):
        for stream in self.streams:
            stream.write(text)
    def flush(self):
        for stream in self.streams:
            stream.flush()

_log = {}

def start_log(path):
    # from now on, everything printed is also written to the text file <path>
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    _log['file'] = open(path, 'w', encoding='utf-8')
    _log['stdout'] = sys.stdout
    sys.stdout = _Tee(sys.stdout, _log['file'])

def stop_log():
    sys.stdout = _log['stdout']
    _log['file'].close()