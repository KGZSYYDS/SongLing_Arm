"""Keep diagnostic disk I/O off the inference/goal-update thread."""
import logging
import threading
import time


class LatestArtifactWriter:
    def __init__(self, save, *, interval=1.):
        self.save = save
        self.interval = interval
        self.condition = threading.Condition()
        self.pending = None
        self.closing = False
        self.thread = threading.Thread(target=self.run, name='deployment-artifacts', daemon=True)
        self.thread.start()

    def submit(self, payload):
        with self.condition:
            if not self.closing:
                self.pending = payload
                self.condition.notify()

    def run(self):
        next_write = 0.
        while True:
            with self.condition:
                while self.pending is None and not self.closing:
                    self.condition.wait()
                if self.pending is None and self.closing:
                    return
                delay = next_write-time.perf_counter()
                if delay > 0 and not self.closing:
                    self.condition.wait(delay)
                    continue
                payload, self.pending = self.pending, None
            try:
                self.save(payload)
            except Exception:
                logging.getLogger('piper.deployment').exception('diagnostic_artifact_write_failed')
            next_write = time.perf_counter()+self.interval

    def close(self):
        with self.condition:
            self.closing = True
            self.condition.notify_all()
        self.thread.join(timeout=5)
