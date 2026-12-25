"""Bounded image-request retries for assigned-pose capture only."""
import json
import time
from datetime import datetime, timezone


class ImageRetryClient:
    def __init__(self, factory, timeout_errors, log_path, attempts=3, backoff_s=2.):
        self._factory = factory
        self._errors = timeout_errors
        self._client = factory()
        self._log_path = log_path
        self._attempts = attempts
        self._backoff = backoff_s
        self._context = {}
        self._request = 0

    def __getattr__(self, name):
        return getattr(self._client, name)

    def context(self, case, frame):
        self._context = dict(case=case, frame=frame)

    def _log(self, **event):
        with self._log_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),
                request=self._request, **self._context, **event))+'\n')

    def simGetImages(self, *args, **kwargs):
        self._request += 1
        for attempt in range(1, self._attempts+1):
            start = time.monotonic()
            self._log(event='image_start', attempt=attempt)
            try:
                result = self._client.simGetImages(*args, **kwargs)
            except self._errors as error:
                self._log(event='image_timeout', attempt=attempt,
                          seconds=time.monotonic()-start, error=repr(error))
                if attempt == self._attempts:
                    raise
                print('Image timeout:', self._context, 'attempt', attempt,
                      'reconnecting before retry', flush=True)
                transport = getattr(self._client, 'client', None)
                if transport is not None and hasattr(transport, 'close'):
                    try:
                        transport.close()
                    except Exception as close_error:
                        self._log(event='close_error', error=repr(close_error))
                time.sleep(self._backoff)
                self._client = self._factory()
                # Never silently resume an advancing simulation after a timeout.
                if not self._client.ping() or not self._client.simIsPause():
                    raise RuntimeError('Retry requires responsive, paused AirSim') from error
                self._log(event='reconnected', attempt=attempt)
            except Exception as error:
                self._log(event='image_error', attempt=attempt,
                          seconds=time.monotonic()-start, error=repr(error))
                raise
            else:
                self._log(event='image_ok', attempt=attempt,
                          seconds=time.monotonic()-start)
                return result
