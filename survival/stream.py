import json
class RecordStream:
    """NDJSON UTF-8 ingress. Complete records publish atomically; errors are terminal."""
    def __init__(self, cohort, max_record=1048576):
        self.cohort=cohort; self.max_record=max_record; self._pending=bytearray(); self.closed=False; self.failed=False
    def feed(self, block):
        if self.closed or self.failed: raise ValueError('stream unavailable')
        count=0
        try:
            start=0
            while start < len(block):
                end=block.find(b'\n',start)
                stop=len(block) if end < 0 else end
                if len(self._pending)+stop-start > self.max_record: raise ValueError('record too long')
                self._pending.extend(block[start:stop]); start=stop+1
                if end >= 0:
                    if not self._pending: raise ValueError('empty record')
                    obj=json.loads(self._pending.decode('utf8'),parse_constant=lambda s: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
                    if not isinstance(obj,dict): raise ValueError('record object required')
                    self.cohort.publish([obj]); self._pending.clear(); count+=1
            return count
        except Exception:
            self.failed=True; raise
    def finish(self):
        if self.failed or self.closed: raise ValueError('stream unavailable')
        self.closed=True
        if self._pending: raise ValueError('truncated record: newline required')
