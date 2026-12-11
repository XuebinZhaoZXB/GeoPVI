"""Persistent local Julia process; binary arrays over pipes, no Julia embedding.

The protocol is private to this wrapper. Numeric arrays use column-major,
little-endian float64/int64 storage on the wire; no pickle or code evaluation.
"""
import atexit
import os
from pathlib import Path
import queue
import struct
import subprocess
import tempfile
import threading
from multiprocessing.util import Finalize
import numpy as np


def _read_exact(stream, size):
    chunks = bytearray()
    while len(chunks) < size:
        piece = stream.read(size-len(chunks))
        if not piece:
            raise EOFError('Julia process closed its output pipe')
        chunks.extend(piece)
    return bytes(chunks)


def _size(stream):
    return struct.unpack('<Q', _read_exact(stream, 8))[0]


def _write(stream, value):
    if value is None:
        stream.write(b'n')
    elif isinstance(value, (bool, np.bool_)):
        stream.write(b'b'+bytes([bool(value)]))
    elif isinstance(value, (int, np.integer)):
        stream.write(b'i'+struct.pack('<q', int(value)))
    elif isinstance(value, (float, np.floating)):
        stream.write(b'f'+struct.pack('<d', float(value)))
    elif isinstance(value, str):
        data = value.encode('utf8')
        stream.write(b's'+struct.pack('<Q', len(data))+data)
    elif isinstance(value, np.ndarray):
        if value.dtype.kind not in 'biuf':
            raise TypeError('only real numerical arrays may cross the Julia bridge')
        integer = value.dtype.kind in 'biu'
        a = np.asarray(value, dtype='<i8' if integer else '<f8', order='F')
        stream.write((b'I' if integer else b'F')+struct.pack('<Q', a.ndim))
        stream.write(struct.pack('<'+'Q'*a.ndim, *a.shape))
        stream.write(a.tobytes(order='F'))
    elif isinstance(value, (tuple, list)):
        stream.write(b't'+struct.pack('<Q', len(value)))
        for item in value:
            _write(stream, item)
    else:
        raise TypeError(f'unsupported bridge value: {type(value).__name__}')


def _read(stream):
    tag = _read_exact(stream, 1)
    if tag == b'n':
        return None
    if tag == b'b':
        return bool(_read_exact(stream, 1)[0])
    if tag == b'i':
        return struct.unpack('<q', _read_exact(stream, 8))[0]
    if tag == b'f':
        return struct.unpack('<d', _read_exact(stream, 8))[0]
    if tag == b's':
        return _read_exact(stream, _size(stream)).decode('utf8')
    if tag == b't':
        return tuple(_read(stream) for _ in range(_size(stream)))
    if tag in (b'I', b'F'):
        rank = _size(stream)
        if rank > 8:
            raise RuntimeError('invalid array rank from Julia process')
        shape = tuple(_size(stream) for _ in range(rank))
        count = 1
        for n in shape:
            count *= n
        a = np.frombuffer(_read_exact(stream, 8*count), dtype='<i8' if tag == b'I' else '<f8')
        return a.reshape(shape, order='F').copy()
    raise RuntimeError(f'invalid response tag from Julia process: {tag!r}')


class ProcessBridge:
    def __init__(self, runtime):
        self._owner = os.getpid()
        self._closed = False
        self._messages = queue.Queue()
        self._errors = tempfile.TemporaryFile()
        self._process = subprocess.Popen(
            [runtime.executable, '--startup-file=no', '--threads=1', '--project='+runtime.project,
             str(Path(runtime.project)/'Server.jl')],
            env=runtime.environment(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self._errors)
        self._reader = threading.Thread(target=self._receive, daemon=True)
        self._reader.start()
        atexit.register(self.close)
        # Pool workers do not reliably run ordinary atexit callbacks.
        self._finalizer = Finalize(self, self.close, exitpriority=10)
        try:
            if self._response(timeout=600) != ('ready', 1):
                raise RuntimeError('unexpected Julia bridge handshake')
        except BaseException:
            self.close()
            raise

    def _receive(self):
        try:
            while True:
                self._messages.put(_read(self._process.stdout))
        except Exception as exc:
            self._messages.put(exc)

    def _response(self, timeout=None):
        try:
            result = self._messages.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError('Julia process startup timed out') from None
        if isinstance(result, Exception):
            self._errors.seek(0, 2)
            end = self._errors.tell()
            self._errors.seek(max(0, end-8192))
            log = self._errors.read().decode('utf8', errors='replace')
            raise RuntimeError(f'Julia backend stopped: {result}\n{log}') from result
        return result

    def _call(self, name, *args):
        if self._closed or self._owner != os.getpid():
            raise RuntimeError('Julia backend is closed or inherited through fork; use spawn')
        try:
            _write(self._process.stdin, (name, args))
            self._process.stdin.flush()
            status, result = self._response()
        except BaseException:
            self.close()
            raise
        if status != 'ok':
            raise RuntimeError(f'Julia {name} failed: {result}')
        return result

    def predict(self, *args):
        return self._call('predict', *args)

    def loss_gradient(self, *args):
        return self._call('loss_gradient', *args)

    def ray(self, *args):
        return self._call('ray', *args)

    def close(self):
        if self._closed or self._owner != os.getpid():
            return
        self._closed = True
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=5)
        self._process.stdin.close()
        self._reader.join(timeout=5)
        self._process.stdout.close()
        self._errors.close()
        self._finalizer.cancel()
        atexit.unregister(self.close)
