"""TileNIC RGB submission over ordinary UDP sockets, wire version 1.

send_image returns local submitted datagrams; wait_complete confirms receiver
delivery. Semantic scores and priority order are produced exclusively by DPU.
"""
import math
import secrets
import socket
import struct

HEADER = struct.Struct('!4sBBHIIIHHHHHH')
MAGIC, VERSION = b'TNIC', 1
DATA, COMPLETE, STOP = 1, 2, 3
TILE = 16


def unpack(data):
    if len(data) < HEADER.size:
        raise ValueError('short TileNIC datagram')
    magic, version, kind, size, session, frame, tile, task, width, height, tw, th, length = HEADER.unpack_from(data)
    if magic != MAGIC or version != VERSION or size != HEADER.size:
        raise ValueError('unsupported TileNIC header')
    if kind not in (DATA, COMPLETE, STOP) or not width or not height or tw != TILE or th != TILE:
        raise ValueError('invalid TileNIC metadata')
    if len(data) != size + length or (kind == DATA and length != 768) or (kind != DATA and length):
        raise ValueError('invalid TileNIC payload length')
    count = math.ceil(width/TILE)*math.ceil(height/TILE)
    if tile >= count:
        raise ValueError('tile outside image')
    return dict(kind=kind, session=session, frame=frame, tile=tile, task=task,
                width=width, height=height, count=count), data[size:]


def control(kind, meta):
    if kind not in (COMPLETE, STOP):
        raise ValueError('not a control datagram')
    return HEADER.pack(MAGIC, VERSION, kind, HEADER.size, meta['session'], meta['frame'],
                       meta['tile'], meta['task'], meta['width'], meta['height'], TILE, TILE, 0)


class RSocket:
    def __init__(self, source=None, timeout=15, session=None):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('a positive finite timeout is required')
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if source:
            self.socket.bind(source)
        self.socket.settimeout(timeout)
        self.session = secrets.randbelow(0xffffffff)+1 if session is None else session
        if not 0 < self.session <= 0xffffffff:
            self.socket.close()
            raise ValueError('session must be a nonzero uint32')
        self.pending = None
        self.last_frame_id = -1

    def send_image(self, rgb, width, height, task_id, destination, frame_id):
        if self.pending is not None:
            raise RuntimeError('wait for the outstanding frame before submitting another')
        if not (0 < width <= 65535 and 0 < height <= 65535 and 0 <= task_id <= 65535
                and self.last_frame_id < frame_id <= 0xffffffff) or len(rgb) != width*height*3:
            raise ValueError('expected packed HWC RGB bytes and valid dimensions/IDs')
        destination = socket.gethostbyname(destination[0]), destination[1]
        self.pending = destination, frame_id, task_id, width, height
        self.last_frame_id = frame_id
        columns = (width+TILE-1)//TILE
        count = columns*((height+TILE-1)//TILE)
        for tile in range(count):
            x, y = (tile % columns)*TILE, (tile//columns)*TILE
            payload = bytearray(768)
            for row in range(min(TILE, height-y)):
                n = min(TILE, width-x)*3
                start = ((y+row)*width+x)*3
                payload[row*TILE*3:row*TILE*3+n] = rgb[start:start+n]
            header = HEADER.pack(MAGIC, VERSION, DATA, HEADER.size, self.session,
                                 frame_id, tile, task_id, width, height, TILE, TILE, 768)
            self.socket.sendto(header+payload, destination)
        return count

    def wait_result(self):
        """Return receiver COMPLETE or DPU-acknowledged early STOP."""
        if self.pending is None:
            raise RuntimeError('no outstanding frame')
        peer, frame, task, width, height = self.pending
        import time
        deadline = time.monotonic()+self.socket.gettimeout()
        original_timeout = self.socket.gettimeout()
        try:
            while True:
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('receiver completion timeout')
                self.socket.settimeout(remaining)
                data, source = self.socket.recvfrom(2048)
                try:
                    meta, _ = unpack(data)
                except ValueError:
                    continue
                if (source == peer and meta['session'] == self.session and meta['frame'] == frame
                        and (meta['task'], meta['width'], meta['height']) == (task, width, height)
                        and meta['kind'] in (COMPLETE, STOP)):
                    self.pending = None
                    return meta
        finally:
            self.socket.settimeout(original_timeout)

    def wait_complete(self):
        result = self.wait_result()
        if result['kind'] != COMPLETE:
            raise RuntimeError('receiver stopped this frame before full delivery')
        return result

    def close(self):
        self.socket.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def r_socket(**kwargs):
    return RSocket(**kwargs)
