# dup.py
#
# Duplicate request suppression for :class:`pyrad.server.Server` and
# :class:`pyrad.server_async.ServerAsync`.
#
# A NAS which does not receive a reply resends the request unchanged. Without
# duplicate tracking every copy runs the packet handler again, which can bill
# accounting records twice or consume one-time credentials twice. The
# :class:`DuplicateCache` remembers requests which passed host and packet
# validation and were handed to a handler, and replays the bytes of the most
# recent reply to retransmissions inside the configured window.

__docformat__ = "restructuredtext en"

import logging
import threading
from collections import OrderedDict


logger = logging.getLogger('pyrad')

# Attribute stamped by ``Server.CreateReplyPacket`` on a reply so that the
# reply send path can find the deduplication key of the request it answers.
DUP_KEY_ATTR = '_pyrad_dup_key'


def validate_dup_window(value):
    """Validate the ``dup_window`` constructor parameter.

    :param value: window length in seconds
    :return: the validated value
    :raises ValueError: if the value is a bool, not a number, or negative
    """
    # bool is a subclass of int, but True/False are not meaningful windows
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            'dup_window must be a number of seconds (int or float), '
            'got %r' % (value,))
    if value < 0:
        raise ValueError(
            'dup_window must be non-negative, got %r' % (value,))
    return value


def validate_dup_max_entries(value):
    """Validate the ``dup_max_entries`` constructor parameter.

    :param value: maximum number of registered requests and waiting copies
    :return: the validated value
    :raises ValueError: if the value is not a positive integer
    """
    # reject bool explicitly even though isinstance(True, int) is true
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            'dup_max_entries must be a positive integer, got %r' % (value,))
    return value


def make_dup_key(source, code, identifier, authenticator):
    """Build the identity key of a RADIUS request.

    Two requests are duplicates exactly when their source IP and UDP port,
    RADIUS code, Identifier and Request Authenticator are all equal.

    :param source: ``(address, port)`` as reported by the socket, or just the
        source address
    :type source: tuple or str
    :param code: RADIUS packet code
    :type code: int
    :param identifier: RADIUS Identifier
    :type identifier: int
    :param authenticator: Request Authenticator (16 bytes on the wire)
    :type authenticator: bytes
    :return: hashable deduplication key
    :rtype: tuple
    """
    if isinstance(source, (tuple, list)):
        source_address = source[0]
        source_port = source[1]
    else:
        source_address = source
        source_port = None
    return (source_address, source_port, code, identifier, authenticator)


def dup_key_from_packet(pkt, source=None):
    """Return the deduplication key of a received request packet.

    :param pkt: decoded request, with ``code``, ``id`` and
        ``authenticator`` set
    :type pkt: pyrad.packet.Packet
    :param source: source address tuple, defaults to ``pkt.source``
    :return: deduplication key
    :rtype: tuple
    """
    if source is None:
        source = pkt.source
    return make_dup_key(source, pkt.code, pkt.id, pkt.authenticator)


def dup_key_from_reply(reply, source=None):
    """Return the deduplication key of the request answered by a reply.

    The key is the one stamped by ``Server.CreateReplyPacket`` when present;
    otherwise it is reconstructed from the reply: a reply created with
    :meth:`pyrad.packet.Packet.CreateReply` carries the request Identifier
    and Request Authenticator and ``_request_code`` holds the request code.

    :param reply: reply packet being sent
    :type reply: pyrad.packet.Packet
    :param source: client address the reply is sent to, defaults to
        ``reply.source``
    :return: deduplication key
    :rtype: tuple
    """
    key = getattr(reply, DUP_KEY_ATTR, None)
    if key is not None:
        return key
    if source is None:
        source = getattr(reply, 'source', None)
    return make_dup_key(source,
                        getattr(reply, '_request_code', None),
                        reply.id, reply.authenticator)


class _Entry:
    """One registered request and the duplicate copies waiting for a reply."""

    __slots__ = ('first_seen', 'expires_at', 'reply_bytes', 'waiters')

    def __init__(self, now, window):
        self.first_seen = now
        self.expires_at = now + window
        # bytes of the most recent reply sent for this request, or None
        self.reply_bytes = None
        # callables ``send_copy(data)`` delivering a queued duplicate reply
        self.waiters = []


class DuplicateCache:
    """Bounded, time-windowed cache of recent requests and their replies.

    The cache is shared by the blocking and async servers so the semantics
    are identical. Every method is safe to call from the event loop thread;
    a lock also makes the blocking server usable when a handler sends a
    reply from another thread.

    Slot accounting: each registered request (its :class:`_Entry`) occupies
    one slot and each duplicate arriving before the first reply and queued as
    a waiter occupies one more. When adding a slot would exceed
    ``max_entries`` the entry registered first (oldest in insertion order)
    is discarded together with all its waiters.
    """

    def __init__(self, window, max_entries):
        """
        :param window: duplicate window in seconds (positive)
        :type window: int or float
        :param max_entries: maximum number of registered requests plus
            waiting duplicates
        :type max_entries: int
        """
        self.window = window
        self.max_entries = max_entries
        self._entries = OrderedDict()
        self._lock = threading.RLock()

    def slot_count(self):
        """Return the number of occupied slots (entries plus waiters)."""
        with self._lock:
            return sum(1 + len(entry.waiters)
                       for entry in self._entries.values())

    def entry_count(self):
        """Return the number of registered requests."""
        with self._lock:
            return len(self._entries)

    def _purge_expired_locked(self, now):
        for key in [key for key, entry in self._entries.items()
                    if now >= entry.expires_at]:
            del self._entries[key]

    def _enforce_limit_locked(self):
        # Adding one primary or one waiter grows the slot count by at most
        # one, and discarding an entry frees at least its own slot, so the
        # loop normally runs once. It stays a loop for safety.
        while self.slot_count_locked() > self.max_entries:
            self._entries.popitem(last=False)

    def slot_count_locked(self):
        return sum(1 + len(entry.waiters)
                   for entry in self._entries.values())

    def process(self, key, now, send_copy):
        """Process a validated incoming request against the cache.

        This is called only after the source host and packet checks passed
        and immediately before the request handler would run.

        :param key: deduplication key of the request
        :type key: tuple
        :param now: current time from ``time.monotonic()``
        :type now: float
        :param send_copy: callable taking the cached reply bytes and sending
            a copy to the source of *this* incoming packet
        :type send_copy: callable
        :return: True when this is a new request the caller must hand to the
            handler; False when it is a duplicate which was replayed with
            the cached reply or queued until the reply is sent
        :rtype: bool
        """
        replay_bytes = None
        with self._lock:
            self._purge_expired_locked(now)

            entry = self._entries.get(key)
            if entry is not None:
                if entry.reply_bytes is not None:
                    # a reply was already sent: replay its latest bytes
                    replay_bytes = entry.reply_bytes
                else:
                    # no reply yet: queue this duplicate; it gets the reply
                    # as soon as the handler sends it, or is discarded with
                    # the entry on eviction/expiry/handler failure
                    entry.waiters.append(send_copy)
                    self._enforce_limit_locked()
                is_new = False
            else:
                entry = _Entry(now, self.window)
                self._entries[key] = entry
                self._enforce_limit_locked()
                is_new = True

        if replay_bytes is not None:
            # send outside the lock: this is a UDP write to the duplicate's
            # source and must not hold up cache bookkeeping
            send_copy(replay_bytes)
        return is_new

    def record_reply(self, key, reply_bytes, now=None):
        """Remember the bytes of a reply the handler just sent.

        The latest reply replaces any previous one, so duplicates arriving
        afterwards receive exactly those bytes. Duplicates queued before the
        reply are flushed with the same bytes. A reply arriving after the
        window ended (``now >= expires_at``) no longer belongs to the
        registration: the entry and its waiters are discarded and the
        reply is not cached.

        :param key: deduplication key of the request answered
        :type key: tuple
        :param reply_bytes: the exact bytes sent on the wire
        :type reply_bytes: bytes
        :param now: current time from ``time.monotonic()``; when given,
            used for the window-end check
        :type now: float or None
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                # the registration expired or was evicted/invalidated; the
                # reply itself was already sent by the caller
                return
            if now is not None and now >= entry.expires_at:
                # the window is over: this late reply must not satisfy
                # waiting duplicates or be replayed to later retransmits
                del self._entries[key]
                return
            entry.reply_bytes = bytes(reply_bytes)
            waiters = entry.waiters
            entry.waiters = []

        for send_copy in waiters:
            try:
                send_copy(entry.reply_bytes)
            except Exception:
                logger.debug('Failed to flush waiting duplicate reply',
                             exc_info=True)

    def discard(self, key):
        """Invalidate a registration whose handler raised an exception.

        The entry and its waiting duplicates are removed; a retransmitted
        packet with the same key is then processed as a new request.

        :param key: deduplication key of the failed request
        :type key: tuple
        """
        with self._lock:
            self._entries.pop(key, None)
