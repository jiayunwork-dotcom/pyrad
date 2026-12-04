"""Tests for the duplicate-request window of Server, ServerAsync and Proxy.

The tests use real loopback UDP sockets (the blocking server is driven by a
small poller thread with a stop event, the async server runs in
``asyncio.run``) and, for the cache state machine, explicit timestamps.
"""
import asyncio
import contextlib
import logging
import select
import socket
import threading
import time
import unittest

from pyrad import dup
from pyrad.packet import AccessRequest
from pyrad.packet import AccountingRequest
from pyrad.packet import AcctPacket
from pyrad.packet import AuthPacket
from pyrad.proxy import Proxy
from pyrad.server import RemoteHost
from pyrad.server import Server
from pyrad.server import ServerPacketError
from pyrad.server_async import ServerAsync

LOCALHOST = '127.0.0.1'
SECRET = b'secret'


def free_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((LOCALHOST, 0))
        return sock.getsockname()[1]
    finally:
        sock.close()


def free_ports(count):
    socks = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
             for _ in range(count)]
    try:
        for sock in socks:
            sock.bind((LOCALHOST, 0))
        return [sock.getsockname()[1] for sock in socks]
    finally:
        for sock in socks:
            sock.close()


def auth_request_bytes(identifier=7, authenticator=b'A' * 16):
    """Encode a minimal Access-Request with a fixed id/authenticator."""
    req = AuthPacket(code=AccessRequest, id=identifier, secret=SECRET,
                     authenticator=authenticator)
    return req.RequestPacket()


def acct_request_bytes(secret=SECRET, identifier=9):
    req = AcctPacket(code=AccountingRequest, id=identifier, secret=secret)
    return req.RequestPacket()


class ConcreteAsyncServer(ServerAsync):
    """ServerAsync cannot be instantiated directly."""

    def handle_auth_packet(self, protocol, pkt, addr):
        pass

    def handle_acct_packet(self, protocol, pkt, addr):
        pass

    def handle_coa_packet(self, protocol, pkt, addr):
        pass

    def handle_disconnect_packet(self, protocol, pkt, addr):
        pass


class DupValidationTests(unittest.TestCase):
    def testDefaultsDisableDuplicateHandling(self):
        for server in (Server(), ConcreteAsyncServer(), Proxy()):
            self.assertEqual(server.dup_window, 0)
            self.assertEqual(server.dup_max_entries, 1024)
            self.assertIsNone(server._dup_cache)

    def testParametersAreStoredAndCacheCreated(self):
        server = Server(dup_window=2.5, dup_max_entries=7)
        self.assertEqual(server.dup_window, 2.5)
        self.assertEqual(server.dup_max_entries, 7)
        self.assertIsNotNone(server._dup_cache)
        self.assertEqual(server._dup_cache.window, 2.5)
        self.assertEqual(server._dup_cache.max_entries, 7)

        async_server = ConcreteAsyncServer(dup_window=1, dup_max_entries=3)
        self.assertEqual(async_server.dup_window, 1)
        self.assertEqual(async_server.dup_max_entries, 3)
        self.assertIsNotNone(async_server._dup_cache)

        proxy = Proxy(dup_window=4, dup_max_entries=5)
        self.assertIsInstance(proxy, Server)
        self.assertEqual(proxy.dup_window, 4)
        self.assertIsNotNone(proxy._dup_cache)

    def testZeroFloatAlsoDisables(self):
        self.assertIsNone(Server(dup_window=0.0)._dup_cache)
        self.assertIsNone(ConcreteAsyncServer(dup_window=0.0)._dup_cache)
        self.assertIsNone(Proxy(dup_window=0.0)._dup_cache)

    def testInvalidDupWindow(self):
        bad_values = (-1, -0.01, '1', '0', None, True, False, [1], object())
        for value in bad_values:
            for cls in (Server, ConcreteAsyncServer, Proxy):
                with self.subTest(cls=cls.__name__, value=repr(value)):
                    with self.assertRaises(ValueError):
                        cls(dup_window=value)

    def testInvalidDupMaxEntries(self):
        bad_values = (0, -1, -1024, 1.5, 0.5, '1024', None, True, False)
        for value in bad_values:
            for cls in (Server, ConcreteAsyncServer, Proxy):
                with self.subTest(cls=cls.__name__, value=repr(value)):
                    with self.assertRaises(ValueError):
                        cls(dup_max_entries=value)

    def testOldPositionalOrderStillWorks(self):
        # the new parameters are appended after the existing ones
        server = Server([], 'authport', 'acctport', 'coaport', 'hosts', 'dict')
        self.assertEqual(server.authport, 'authport')
        self.assertEqual(server.acctport, 'acctport')
        self.assertEqual(server.coaport, 'coaport')
        self.assertEqual(server.dict, 'dict')
        self.assertEqual(server.dup_window, 0)


class DupKeyTests(unittest.TestCase):
    def testEqualPacketsHaveSameKey(self):
        pkt = AuthPacket(code=AccessRequest, id=7, secret=SECRET,
                         authenticator=b'A' * 16)
        pkt.source = (LOCALHOST, 12345)
        self.assertEqual(dup.dup_key_from_packet(pkt),
                         (LOCALHOST, 12345, AccessRequest, 7, b'A' * 16))

    def testEveryComponentMatters(self):
        base = (LOCALHOST, 12345, AccessRequest, 7, b'A' * 16)
        self.assertNotEqual(dup.make_dup_key(('127.0.0.2', 12345), *base[2:]),
                            base)
        self.assertNotEqual(dup.make_dup_key((LOCALHOST, 12346), *base[2:]),
                            base)
        self.assertNotEqual(dup.make_dup_key((LOCALHOST, 12345),
                                             AccountingRequest, 7, b'A' * 16),
                            base)
        self.assertNotEqual(dup.make_dup_key((LOCALHOST, 12345),
                                             AccessRequest, 8, b'A' * 16),
                            base)
        self.assertNotEqual(dup.make_dup_key((LOCALHOST, 12345),
                                             AccessRequest, 7, b'B' * 16),
                            base)

    def testIPv6TupleUsesAddressAndPort(self):
        key = dup.make_dup_key(('::1', 5000, 0, 0), AccessRequest, 1,
                               b'C' * 16)
        self.assertEqual(key[:2], ('::1', 5000))


class DuplicateCacheTests(unittest.TestCase):
    def setUp(self):
        self.sent = []

    def sender(self, tag):
        def send(data):
            self.sent.append((tag, data))
        return send

    def key(self, n, port=1000):
        return dup.make_dup_key((LOCALHOST, port + n), AccessRequest, n,
                                bytes([n & 0xFF]) * 16)

    def testNewThenReplayCachedReply(self):
        cache = dup.DuplicateCache(10, 10)
        key = self.key(1)
        self.assertTrue(cache.process(key, 0.0, self.sender('primary')))
        cache.record_reply(key, b'REPLY1', now=0.1)
        self.assertFalse(cache.process(key, 0.2, self.sender('dup')))
        self.assertEqual(self.sent, [('dup', b'REPLY1')])

    def testLatestReplyIsReplayed(self):
        cache = dup.DuplicateCache(10, 10)
        key = self.key(2)
        cache.process(key, 0.0, self.sender('p'))
        cache.record_reply(key, b'FIRST', now=0.1)
        cache.record_reply(key, b'LAST', now=0.2)
        cache.process(key, 0.3, self.sender('dup'))
        self.assertEqual(self.sent[-1], ('dup', b'LAST'))

    def testWindowBoundaryStartsNewRequest(self):
        cache = dup.DuplicateCache(10, 10)
        key = self.key(3)
        cache.process(key, 0.0, self.sender('p'))
        cache.record_reply(key, b'R', now=1.0)
        # just inside the window: replay
        self.assertFalse(cache.process(key, 9.999, self.sender('inside')))
        self.assertEqual(self.sent[-1], ('inside', b'R'))
        # at the boundary the window has elapsed: new request
        self.assertTrue(cache.process(key, 10.0, self.sender('expired')))

    def testOldestEntryEvictedFirst(self):
        cache = dup.DuplicateCache(100, 2)
        ka, kb, kc = self.key(4), self.key(5), self.key(6)
        self.assertTrue(cache.process(ka, 0, self.sender('a')))
        self.assertTrue(cache.process(kb, 1, self.sender('b')))
        self.assertTrue(cache.process(kc, 2, self.sender('c')))
        self.assertEqual(cache.entry_count(), 2)
        # A was the first registered and is gone, so it is a new request
        self.assertTrue(cache.process(ka, 3, self.sender('a2')))
        self.assertEqual(cache.entry_count(), 2)

    def testWaitingDuplicatesCountTowardLimitAndCascadeEviction(self):
        cache = dup.DuplicateCache(100, 2)
        ka, kb = self.key(7), self.key(8)
        cache.process(ka, 0, self.sender('A-primary'))
        cache.process(kb, 0, self.sender('B-primary'))
        waited = []
        # a duplicate of the pending A becomes a waiter: 3 slots > 2,
        # so the oldest entry (A) is discarded together with its waiter
        self.assertFalse(cache.process(ka, 1, waited.append))
        self.assertEqual(cache.slot_count(), 1)
        cache.record_reply(ka, b'LATE', now=2)
        self.assertEqual(waited, [])
        # the same key is now a fresh registration
        self.assertTrue(cache.process(ka, 3, self.sender('A-new')))

    def testWaiterOnNewestEntryFlushedWhenOtherEntryEvicted(self):
        cache = dup.DuplicateCache(100, 3)
        ka, kb, kc = self.key(9), self.key(10), self.key(11)
        for key in (ka, kb, kc):
            cache.process(key, 0, self.sender('p'))
        waited = []
        # queue a waiter for C (newest): overflow evicts A only
        self.assertFalse(cache.process(kc, 1, waited.append))
        self.assertEqual(cache.entry_count(), 2)
        self.assertEqual(cache.slot_count(), 3)
        cache.record_reply(kc, b'CREPLY', now=2)
        self.assertEqual(waited, [b'CREPLY'])

    def testDiscardRemovesEntryAndWaiters(self):
        cache = dup.DuplicateCache(100, 10)
        key = self.key(12)
        cache.process(key, 0, self.sender('p'))
        waited = []
        cache.process(key, 1, waited.append)
        cache.discard(key)
        cache.record_reply(key, b'X', now=2)
        self.assertEqual(waited, [])
        self.assertTrue(cache.process(key, 3, self.sender('retry')))

    def testReplyAfterWindowEndDoesNotFlushWaiters(self):
        cache = dup.DuplicateCache(10, 10)
        key = self.key(13)
        cache.process(key, 0, self.sender('p'))
        waited = []
        cache.process(key, 1, waited.append)
        cache.record_reply(key, b'LATE', now=11)
        self.assertEqual(waited, [])
        self.assertTrue(cache.process(key, 11, self.sender('new')))

    def testRecordReplyForUnknownKeyIsNoop(self):
        cache = dup.DuplicateCache(10, 10)
        cache.record_reply(self.key(99), b'X', now=0)


class BlockingDupServer(Server):
    """Server counting handler calls and optionally failing once."""

    def __init__(self, **kwargs):
        kwargs.setdefault('hosts',
                          {LOCALHOST: RemoteHost(LOCALHOST, SECRET, 'localhost')})
        kwargs.setdefault('acct_enabled', False)
        kwargs.setdefault('coa_enabled', False)
        super().__init__(**kwargs)
        self.calls = []
        self.fail_next = False

    def HandleAuthPacket(self, pkt):
        key = dup.dup_key_from_packet(pkt)
        self.calls.append(key)
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError('intentional handler failure')
        reply = self.CreateReplyPacket(pkt)
        self.SendReplyPacket(pkt.fd, reply)


class BlockingProxy(Proxy):
    def __init__(self, **kwargs):
        kwargs.setdefault('hosts',
                          {LOCALHOST: RemoteHost(LOCALHOST, SECRET, 'localhost')})
        kwargs.setdefault('acct_enabled', False)
        kwargs.setdefault('coa_enabled', False)
        super().__init__(**kwargs)
        self.calls = 0

    def HandleAuthPacket(self, pkt):
        self.calls += 1
        self.SendReplyPacket(pkt.fd, self.CreateReplyPacket(pkt))


@contextlib.contextmanager
def pump_blocking(server):
    """Prepare the server sockets and drive poll/_ProcessInput in a thread.

    Unlike Server.Run this stops on an event and closes the sockets, so the
    test process does not accumulate spinning poll threads.
    """
    server._poll = select.poll()
    server._fdmap = {}
    server._PrepareSockets()
    stop = threading.Event()
    logger = logging.getLogger('pyrad')

    def run():
        while not stop.is_set():
            try:
                events = server._poll.poll(100)
            except Exception:
                return
            for fd, event in events:
                if event != select.POLLIN:
                    logger.error('Unexpected event in test server loop')
                    continue
                try:
                    server._ProcessInput(server._fdmap[fd])
                except ServerPacketError as err:
                    logger.info('Dropping packet: ' + str(err))
                except Exception:
                    logger.exception('Error processing test packet')

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        stop.set()
        thread.join(timeout=2)
        for fd in (server.authfds + server.acctfds + server.coafds):
            fd.close()
        proxy_fd = getattr(server, '_proxyfd', None)
        if proxy_fd is not None:
            proxy_fd.close()


class UdpClient:
    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((LOCALHOST, 0))
        self.sock.settimeout(3)
        self.port = self.sock.getsockname()[1]

    def send(self, data, port):
        self.sock.sendto(data, (LOCALHOST, port))

    def recv(self):
        data, _ = self.sock.recvfrom(4096)
        return data

    def close(self):
        self.sock.close()


class BlockingDupIntegrationTests(unittest.TestCase):
    def testDuplicatesGetIdenticalRepliesAndHandlerRunsOnce(self):
        port = free_port()
        server = BlockingDupServer(addresses=[LOCALHOST], authport=port,
                                  dup_window=5)
        with pump_blocking(server):
            client = UdpClient()
            try:
                data = auth_request_bytes()
                client.send(data, port)
                first = client.recv()
                client.send(data, port)
                second = client.recv()
                client.send(data, port)
                third = client.recv()
                self.assertEqual(first, second)
                self.assertEqual(first, third)
                self.assertEqual(len(server.calls), 1)
            finally:
                client.close()

    def testDifferentIdentifierAuthenticatorOrSourcePortIsNew(self):
        port = free_port()
        server = BlockingDupServer(addresses=[LOCALHOST], authport=port,
                                  dup_window=5)
        with pump_blocking(server):
            client = UdpClient()
            try:
                client.send(auth_request_bytes(identifier=7), port)
                reply_a = client.recv()
                self.assertEqual(reply_a[1], 7)

                client.send(auth_request_bytes(identifier=8), port)
                self.assertEqual(client.recv()[1], 8)

                client.send(auth_request_bytes(identifier=7,
                                               authenticator=b'B' * 16), port)
                reply_b = client.recv()
                self.assertEqual(reply_b[1], 7)
                # the response authenticator is signed with the request
                # authenticator, so changing it changes the reply bytes
                self.assertNotEqual(reply_a[4:20], reply_b[4:20])
                self.assertEqual(len(server.calls), 3)
            finally:
                client.close()

            other = UdpClient()
            try:
                # same request bytes from a different source UDP port
                other.send(auth_request_bytes(identifier=7), port)
                reply = other.recv()
                self.assertEqual(reply[1], 7)
                self.assertEqual(len(server.calls), 4)
            finally:
                other.close()

    def testWindowExpiryReprocessesTheRequest(self):
        port = free_port()
        server = BlockingDupServer(addresses=[LOCALHOST], authport=port,
                                  dup_window=0.25)
        with pump_blocking(server):
            client = UdpClient()
            try:
                data = auth_request_bytes(identifier=21)
                client.send(data, port)
                first = client.recv()
                client.send(data, port)
                self.assertEqual(client.recv(), first)
                self.assertEqual(len(server.calls), 1)
                time.sleep(0.4)
                client.send(data, port)
                self.assertEqual(client.recv()[1], 21)
                self.assertEqual(len(server.calls), 2)
            finally:
                client.close()

    def testHandlerExceptionInvalidatesRegistration(self):
        port = free_port()
        server = BlockingDupServer(addresses=[LOCALHOST], authport=port,
                                  dup_window=30)
        server.fail_next = True
        with pump_blocking(server), self.assertLogs('pyrad', level='ERROR'):
            client = UdpClient()
            client.sock.settimeout(0.8)
            try:
                data = auth_request_bytes(identifier=31)
                client.send(data, port)
                with self.assertRaises(socket.timeout):
                    client.recv()
                # the retransmission is handled again and answered
                client.sock.settimeout(3)
                client.send(data, port)
                reply = client.recv()
                self.assertEqual(reply[1], 31)
                self.assertEqual(len(server.calls), 2)
            finally:
                client.close()

    def testMaxEntriesEvictsOldestRegistration(self):
        port = free_port()
        server = BlockingDupServer(addresses=[LOCALHOST], authport=port,
                                  dup_window=100, dup_max_entries=2)
        with pump_blocking(server):
            client = UdpClient()
            try:
                for identifier, auth_byte in ((101, 1), (102, 2), (103, 3)):
                    client.send(auth_request_bytes(
                        identifier=identifier,
                        authenticator=bytes([auth_byte]) * 16), port)
                    self.assertEqual(client.recv()[1], identifier)
                self.assertEqual(len(server.calls), 3)

                # id 101 was the first registered and was evicted by 103
                client.send(auth_request_bytes(identifier=101,
                                               authenticator=b'\x01' * 16),
                            port)
                self.assertEqual(client.recv()[1], 101)
                self.assertEqual(len(server.calls), 4)

                # id 103 is still cached: its duplicates are replayed
                data_c = auth_request_bytes(identifier=103,
                                            authenticator=b'\x03' * 16)
                client.send(data_c, port)
                first = client.recv()
                client.send(data_c, port)
                self.assertEqual(client.recv(), first)
                self.assertEqual(len(server.calls), 4)
            finally:
                client.close()

    def testDisabledByDefaultRunsHandlerForEveryCopy(self):
        port = free_port()
        server = BlockingDupServer(addresses=[LOCALHOST], authport=port)
        self.assertIsNone(server._dup_cache)
        with pump_blocking(server):
            client = UdpClient()
            try:
                data = auth_request_bytes(identifier=41)
                client.send(data, port)
                self.assertEqual(client.recv()[1], 41)
                client.send(data, port)
                self.assertEqual(client.recv()[1], 41)
                self.assertEqual(len(server.calls), 2)
            finally:
                client.close()

    def testProxyUsesServerDuplicateBehavior(self):
        port = free_port()
        proxy = BlockingProxy(addresses=[LOCALHOST], authport=port,
                             dup_window=5)
        with pump_blocking(proxy):
            client = UdpClient()
            try:
                data = auth_request_bytes(identifier=51)
                client.send(data, port)
                first = client.recv()
                client.send(data, port)
                self.assertEqual(client.recv(), first)
                self.assertEqual(proxy.calls, 1)
            finally:
                client.close()

    def testUnvalidatedPacketsAreNotRegistered(self):
        # unknown client, no catch-all host: the packet is dropped before
        # the handler and nothing is registered
        server = Server(hosts={}, dup_window=10)
        handled = []
        server.HandleAuthPacket = lambda pkt: handled.append(pkt)
        pkt = server.CreateAuthPacket(packet=auth_request_bytes(identifier=61))
        pkt.source = (LOCALHOST, 12345)
        with self.assertRaises(ServerPacketError):
            server._HandleAuthPacket(pkt)
        self.assertEqual(handled, [])
        self.assertEqual(server._dup_cache.entry_count(), 0)

        # invalid Request Authenticator on the accounting port likewise
        server2 = Server(
            hosts={LOCALHOST: RemoteHost(LOCALHOST, SECRET, 'localhost')},
            dup_window=10)
        handled2 = []
        server2.HandleAcctPacket = lambda pkt: handled2.append(pkt)
        pkt2 = server2.CreateAcctPacket(packet=acct_request_bytes(
            secret=b'wrong-secret'))
        pkt2.source = (LOCALHOST, 12346)
        with self.assertRaises(Exception):
            server2._HandleAcctPacket(pkt2)
        self.assertEqual(handled2, [])
        self.assertEqual(server2._dup_cache.entry_count(), 0)


class AsyncDupServer(ServerAsync):
    def __init__(self, *args, defer_reply=False, fail_next=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []
        self.defer_reply = defer_reply
        self.fail_next = fail_next

    def _key(self, pkt, addr):
        return dup.dup_key_from_packet(pkt, source=addr)

    def handle_auth_packet(self, protocol, pkt, addr):
        self.calls.append(self._key(pkt, addr))
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError('intentional async handler failure')
        if self.defer_reply:
            loop = asyncio.get_running_loop()
            loop.create_task(self._delayed_reply(protocol, pkt, addr))
        else:
            protocol.send_response(self.CreateReplyPacket(pkt), addr)

    async def _delayed_reply(self, protocol, pkt, addr):
        await asyncio.sleep(0.3)
        protocol.send_response(self.CreateReplyPacket(pkt), addr)

    def handle_acct_packet(self, protocol, pkt, addr):
        protocol.send_response(self.CreateReplyPacket(pkt), addr)

    def handle_coa_packet(self, protocol, pkt, addr):
        protocol.send_response(self.CreateReplyPacket(pkt), addr)

    def handle_disconnect_packet(self, protocol, pkt, addr):
        reply = self.CreateReplyPacket(pkt)
        protocol.send_response(reply, addr)


class AsyncUdpClient:
    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((LOCALHOST, 0))
        self.sock.setblocking(False)

    async def send(self, loop, data, port):
        await loop.sock_sendto(self.sock, data, (LOCALHOST, port))

    async def recv(self, loop, timeout=3):
        return await asyncio.wait_for(loop.sock_recv(self.sock, 4096),
                                      timeout)

    def close(self):
        self.sock.close()


def run_async(coro):
    return asyncio.run(coro)


class AsyncDupIntegrationTests(unittest.TestCase):
    async def _start_async(self, **kwargs):
        auth_port, acct_port, coa_port = free_ports(3)
        hosts = {LOCALHOST: RemoteHost(LOCALHOST, SECRET, 'localhost')}
        server = AsyncDupServer(auth_port=auth_port, acct_port=acct_port,
                               coa_port=coa_port, hosts=hosts, **kwargs)
        await server.initialize_transports(enable_auth=True,
                                          addresses=[LOCALHOST])
        return server, auth_port

    def testDuplicatesGetIdenticalRepliesAndHandlerRunsOnce(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            server, port = await self._start_async(dup_window=5)
            client = AsyncUdpClient()
            try:
                data = auth_request_bytes()
                await client.send(loop, data, port)
                first = await client.recv(loop)
                await client.send(loop, data, port)
                second = await client.recv(loop)
                await client.send(loop, data, port)
                third = await client.recv(loop)
                self.assertEqual(first, second)
                self.assertEqual(first, third)
                self.assertEqual(len(server.calls), 1)

                data8 = auth_request_bytes(identifier=8)
                await client.send(loop, data8, port)
                reply8 = await client.recv(loop)
                self.assertEqual(reply8[1], 8)
                self.assertEqual(len(server.calls), 2)
            finally:
                client.close()
                await server.deinitialize_transports()

        run_async(scenario())

    def testDeferredReplyFlushesWaitingDuplicatesIdentically(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            server, port = await self._start_async(dup_window=5,
                                                   defer_reply=True)
            client = AsyncUdpClient()
            try:
                data = auth_request_bytes(identifier=71,
                                          authenticator=b'D' * 16)
                await client.send(loop, data, port)
                await asyncio.sleep(0.1)  # primary registered, task pending
                await client.send(loop, data, port)
                await asyncio.sleep(0.05)
                await client.send(loop, data, port)
                replies = [await client.recv(loop) for _ in range(3)]
                self.assertEqual(replies[0], replies[1])
                self.assertEqual(replies[0], replies[2])
                self.assertEqual(len(server.calls), 1)

                # after the reply, a later duplicate is replayed directly
                await client.send(loop, data, port)
                extra = await client.recv(loop)
                self.assertEqual(extra, replies[0])
                self.assertEqual(len(server.calls), 1)
            finally:
                client.close()
                await server.deinitialize_transports()

        run_async(scenario())

    def testWindowExpiryReprocessesTheRequest(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            server, port = await self._start_async(dup_window=0.25)
            client = AsyncUdpClient()
            try:
                data = auth_request_bytes(identifier=81,
                                          authenticator=b'F' * 16)
                await client.send(loop, data, port)
                first = await client.recv(loop)
                await client.send(loop, data, port)
                self.assertEqual(await client.recv(loop), first)
                self.assertEqual(len(server.calls), 1)
                await asyncio.sleep(0.4)
                await client.send(loop, data, port)
                self.assertEqual((await client.recv(loop))[1], 81)
                self.assertEqual(len(server.calls), 2)
            finally:
                client.close()
                await server.deinitialize_transports()

        run_async(scenario())

    def testHandlerExceptionInvalidatesRegistration(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            server, port = await self._start_async(dup_window=30,
                                                   fail_next=True)
            client = AsyncUdpClient()
            try:
                data = auth_request_bytes(identifier=91,
                                         authenticator=b'E' * 16)
                await client.send(loop, data, port)
                with self.assertRaises(asyncio.TimeoutError):
                    await asyncio.wait_for(loop.sock_recv(client.sock, 4096),
                                           timeout=0.8)
                await client.send(loop, data, port)
                reply = await client.recv(loop, timeout=2)
                self.assertEqual(reply[1], 91)
                self.assertEqual(len(server.calls), 2)
            finally:
                client.close()
                await server.deinitialize_transports()

        with self.assertLogs('pyrad', level='ERROR'):
            run_async(scenario())

    def testDisabledByDefaultRunsHandlerForEveryCopy(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            server, port = await self._start_async()
            self.assertIsNone(server._dup_cache)
            client = AsyncUdpClient()
            try:
                data = auth_request_bytes(identifier=95)
                await client.send(loop, data, port)
                self.assertEqual((await client.recv(loop))[1], 95)
                await client.send(loop, data, port)
                self.assertEqual((await client.recv(loop))[1], 95)
                self.assertEqual(len(server.calls), 2)
            finally:
                client.close()
                await server.deinitialize_transports()

        run_async(scenario())

    def testUnknownClientPacketIsNotRegistered(self):
        async def scenario():
            loop = asyncio.get_running_loop()
            auth_port, acct_port, coa_port = free_ports(3)
            server = AsyncDupServer(auth_port=auth_port, acct_port=acct_port,
                                    coa_port=coa_port, hosts={},
                                    dup_window=10)
            await server.initialize_transports(enable_auth=True,
                                              addresses=[LOCALHOST])
            client = AsyncUdpClient()
            try:
                data = auth_request_bytes(identifier=99)
                await client.send(loop, data, auth_port)
                await asyncio.sleep(0.2)
                self.assertEqual(len(server.calls), 0)
                self.assertEqual(server._dup_cache.entry_count(), 0)
            finally:
                client.close()
                await server.deinitialize_transports()

        run_async(scenario())


if __name__ == '__main__':
    unittest.main()
