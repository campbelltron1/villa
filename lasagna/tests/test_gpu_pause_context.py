import unittest
from unittest import mock

import gpu_pause


class GpuPauseContextTests(unittest.TestCase):
    def setUp(self):
        # Exercise the protocol without opening sockets or touching the owner stack.
        self.enterContext(mock.patch.object(gpu_pause, "fcntl", mock.sentinel.fcntl))
        self.find = self.enterContext(mock.patch.object(gpu_pause, "_find_owner_socket", return_value="owner"))
        self.client = self.enterContext(mock.patch.object(gpu_pause, "gpu_pause_client", return_value="ok"))
        self.server = self.enterContext(mock.patch.object(gpu_pause, "GpuPauseServer"))
        self.ctx = gpu_pause.gpu_pause_context(timeout=5)

    def test_resumes_previous_owner_if_server_fails_to_start(self):
        error = OSError("bind failed")
        self.server.side_effect = error
        with self.assertRaises(OSError) as caught:
            with self.ctx:
                self.fail("unexpected entry")
        self.assertIs(caught.exception, error)
        self.assertEqual(self.client.call_args_list, [
            mock.call("pause", "owner", 5), mock.call("resume", "owner", 5),
        ])

    def test_resumes_previous_owner_if_server_close_is_interrupted(self):
        error = KeyboardInterrupt()
        self.server.return_value.close.side_effect = error
        with self.assertRaises(KeyboardInterrupt) as caught:
            with self.ctx:
                pass
        self.assertIs(caught.exception, error)
        self.assertEqual(self.client.call_args_list, [
            mock.call("pause", "owner", 5), mock.call("resume", "owner", 5),
        ])

    def test_reuse_resumes_only_the_owner_paused_by_this_entry(self):
        self.find.side_effect = ["owner", "other", None]
        self.client.side_effect = ["ok", "ok", "already_paused"]
        for _ in range(3):
            with self.ctx:
                pass
        self.assertEqual(self.client.call_args_list, [
            mock.call("pause", "owner", 5), mock.call("resume", "owner", 5),
            mock.call("pause", "other", 5),
        ])
