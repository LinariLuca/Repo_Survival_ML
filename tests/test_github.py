import json
import socket
import unittest
from unittest import mock

from repo_survival import github


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps({"ok": True}).encode()


class GetTest(unittest.TestCase):
    @mock.patch("repo_survival.github.time.sleep")
    @mock.patch("repo_survival.github.urllib.request.urlopen")
    def test_a_network_timeout_is_retried_instead_of_crashing(self, urlopen, _sleep):
        urlopen.side_effect = [socket.timeout("timed out"), FakeResponse()]
        self.assertEqual(github.get("/x"), {"ok": True})
        self.assertEqual(urlopen.call_count, 2)

    @mock.patch("repo_survival.github.time.sleep")
    @mock.patch("repo_survival.github.urllib.request.urlopen", side_effect=socket.timeout("timed out"))
    def test_it_gives_up_with_a_clear_error_after_the_retries(self, urlopen, _sleep):
        with self.assertRaises(RuntimeError):
            github.get("/x", retries=3)
        self.assertEqual(urlopen.call_count, 3)


if __name__ == "__main__":
    unittest.main()
