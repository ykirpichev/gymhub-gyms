import unittest

from llmclient import SSEParser


class SSETest(unittest.TestCase):
    def test_two_events(self):
        p = SSEParser()
        events = p.feed(b'data: {"token": "Hel"}\n\ndata: {"token": "lo"}\n\n')
        self.assertEqual([e["data"] for e in events], ['{"token": "Hel"}', '{"token": "lo"}'])


if __name__ == "__main__":
    unittest.main()
