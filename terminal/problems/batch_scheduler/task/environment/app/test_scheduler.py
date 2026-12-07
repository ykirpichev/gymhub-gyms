import unittest

from serving import Scheduler


class SchedulerTest(unittest.TestCase):
    def test_one_request(self):
        s = Scheduler(total_blocks=8, block_size=4, max_batch_tokens=32, max_running=4)
        s.add("a", 5, 2)
        self.assertEqual(s.step(), {"decode": [], "prefill": ["a"], "preempted": [], "finished": []})
        self.assertEqual(s.step(), {"decode": ["a"], "prefill": [], "preempted": [], "finished": ["a"]})

    def test_first_come_first_served(self):
        s = Scheduler(total_blocks=64, block_size=4, max_batch_tokens=16, max_running=4)
        s.add("long", 12, 1)
        s.add("short", 2, 1)
        s.step()  # both fit: long first
        s.add("long2", 15, 1)
        s.add("short2", 2, 1)
        plan = s.step()
        self.assertEqual(plan["prefill"], ["long2"])  # short2 waits its turn


if __name__ == "__main__":
    unittest.main()
