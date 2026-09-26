import unittest

from inventory.stock import OutOfStock, Stock


class TestStock(unittest.TestCase):
    def test_add_and_remove(self):
        s = Stock()
        s.add("A1", 5)
        s.remove("A1", 2)
        self.assertEqual(s.level("A1"), 3)

    def test_remove_too_many(self):
        s = Stock()
        with self.assertRaises(OutOfStock):
            s.remove("A1", 1)
