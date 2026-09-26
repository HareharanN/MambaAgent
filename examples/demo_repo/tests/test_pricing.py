import unittest
from decimal import Decimal

from inventory.pricing import add_tax, apply_discount


class TestPricing(unittest.TestCase):
    def test_percentage_discount(self):
        self.assertEqual(apply_discount(200, 25), Decimal("150.00"))

    def test_zero_discount_keeps_price(self):
        self.assertEqual(apply_discount("99.99", 0), Decimal("99.99"))

    def test_invalid_percent(self):
        with self.assertRaises(ValueError):
            apply_discount(10, 150)

    def test_tax(self):
        self.assertEqual(add_tax(100, "0.18"), Decimal("118.00"))
