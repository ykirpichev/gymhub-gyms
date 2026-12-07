# Pricing policy

Finance wrote this; it is the contract for `shop/pricing.py`. Amounts are whole cents. Apply the steps
in this order, line by line.

1. **Gross.** A line's gross is `qty * unit`.
2. **3 for 2.** On a line marked `multibuy`, every third unit is free: the discount is
   `(qty // 3) * unit`. Other lines get no multibuy discount.
3. **Coupon.** An order may carry one coupon of `coupon_percent` percent (0 to 100). It applies to every
   line *except gift cards* (category `gift_card`), on what is left after step 2. Each line's coupon
   discount is that amount times the percent over 100, **rounded half to even** to a whole cent (2.5 → 2,
   3.5 → 4). Gift cards get no coupon discount.
4. **Net.** A line's net is gross minus its multibuy and coupon discounts.
5. **Tax.** Each line is taxed on its *net*, at its category's rate: `food` 5 %, `books` 0 %,
   `gift_card` 0 %, `standard` 20 %, and any other category 20 %. The line's tax is rounded **half up**
   to a whole cent, per line (never on the order's total).
6. **Goods** is the sum of the lines' net; **tax** the sum of the lines' tax.
7. **Shipping** is free when goods (after every discount, before tax) are at least 50.00; otherwise it is
   4.99. An order with no lines costs nothing: no shipping either.
8. **Total** = goods + tax + shipping.

`examples.json` has worked examples; `python3 loadtest.py` checks them.
