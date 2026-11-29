"""Transaction cost models.

nse_delivery follows Zerodha's published equity-delivery charges:
  brokerage 0, STT 0.1% on buy and sell, NSE transaction charge 0.00322%,
  SEBI fee Rs 10 per crore, stamp duty 0.015% on buys, GST 18% on
  (brokerage + transaction + SEBI), DP charge Rs 15.34 per scrip on sells.
STT is charged even on losing trades, which is why turnover matters so much.
"""

NSE_STT = 0.001
NSE_TXN = 0.0000322
NSE_SEBI = 10.0 / 1e7
NSE_STAMP_BUY = 0.00015
NSE_GST = 0.18
NSE_DP_SELL = 15.34


class CostModel:
    def __init__(self, cfg: dict):
        self.model = cfg.get("model", "flat")
        self.fee_rate = float(cfg.get("fee_rate", 0.001))
        self.slippage = float(cfg.get("slippage_bps", 5)) / 1e4

    def fees(self, side: str, value: float) -> float:
        """Fees in account currency for one fill of `value` (qty * price)."""
        if value <= 0:
            return 0.0
        if self.model == "nse_delivery":
            stt = NSE_STT * value
            txn = NSE_TXN * value
            sebi = NSE_SEBI * value
            stamp = NSE_STAMP_BUY * value if side == "buy" else 0.0
            brokerage = 0.0
            gst = NSE_GST * (brokerage + txn + sebi)
            dp = NSE_DP_SELL if side == "sell" else 0.0
            return stt + txn + sebi + stamp + gst + dp
        return self.fee_rate * value

    def est_rate(self, typical_value: float = 20000.0) -> float:
        """Approximate one-way cost as a fraction of trade value, incl. slippage."""
        buy = self.fees("buy", typical_value) / typical_value
        sell = self.fees("sell", typical_value) / typical_value
        return (buy + sell) / 2.0 + self.slippage
