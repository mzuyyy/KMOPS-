"""Forecast whole train+validation epochs against a fresh cloud deadline."""
import math


class EpochSessionBudget:
    def __init__(self, deadline, forecast_seconds, save_margin_seconds=600, factor=1.2):
        self.deadline = float(deadline)
        self.forecast_seconds = float(forecast_seconds)
        self.save_margin_seconds = float(save_margin_seconds)
        self.factor = float(factor)
        if (not all(math.isfinite(x) for x in (self.deadline, self.forecast_seconds,
                self.save_margin_seconds, self.factor)) or self.forecast_seconds <= 0
                or self.save_margin_seconds < 0 or self.factor < 1):
            raise ValueError('Invalid session deadline or epoch forecast')

    def observe(self, duration):
        self.forecast_seconds = max(self.forecast_seconds, float(duration))

    def can_start(self, now):
        return self.deadline - now > self.factor * self.forecast_seconds + self.save_margin_seconds
