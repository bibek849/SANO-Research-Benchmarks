"""Small independent check of Study 11's fixed temporal filters on generated input."""
import cmath
import math
from collections import deque


def coefficients(length):
    # Half-lives and oscillation periods count observations in the bank's own clock.
    half, cycles = {
        120: ((3, 12, 36, 72), (6, 12, 24, 48)),
        168: ((12, 84), (3, 4, 6, 12, 42, 84)),
    }[length]
    for lifetime, period in ([(h, None) for h in half] + [(2*p, p) for p in cycles]):
        radius = 2 ** (-1 / lifetime)
        angle = math.tau / period if period else 0
        yield cmath.rect(radius, angle), (1 - radius) / (1 - radius**length)


class Bank:
    """One channel. Remove the oldest contribution exactly as the window advances."""

    def __init__(self, length):
        self.samples = deque([0.0] * length)
        self.params = [(a, b, b*a**length) for a, b in coefficients(length)]
        self.state = [0j] * len(self.params)

    def push(self, x):
        old = self.samples.popleft()
        self.samples.append(x)
        self.state = [a*z + b*x - drop*old
                      for (a, b, drop), z in zip(self.params, self.state)]


def direct(length, history):
    """Reference computation using the latest window, without the update recursion."""
    recent = history[-length:][::-1]
    return [sum(x * b * a**i for i, x in enumerate(recent)) for a, b in coefficients(length)]


def main():
    fine, coarse = Bank(120), Bank(168)
    signal, blocks = [], []
    largest = 0.0
    checks = 0
    for tick in range(1, 24*340 + 1):
        # A step, a daily cycle and a short pulse, on a five-minute grid.
        x = math.cos(math.tau*tick/288) + (tick >= 4260) + 2*(812 <= tick < 816)
        signal.append(x)
        fine.push(x)
        if tick % 24 == 0:
            blocks.append(math.fsum(signal[-24:]) / 24)
            coarse.push(blocks[-1])
        if tick % 24 in (0, 1, 23):
            for bank, length, values in ((fine, 120, signal), (coarse, 168, blocks)):
                error = max(abs(x-y) for x, y in zip(bank.state, direct(length, values)))
                if not math.isfinite(error) or error > 1e-11:
                    raise ValueError(f"Mismatch at tick {tick} for window {length}")
                largest = max(largest, error)
                checks += 1
    print(f"11  {checks} filter comparisons across 8,160 ticks. Maximum error {largest:.3g}")


if __name__ == "__main__":
    main()
