"""Сравнение методов для ridge-регрессии. Запуск: python experiment.py."""
from fractions import Fraction
from math import hypot, sqrt
from random import Random
from statistics import mean, median
from time import perf_counter
import json

A, B, SIGMA, LAMBDA = 2.0, -0.75, 0.5, 0.03
METHODS = ("SGD", "Momentum", "Mini-batch", "AdaGrad", "Average")
EPOCHS, TOL = 50, 0.0001


def generate(n, seed):
    rng = Random(seed)
    data = []
    for _ in range(n):
        x = rng.uniform(-2, 2)
        data.append((x, A * x + B + rng.gauss(0, SIGMA)))
    return data


def mse(data, w, c):
    return sum((w*x + c - y)**2 for x, y in data) / len(data)


def loss(data, w, c):
    return (mse(data, w, c) + LAMBDA*w*w) / 2


def gradient(batch, w, c):
    gw = gc = 0.0
    for x, y in batch:
        residual = w*x + c - y
        gw += residual*x
        gc += residual
    return gw/len(batch) + LAMBDA*w, gc/len(batch)


def optimum(data):
    mx = mean(x for x, y in data)
    my = mean(y for x, y in data)
    var = mean((x-mx)**2 for x, y in data)
    cov = mean((x-mx)*(y-my) for x, y in data)
    w = cov / (var + LAMBDA)
    return w, my - w*mx


class Optimizer:
    def __init__(self, method):
        self.method = method
        self.w = self.c = 0.0
        self.sw = self.sc = 0.0
        self.aw = self.ac = 0.0
        self.steps = 0

    def step(self, batch, eta):
        gw, gc = gradient(batch, self.w, self.c)
        dw, dc = gw, gc
        if self.method == "Momentum":
            self.sw = 0.9*self.sw + gw
            self.sc = 0.9*self.sc + gc
            dw, dc = 0.1*self.sw, 0.1*self.sc
        elif self.method == "AdaGrad":
            self.sw += gw*gw
            self.sc += gc*gc
            dw = gw / (sqrt(self.sw) + 1e-8)
            dc = gc / (sqrt(self.sc) + 1e-8)
        self.w -= eta*dw
        self.c -= eta*dc
        self.steps += 1
        if self.method == "Average":
            self.aw += (self.w-self.aw)/self.steps
            self.ac += (self.c-self.ac)/self.steps
        return gw, gc

    def estimate(self):
        if self.method == "Average":
            return self.aw, self.ac
        return self.w, self.c


def verify(method):
    # Рациональные числа дают независимый точный эталон.
    batch = [(2, 3)] if method != "Mini-batch" else [(2, 3), (-1, 1)]
    w, c = Fraction(1, 2), Fraction(-1, 4)
    mx = mean(Fraction(x) for x, y in batch)
    my = mean(Fraction(y) for x, y in batch)
    xx = mean(Fraction(x*x) for x, y in batch)
    xy = mean(Fraction(x*y) for x, y in batch)
    exact = ((xx + Fraction(str(LAMBDA)))*w + mx*c - xy,
             mx*w + c - my)
    opt = Optimizer(method)
    opt.w, opt.c = float(w), float(c)
    opt.sw, opt.sc = 0.2, 0.1
    got = opt.step(batch, 0.05)
    if method == "Momentum":
        for old, new, g, v in zip((w, c), (opt.w, opt.c), exact, (.2, .1)):
            assert abs(float(old)-.005*(.9*v+float(g))-new) < 1e-12
    h = 1e-5
    w, c = float(w), float(c)
    num = ((loss(batch,w+h,c)-loss(batch,w-h,c))/(2*h),
           (loss(batch,w,c+h)-loss(batch,w,c-h))/(2*h))
    assert max(abs(a-b) for a,b in zip(got,exact)) < 1e-12
    assert max(abs(a-b) for a,b in zip(got,num)) < 1e-8
    return dict(code=got, numeric=num, exact=list(map(str,exact)))


def train(method, epochs, optimum_loss, train_data):
    opt = Optimizer(method)
    batch_size = 16 if method == "Mini-batch" else 1
    first = None
    elapsed = 0.0
    for epoch, samples in enumerate(epochs, 1):
        eta = 0.3 if method == "AdaGrad" else 0.06/(1+0.12*(epoch-1))
        start = perf_counter()
        for i in range(0, len(samples), batch_size):
            opt.step(samples[i:i+batch_size], eta)
        elapsed += perf_counter()-start
        if first is None:
            gap = loss(train_data, *opt.estimate()) - optimum_loss
            if gap <= TOL:
                first = (epoch, opt.steps)
    return opt.estimate(), opt.steps, first, 1000*elapsed


def experiment():
    train_data, test = generate(512, 1729), generate(2048, 1730)
    ref = optimum(train_data)
    best = loss(train_data, *ref)
    epochs = []
    rng = Random(1731)
    for _ in range(EPOCHS):
        samples = train_data.copy()
        rng.shuffle(samples)
        epochs.append(samples)
    report = {}
    timings = {m: [] for m in METHODS}
    for repeat in range(6):
        order = METHODS[repeat % len(METHODS):] + METHODS[:repeat % len(METHODS)]
        for m in order:
            (w, c), steps, first, ms = train(m, epochs, best, train_data)
            if repeat:
                timings[m].append(ms)
            report[m] = dict(w=w, c=c, steps=steps, first=first,
                             gap=loss(train_data,w,c)-best,
                             train=mse(train_data,w,c), test=mse(test,w,c),
                             distance=hypot(w-A,c-B))
    for m in METHODS:
        report[m]["ms"] = median(timings[m])
    return dict(reference=ref, best=best, oracle=mse(test,A,B),
                baseline=mse(test,0,mean(y for x,y in train_data)),
                reference_test=mse(test,*ref), results=report,
                verification={m:verify(m) for m in METHODS})


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))

