"""Builds riemann_hypothesis.ipynb from plain Python strings.
Edit this file, run it, then re-execute the notebook (see README)."""
import pathlib
import nbformat as nbf

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# ---------------------------------------------------------------- intro
md(r"""
# The Riemann hypothesis, from primes up

On 20 November 2026, Levent Alpöge, a mathematician at Anthropic, released a proof of the Riemann hypothesis that he found working with Claude. It's written in Lean, a language a computer can check line by line, and within a day two independent groups had checked it. The Riemann hypothesis had been open since 1859. Many mathematicians call it the most important unsolved problem in the field.

This notebook builds up what the hypothesis says, starting from prime numbers. It's lighter than a physics notebook because there's less to simulate, but there are still good pictures: a prime spiral, a function painted in color, and prime numbers rebuilt out of waves.

**You need:** high school algebra and some Python. Complex numbers are explained from scratch.

1. Prime numbers and how they thin out
2. Counting primes: the prime number theorem
3. Euler's bridge from primes to a function
4. Complex numbers, just enough
5. The zeta function and its zeros
6. Rebuilding the primes from the zeros
7. What the hypothesis says, in three equivalent ways
8. The 2026 AI results, with links

All outputs are saved in the notebook, so you can read it without running anything. Running every cell takes about 2 minutes.
""")

code(r"""
import io
import time

import numpy as np
import matplotlib.pyplot as plt
import mpmath
from PIL import Image
from IPython.display import Image as ShowImage

plt.rcParams["figure.dpi"] = 100
mpmath.mp.dps = 20          # 20 digits is plenty for pictures


def gif_from_figs(draw, n_frames, fps=8):
    '''Call draw(k) for each frame k; it should return a matplotlib figure. Returns an inline GIF.'''
    imgs = []
    for k in range(n_frames):
        fig = draw(k)
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    buf = io.BytesIO()
    imgs[0].save(buf, format="GIF", save_all=True, append_images=imgs[1:],
                 duration=int(1000 / fps), loop=0)
    return ShowImage(data=buf.getvalue(), format="gif")
""")

# ---------------------------------------------------------------- 1 primes
md(r"""
## 1. Prime numbers

A **prime** is a whole number bigger than 1 that only divides evenly by 1 and itself: 2, 3, 5, 7, 11, 13, and so on. Every whole number splits into primes in exactly one way ($60 = 2 \times 2 \times 3 \times 5$), which is why people call them the atoms of arithmetic.

The fastest simple way to find all primes up to some limit is the **sieve of Eratosthenes** (about 240 BC): write down every number, then cross out multiples of 2, then multiples of 3, then 5, and so on. Whatever never gets crossed out is prime.
""")

code(r"""
def primes_up_to(n):
    '''Sieve of Eratosthenes. Returns a numpy array of all primes <= n.'''
    is_prime = np.ones(n + 1, dtype=bool)
    is_prime[:2] = False
    for p in range(2, int(n**0.5) + 1):
        if is_prime[p]:
            is_prime[p * p :: p] = False      # start at p*p: smaller multiples were already crossed out
    return np.nonzero(is_prime)[0]


t0 = time.time()
P = primes_up_to(10_000_000)
print(f"{len(P):,} primes below 10 million, found in {time.time() - t0:.2f} s")
print("first 25:", P[:25])
""")

md(r"""
### They look random, but they aren't quite

Write the numbers in a square spiral and color the primes (Stanisław Ulam doodled this in a boring meeting in 1963). Diagonal lines jump out. They come from formulas like $4n^2 + bn + c$ that happen to hit primes more often than you'd expect.
""")

code(r"""
def ulam_spiral(size):
    '''Grid where cell value is the number placed there, spiraling out from the center.'''
    grid = np.zeros((size, size), dtype=np.int64)
    x = y = size // 2
    n, step = 1, 1
    dirs = [(1, 0), (0, -1), (-1, 0), (0, 1)]       # right, up, left, down
    d = 0
    while n <= size * size:
        for _ in range(2):
            dx, dy = dirs[d % 4]
            for _ in range(step):
                if 0 <= x < size and 0 <= y < size:
                    grid[y, x] = n
                n += 1
                x, y = x + dx, y + dy
            d += 1
        step += 1
    return grid


size = 201
spiral = ulam_spiral(size)
is_p = np.isin(spiral, P)
plt.figure(figsize=(8, 8))
plt.imshow(is_p, cmap="magma", interpolation="nearest")
plt.title(f"Ulam spiral: primes up to {size * size:,} shown bright")
plt.axis("off")
plt.show()
""")

md(r"""
### Gaps between primes

Primes get rarer as numbers get bigger, but not smoothly. Below are the gaps between neighboring primes. The average gap grows slowly (like the natural log of the number, as the next section shows), while individual gaps jump around a lot.
""")

code(r"""
gaps = np.diff(P)
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].plot(P[1:200_000], gaps[:199_999], ",", alpha=0.5)
xs = np.linspace(10, P[200_000], 300)
ax[0].plot(xs, np.log(xs), "r", label="log(n)")
ax[0].set_title("gap to the next prime (first 200,000 primes)")
ax[0].legend()
vals, counts = np.unique(gaps, return_counts=True)
ax[1].bar(vals[:40], counts[:40])
ax[1].set_title("how often each gap size appears (below 10 million)")
ax[1].set_xlabel("gap")
plt.show()
print("largest gap below 10 million:", gaps.max(), "after", P[np.argmax(gaps)])
""")

# ---------------------------------------------------------------- 2 counting
md(r"""
## 2. Counting primes

Let $\pi(x)$ be the number of primes up to $x$ (nothing to do with 3.14159). Around 1792, a teenage Gauss looked at tables of primes and guessed that near a number $n$, roughly one number in $\ln n$ is prime. Adding up that density gives the **logarithmic integral**:

$$\pi(x) \approx \operatorname{Li}(x) = \int_2^x \frac{dt}{\ln t}$$

This was proved in 1896 by Hadamard and de la Vallée Poussin and is called the **prime number theorem**. It says the *ratio* $\pi(x)/\operatorname{Li}(x)$ goes to 1. It says nothing about how big the *error* $\pi(x) - \operatorname{Li}(x)$ can get. That's the question the Riemann hypothesis answers.
""")

code(r"""
def Li(x):
    return float(mpmath.li(x) - mpmath.li(2))


xs = np.unique(np.logspace(1, 7, 400).astype(int))
pi_x = np.searchsorted(P, xs, side="right")      # number of primes <= x
li_x = np.array([Li(x) for x in xs])

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
ax[0].step(xs, pi_x, where="post", label="pi(x): actual count")
ax[0].plot(xs, li_x, label="Li(x)")
ax[0].plot(xs, xs / np.log(xs), label="x / ln x (cruder)")
ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].legend(); ax[0].set_title("counting primes")
ax[1].plot(xs, li_x - pi_x, label="Li(x) - pi(x)")
ax[1].plot(xs, np.sqrt(xs) * np.log(xs) / (8 * np.pi), "k--", label="sqrt(x) ln(x) / 8 pi")
ax[1].set_xscale("log")
ax[1].legend(); ax[1].set_title("the error, and the bound the Riemann hypothesis gives")
plt.show()

for x in [10**3, 10**5, 10**7]:
    n = np.searchsorted(P, x, side="right")
    print(f"x = {x:>10,}   pi(x) = {n:>7,}   Li(x) = {Li(x):>11,.1f}   error = {Li(x) - n:>7.1f}")
""")

md(r"""
The error is tiny compared to the count: about 339 out of 664,579 at ten million. The dashed line is the limit the Riemann hypothesis guarantees (Lowell Schoenfeld proved in 1976 that RH implies $|\pi(x) - \operatorname{Li}(x)| < \sqrt{x}\,\ln x/8\pi$ for $x \ge 2657$). Roughly: **RH says the primes are as evenly spread as they possibly could be**, with errors around the square root of $x$, like coin flips.
""")

# ---------------------------------------------------------------- 3 Euler
md(r"""
## 3. Euler's bridge from primes to a function

In 1737 Leonhard Euler found a link between the primes and an ordinary-looking sum. Define

$$\zeta(s) = 1 + \frac{1}{2^s} + \frac{1}{3^s} + \frac{1}{4^s} + \cdots = \sum_{n=1}^{\infty} \frac{1}{n^s}$$

(the Greek letter is zeta). Euler showed this equals a product with one factor per prime:

$$\zeta(s) = \prod_{p \text{ prime}} \frac{1}{1 - p^{-s}} = \frac{1}{1-2^{-s}}\cdot\frac{1}{1-3^{-s}}\cdot\frac{1}{1-5^{-s}}\cdots$$

Why: each factor is a geometric series, $\frac{1}{1-2^{-s}} = 1 + \frac{1}{2^s} + \frac{1}{4^s} + \frac{1}{8^s} + \cdots$. Multiply one term from each factor and you get $1/n^s$ for some $n$, and because every $n$ factors into primes in exactly one way, every $n$ shows up exactly once.

So everything about the primes is hidden inside $\zeta$. Check it numerically at $s = 2$, where Euler also showed the answer is $\pi^2/6$:
""")

code(r"""
s = 2
n_terms = np.arange(1, 100_001)
sum_version = np.cumsum(1.0 / n_terms**s)
prod_version = np.cumprod(1 / (1 - P[:20_000].astype(float) ** -s))

print(f"pi^2 / 6               = {np.pi**2 / 6:.10f}")
print(f"sum, 100,000 terms      = {sum_version[-1]:.10f}")
print(f"product, 20,000 primes  = {prod_version[-1]:.10f}")

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(np.arange(1, 51), sum_version[:50], "o-", label="sum over n = 1..N")
ax.plot(np.arange(1, 51), prod_version[:50], "s-", label="product over the first N primes")
ax.axhline(np.pi**2 / 6, color="k", ls="--", label="pi^2 / 6")
ax.set_xlabel("N"); ax.legend(); ax.set_title("two roads to the same number")
plt.show()
""")

md(r"""
At $s = 1$ the sum is $1 + \tfrac12 + \tfrac13 + \cdots$, which grows forever. Since the product equals the sum, the product over primes must also grow forever, which means there have to be infinitely many primes. That's Euler's proof that primes never run out, in one line.
""")

# ---------------------------------------------------------------- 4 complex
md(r"""
## 4. Complex numbers, just enough

Riemann's big move (1859) was to plug **complex numbers** into $\zeta(s)$. Here's all you need.

A complex number is a point on a plane, $s = \sigma + it$. The horizontal part $\sigma$ (sigma) is the **real part**, the vertical part $t$ is the **imaginary part**, and $i$ is a number with $i^2 = -1$. Adding complex numbers is adding arrows. Multiplying them multiplies their lengths and **adds their angles**.

The key fact is Euler's formula, $e^{i\theta} = \cos\theta + i\sin\theta$: raising $e$ to an imaginary power gives a point on the unit circle at angle $\theta$. That means

$$n^{-s} = n^{-\sigma}\, n^{-it} = \underbrace{n^{-\sigma}}_{\text{length}}\cdot \underbrace{e^{-it\ln n}}_{\text{angle } -t\ln n}$$

So each term of $\zeta(s)$ is an arrow. The real part $\sigma$ sets how fast the arrows shrink, and the imaginary part $t$ sets how fast they spin. $\zeta(s)$ is what you get when you lay all the arrows tip to tail.
""")

code(r"""
def zeta_partial_sums(s, N):
    n = np.arange(1, N + 1)
    return np.concatenate([[0], np.cumsum(n ** (-s))])


fig, ax = plt.subplots(1, 3, figsize=(16, 5))
for a, s in zip(ax, [2 + 3j, 1.2 + 10j, 0.5 + 14.134725j]):
    z = zeta_partial_sums(s, 4000)
    a.plot(z.real, z.imag, lw=0.8)
    a.plot(z.real[:12], z.imag[:12], "o-", ms=3, color="C1")      # first few arrows
    a.plot(0, 0, "k+", ms=12)
    a.set_aspect("equal")
    a.set_title(f"s = {s.real:g} + {s.imag:g}i")
plt.suptitle("adding the arrows 1/n^s tip to tail (orange: first 11 arrows)")
plt.show()
""")

md(r"""
At $s = 2 + 3i$ the arrows shrink fast and the path settles quickly. At $\sigma = 1.2$ it spirals in slowly. At $\sigma = \tfrac12$ the arrows shrink too slowly and the path never settles: the sum itself doesn't converge there. The third panel's $t$ is special (it's the first zero), but the raw sum can't show it. We need a better formula.
""")

# ---------------------------------------------------------------- 5 zeta
md(r"""
## 5. The zeta function and its zeros

### Extending zeta past where the sum works

The sum $\sum 1/n^s$ only works when $\sigma > 1$. There's a trick to go further. Flip every other sign:

$$\eta(s) = 1 - \frac{1}{2^s} + \frac{1}{3^s} - \frac{1}{4^s} + \cdots$$

Alternating signs cancel each other, so this converges for $\sigma > 0$. And a little algebra shows $\eta(s) = (1 - 2^{1-s})\,\zeta(s)$, so we can define

$$\zeta(s) = \frac{\eta(s)}{1 - 2^{1-s}}$$

wherever the sum fails. This is called **analytic continuation**: there's exactly one smooth way to extend the function, and every method that works gives the same answer. Below is a fast way to sum $\eta$ (Peter Borwein's 1991 method, which reweights the terms so 60 of them are enough). We check it against `mpmath`, a library that computes $\zeta$ to as many digits as you like.
""")

code(r"""
from math import factorial


def borwein_weights(n):
    d = np.zeros(n + 1)
    total = 0.0
    for i in range(n + 1):
        total += factorial(n + i - 1) * 4.0**i / (factorial(n - i) * factorial(2 * i))
        d[i] = n * total
    return d


N_BORWEIN = 60
D = borwein_weights(N_BORWEIN)
K = np.arange(N_BORWEIN)
SIGNS = (-1.0) ** K
COEF = SIGNS * (D[K] - D[N_BORWEIN]) / (-D[N_BORWEIN])


def zeta(s):
    '''Riemann zeta for complex numpy arrays s, using eta(s) / (1 - 2^(1-s)).
    Good for about -4 < real part < 10 and |imaginary part| < 60.'''
    s = np.asarray(s, dtype=complex)
    eta = np.tensordot(COEF, (K[:, None] + 1.0) ** (-s.ravel()), axes=1).reshape(s.shape)
    return eta / (1 - 2.0 ** (1 - s))


for s in [2, 0.5 + 14.134725j, -2, 0.3 + 5j, -3.5 + 20j]:
    ours = complex(zeta(np.array(s)))
    ref = complex(mpmath.zeta(s))
    print(f"s = {str(s):>18}   ours = {ours:.8f}   mpmath = {ref:.8f}")
""")

md(r"""
### Painting zeta

A function from complex numbers to complex numbers is hard to draw: two numbers in, two numbers out. The usual trick is **domain coloring**: color each point $s$ by the *angle* of $\zeta(s)$ (red, yellow, green, blue around the circle), and shade it by size. Zeros are the points where every color meets.

- The bright spot at $s = 1$ is the one place $\zeta$ is infinite (the sum $1 + \tfrac12 + \tfrac13 + \cdots$).
- The zeros at $-2$ and $-4$ (and $-6, -8, \ldots$) are the **trivial zeros**. They come from a sine factor and are easy to explain.
- The zeros on the dashed line are the **nontrivial zeros**. They all sit on the line $\sigma = \tfrac12$, the **critical line**.
""")

code(r"""
sig = np.linspace(-4.5, 4.5, 450)
tt = np.linspace(-1, 42, 1400)
S, T = np.meshgrid(sig, tt)
Z = zeta(S + 1j * T)

hue = (np.angle(Z) / (2 * np.pi)) % 1.0
mag = np.log(np.abs(Z) + 1e-12)
light = 0.5 + 0.4 * np.tanh(0.3 * mag)              # big values lighter, small darker
bands = 0.85 + 0.15 * ((mag / 0.7) % 1)             # contour bands of |zeta|
from matplotlib.colors import hsv_to_rgb
hsv = np.stack([hue, np.full_like(hue, 0.85), np.clip(light * bands, 0, 1)], axis=-1)
rgb = hsv_to_rgb(hsv)

plt.figure(figsize=(6, 13))
plt.imshow(rgb, origin="lower", extent=[sig[0], sig[-1], tt[0], tt[-1]], aspect="auto")
plt.axvline(0.5, color="w", ls="--", lw=0.8)
plt.axvline(0, color="w", lw=0.4); plt.axvline(1, color="w", lw=0.4)
plt.xlabel("real part sigma"); plt.ylabel("imaginary part t")
plt.title("zeta(s): color = angle, shading = size")
plt.show()
""")

md(r"""
### Walking up the critical line

Riemann showed all nontrivial zeros lie in the strip $0 < \sigma < 1$ (between the thin white lines), placed symmetrically around $\sigma = \tfrac12$. The hypothesis is that they're all *exactly on* the middle line.

A neat way to watch the zeros: walk up the critical line, $s = \tfrac12 + it$, and trace where $\zeta(s)$ lands. Each time the curve passes through the origin, that's a zero.
""")

code(r"""
t_line = np.linspace(0, 52, 4000)
z_line = zeta(0.5 + 1j * t_line)
zeros_t = [float(mpmath.zetazero(k).imag) for k in range(1, 11)]


def draw(k):
    end = int(len(t_line) * (k + 1) / 60)
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=80)
    ax.plot(z_line.real[:end], z_line.imag[:end], lw=1)
    ax.plot(z_line.real[end - 1], z_line.imag[end - 1], "o", color="C3")
    ax.plot(0, 0, "k+", ms=14, mew=2)
    ax.set_xlim(-2, 4); ax.set_ylim(-3, 3); ax.set_aspect("equal")
    hit = sum(z <= t_line[end - 1] for z in zeros_t)
    ax.set_title(f"t = {t_line[end - 1]:5.1f}   zeros passed: {hit}")
    return fig


gif_from_figs(draw, 60, fps=8)
""")

code(r"""
print("first 10 nontrivial zeros: 1/2 + i t, with t =")
for k, t in enumerate(zeros_t, 1):
    print(f"  {k:2d}: {t:.6f}")
""")

md(r"""
Another standard plot is Hardy's $Z(t)$, a real-valued version of $\zeta(\tfrac12 + it)$ that has the same size and is rotated so it never needs an imaginary part. Every sign change is a zero on the line. Andrew Odlyzko and others have checked more than 10 trillion zeros this way, all on the line.
""")

code(r"""
t_z = np.linspace(0, 80, 3000)
Zt = np.array([float(mpmath.siegelz(t)) for t in t_z])
plt.figure(figsize=(13, 3.5))
plt.plot(t_z, Zt)
plt.axhline(0, color="k", lw=0.5)
plt.title("Hardy's Z(t): each crossing of zero is a zero of zeta on the critical line")
plt.xlabel("t")
plt.show()
""")

# ---------------------------------------------------------------- 6 explicit
md(r"""
## 6. Rebuilding the primes from the zeros

This is the part that made Riemann's paper famous. Instead of counting primes, count prime powers weighted by log, which is smoother to work with. **Chebyshev's function** adds $\ln p$ for every prime power $p^k \le x$:

$$\psi(x) = \sum_{p^k \le x} \ln p$$

The prime number theorem says $\psi(x) \approx x$. Riemann (and von Mangoldt, in 1895) found the *exact* formula:

$$\psi(x) = x \;-\; \sum_{\rho} \frac{x^{\rho}}{\rho} \;-\; \ln 2\pi \;-\; \tfrac12 \ln\!\left(1 - x^{-2}\right)$$

where the sum runs over the nontrivial zeros $\rho = \tfrac12 + i\gamma$. Each zero adds a wave: $x^\rho = x^{1/2} e^{i\gamma\ln x}$ oscillates in $\ln x$ at frequency $\gamma$ with height $\sqrt{x}$. The primes are the smooth guess $x$ plus a sum of waves, one per zero, like a sound built out of notes.

Watch the staircase appear as zeros get added:
""")

code(r"""
def psi_exact(x_vals):
    '''Chebyshev psi(x) computed directly from the primes.'''
    out = np.zeros_like(x_vals, dtype=float)
    for p in P[P <= x_vals.max()]:
        pk = p
        while pk <= x_vals.max():
            out += np.log(p) * (x_vals >= pk)
            pk *= p
    return out


N_ZEROS = 200
gammas = np.array([float(mpmath.zetazero(k).imag) for k in range(1, N_ZEROS + 1)])
xx = np.linspace(2, 50, 3000)
psi_true = psi_exact(xx)


def psi_from_zeros(x, n):
    rho = 0.5 + 1j * gammas[:n]
    waves = (x[:, None] ** rho / rho).real * 2        # each zero comes with its mirror image
    return x - waves.sum(axis=1) - np.log(2 * np.pi) - 0.5 * np.log(1 - x ** -2.0)


counts = [0, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200]


def draw(k):
    n = counts[k]
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=80)
    ax.plot(xx, psi_true, color="k", lw=2, label="psi(x) from the primes")
    ax.plot(xx, psi_from_zeros(xx, n), color="C3", lw=1.2, label=f"x plus waves from {n} zeros")
    for p in P[P <= 50]:
        ax.axvline(p, color="C0", alpha=0.15)
    ax.set_ylim(0, 55); ax.legend(loc="upper left")
    ax.set_title("each zero adds one wave; the jumps land on primes and prime powers")
    return fig


gif_from_figs(draw, len(counts), fps=1.5)
""")

md(r"""
With 200 zeros the red curve jumps at 2, 3, 4, 5, 7, 8, 9, 11, 13... The zeros "know" where every prime is.

Now the role of the critical line is clear. Each wave has height $x^{\sigma}$, where $\sigma$ is the real part of its zero. If every zero has $\sigma = \tfrac12$, no wave is taller than $\sqrt{x}$, and the error $\psi(x) - x$ stays around $\sqrt{x}$ (times some logs). If even one zero sat at $\sigma = 0.8$, its wave would grow like $x^{0.8}$ and eventually swamp everything: the primes would have a lopsided pattern, and nobody has ever seen one.
""")

code(r"""
xb = np.unique(np.logspace(1, 6.5, 600).astype(int)).astype(float)
psi_big = np.zeros_like(xb)
logs = np.zeros(int(xb.max()) + 1)               # log p at every prime power, 0 elsewhere
for p in P[P <= xb.max()]:
    pk = p
    while pk <= xb.max():
        logs[pk] = np.log(p)
        pk *= p
csum = np.cumsum(logs)
psi_big = csum[xb.astype(int)]

# divide everything by sqrt(x) so the square-root size becomes a flat line
plt.figure(figsize=(10, 4.5))
plt.plot(xb, (psi_big - xb) / np.sqrt(xb), lw=0.8, label="(psi(x) - x) / sqrt(x)")
bound = np.log(xb) ** 2 / (8 * np.pi)
plt.plot(xb, bound, "k--", label="RH bound: (ln x)^2 / 8 pi")
plt.plot(xb, -bound, "k--")
plt.plot(xb, 0.3 * xb**0.3, "C3:", label="growth one zero at sigma = 0.8 would cause: x^0.3")
plt.xscale("log"); plt.ylim(-12, 12); plt.legend(loc="upper left")
plt.title("the error, measured in units of sqrt(x), stays small")
plt.show()
""")

# ---------------------------------------------------------------- 7 statements
md(r"""
## 7. What the hypothesis says

Three statements, all equivalent (if one is true, they all are):

| Version | Statement |
|---|---|
| **Zeros** | Every nontrivial zero of $\zeta(s)$ has real part exactly $\tfrac12$ |
| **Prime counting** | $\pi(x) = \operatorname{Li}(x) + O(\sqrt{x}\,\ln x)$: the prime count's error is about the square root of $x$ |
| **Chebyshev** | $\psi(x) = x + O(\sqrt{x}\,\ln^2 x)$ |

($O(\cdot)$ means "at most a constant times this, for large $x$.")

### A bonus picture: the zeros repel each other

The gaps between zeros aren't random. In 1972 Hugh Montgomery found that zeros avoid being close together, and at tea at the Institute for Advanced Study, Freeman Dyson pointed out that the formula matched the energy levels of heavy atomic nuclei, as described by random matrix theory (the "GUE" distribution). Odlyzko later confirmed it with millions of zeros. Here it is with 500 zeros (this cell takes 1 to 2 minutes, because `mpmath` finds each zero to high precision):
""")

code(r"""
t0 = time.time()
g = np.array([float(mpmath.zetazero(k).imag) for k in range(1, 501)])
print(f"500 zeros in {time.time() - t0:.0f} s; the 500th is at t = {g[-1]:.3f}")

# rescale so the average gap is 1 (zeros get denser higher up: density ~ ln(t / 2 pi) / 2 pi)
spacings = np.diff(g) * np.log(g[:-1] / (2 * np.pi)) / (2 * np.pi)
sv = np.linspace(0, 3.5, 300)
gue = (32 / np.pi**2) * sv**2 * np.exp(-4 * sv**2 / np.pi)     # Wigner surmise for GUE
poisson = np.exp(-sv)                                            # what random points would give

plt.figure(figsize=(9, 4.5))
plt.hist(spacings, bins=40, density=True, alpha=0.6, label="spacings of zeta zeros")
plt.plot(sv, gue, "C3", lw=2, label="random matrix prediction (GUE)")
plt.plot(sv, poisson, "k--", label="if zeros were random points")
plt.xlabel("gap between neighboring zeros (average = 1)")
plt.legend(); plt.title("zeros avoid each other, like energy levels in a nucleus")
plt.show()
""")

md(r"""
Random points would often be very close together (the dashed curve is highest at 0). Zeta zeros almost never are. This is one of the strongest hints that there's deep structure behind the zeros.
""")

# ---------------------------------------------------------------- 8 AI
md(r"""
## 8. The 2026 results

| When | Who | What |
|---|---|---|
| 1859 | Bernhard Riemann | States the hypothesis in an 8-page paper, almost as an aside |
| 1896 | Hadamard, de la Vallée Poussin | Prime number theorem: no zeros on the edge $\sigma = 1$ |
| 1940s | André Weil | Proves an analogue of RH for curves over finite fields (number systems with finitely many elements) |
| 1974 | Pierre Deligne | Proves the Weil conjectures, the general finite-field version |
| 2000 | Clay Institute | Makes RH a $1 million Millennium Prize Problem ([official statement by Enrico Bombieri](https://www.claymath.org/wp-content/uploads/2022/05/riemann.pdf)) |
| 2024 | Larry Guth, James Maynard | Best "zero-density" bound in 80 years: fewer zeros can sit off the line |
| 6 Oct 2026 | OpenAI | Among 377 AI-generated papers, a proof of a **quasi-Riemann hypothesis**: all zeros lie in a strip narrower than $0 < \sigma < 1$ (1/8 to 7/8 in a Lean-checked version, 1/12 to 11/12 in a shorter one) |
| 20 Nov 2026 | Levent Alpöge, with Claude | Full RH, plus the generalized RH for Dirichlet L-functions, released as a Lean proof of about 17 million lines |
| 20 Nov 2026 | Alessandro Masullo (Stanford) | A separate, fully human proof of the generalized RH, posted as a draft after 12 years of work. Not yet checked |
| 21 Nov 2026 | Lean FRO and Mathlib Initiative | Announce "full confidence" that Alpöge's Lean proof is correct, after independent compiling and checking (Andrew Sutherland at MIT, Michael Rubinstein at Waterloo, and others) |
| 25 Nov 2026 | Luke Sernau (Anthropic) | Cuts the Lean proof to 300,000 lines (readable) or 76,000 (compact) |

### Why a Lean proof is different

A Lean proof is a program. If it compiles, every logical step has been checked by a small, trusted checker, starting from axioms. The questions left are "did they state the theorem correctly?" and "is the checker right?", which are much easier than "is this 300-page argument right?". The Lean community checked that the proof uses the already-vetted definition of RH in Mathlib instead of a home-made one, and ran it through several independent checkers.

What's missing is understanding. As of late November 2026 there's no complete human-written account. Early readers say it uses huge amounts of modern number theory (the Langlands program, arithmetic geometry), and one core idea is to bring methods from the finite-field proofs (Weil, Deligne, and Stepanov's simpler argument) over to the ordinary integers. Mathematicians including Andrew Granville have criticized how hard the released write-up is to read.

### The connection to this notebook

The written summaries of the proof describe its strategy, specialized to $\zeta$, in terms of exactly the function from section 6. It bounds a smoothed version of the error $\psi(x) - x$ by about $x^{1/2 + \epsilon}$, but only on some long stretches of $x$ rather than everywhere, then uses classical results of Landau and Turán to show that's already enough to push every zero onto the line. The square-root envelope in the last plot of section 6 is the thing being proved.

### Links

**About the 2026 proofs**

- Michael Rubinstein (Waterloo): [Alpöge/Claude proof of the Generalized Riemann Hypothesis](https://math.uwaterloo.ca/~mrubinst/alpoge_claude_grh), with expository papers, including [the argument specialized to zeta](https://www.math.uwaterloo.ca/~mrubinst/alpoge_claude_grh/zeta-paper.pdf)
- Andrew Sutherland (MIT): [verification files](https://math.mit.edu/~drew/grh/)
- Lean code: [Luke Sernau's shortened proof](https://github.com/lsernau/grh-lean) and the [Lean community repository](https://github.com/leanprover-community/riemann-hypothesis)
- Scientific American: [The AI Riemann hypothesis proof is true, independent mathematicians confirm](https://www.scientificamerican.com/article/the-ai-riemann-hypothesis-proof-is-almost-certainly-true-independent-mathematicians-attest/)
- Nature: [Mathematicians astounded by AI and human-written proofs of iconic Riemann hypothesis](https://www.nature.com/articles/d41586-026-03812-7)
- TechCrunch: [AI claimed a solution to the 167-year-old Riemann hypothesis, and a human did, too](https://techcrunch.com/2026/11/20/ai-claimed-a-solution-to-the-167-year-old-riemann-hypothesis-and-a-human-did-too/)
- Quanta Magazine: [AI Proved the Quasi-Riemann Hypothesis. What Happens Now?](https://www.quantamagazine.org/ai-proved-the-quasi-riemann-hypothesis-what-happens-now-20261019/)
- Wikipedia: [Alpöge's proof of the Riemann hypothesis](https://en.wikipedia.org/wiki/Alp%C3%B6ge%27s_proof_of_the_Riemann_hypothesis)
- [Terence Tao's blog](https://terrytao.wordpress.com/), which covered the Navier-Stokes and RH results together on 20 November

**For the background**

- 3Blue1Brown: [Visualizing the Riemann zeta function and analytic continuation](https://www.youtube.com/watch?v=sD0NjbwqlYw) (video, the best intro to the domain-coloring picture)
- Clay Mathematics Institute: [the Riemann hypothesis](https://www.claymath.org/millennium/riemann-hypothesis)
- Barry Mazur and William Stein, *Prime Numbers and the Riemann Hypothesis* (Cambridge, 2016): a short book built around the same pictures as this notebook
""")

md(r"""
## Things to try

1. **Section 1:** color the Ulam spiral by `n % 6` and see which colors the primes land on (all primes above 3 are 1 or 5 more than a multiple of 6).
2. **Section 2:** find the first $x$ where $x/\ln x$ is off by more than 10%. Then do the same for $\operatorname{Li}(x)$.
3. **Section 3:** try the product at $s = 1$ with more and more primes. How slowly does it grow?
4. **Section 5:** make the domain coloring plot for $\eta(s)$ instead of $\zeta(s)$. Where do the extra zeros come from?
5. **Section 6:** push `xx` out to 200 and see how many zeros you need for a clean staircase.
6. **Section 6:** replace `0.5` with `0.6` in `psi_from_zeros` (pretend the zeros are off the line). What happens to the fit?
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
out = pathlib.Path(__file__).with_name("riemann_hypothesis.ipynb")
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
