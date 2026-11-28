# The Riemann hypothesis, from primes up

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/professor314/riemann-hypothesis-notebook/HEAD?labpath=riemann_hypothesis.ipynb)

Open it on Binder to read it with all the results already rendered, or run the cells yourself.

A Jupyter notebook that builds up the Riemann hypothesis from prime numbers: the sieve, the Ulam
spiral, counting primes, Euler's product, complex numbers, the zeta function painted in color,
rebuilding the primes from zeta's zeros, and the November 2026 AI-assisted proof.

- `riemann_hypothesis.ipynb`: the notebook, saved with all outputs (about 1.3 MB)
- `build_notebook.py`: generates the notebook. Edit this, rerun it, then re-execute
- `requirements.txt`, `runtime.txt`: for Binder

## Rebuild and re-execute

```powershell
$py = "C:\Users\profe\.venvs\navier-stokes\Scripts\python.exe"
& $py build_notebook.py
& "C:\Users\profe\.venvs\navier-stokes\Scripts\jupyter-nbconvert.exe" --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ns --ExecutePreprocessor.timeout=900 riemann_hypothesis.ipynb
```

Uses the same Python environment as the Navier-Stokes notebook (`mpmath` added). Full run takes
about 3 minutes; most of it is `mpmath` finding 500 zeta zeros.

## Status

Draft. Check the section 8 facts again before publishing; the 2026 results were days old.
