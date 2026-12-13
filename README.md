# bayesian optimization, demo edition

a Gaussian process and Expected Improvement find the best material in a few tries. still no beakers.

testing a new material is slow and expensive, so instead of trying random stuff, let a model pick the next experiment.

## what it does

- makes up a bumpy "material property" function (the thing we want to max out, and we pretend we don't know it)
- fits a Gaussian process to a few noisy samples (it gives a guess *and* how unsure it is)
- uses Expected Improvement or UCB to choose the next sample
- plots the real function, the guess, the uncertainty, the samples, and the best value so far

the idea in one line: go where it looks good, but sometimes go where you have no idea, because that's where surprises live.

- **Expected Improvement** (default): likes points that will probably beat the best so far
- **UCB**: `mean + kappa * std`, a knob between "play safe" and "explore"

## files

```
main.py         # runs it + plots
gp_model.py     # scikit-learn GP wrapper
acquisition.py  # EI + UCB
optimizer.py    # the loop: fit, pick, sample, repeat
utils.py        # helpers
```

## run

```bash
pip install numpy matplotlib scikit-learn
python main.py
```

play with it:
```bash
python main.py --acq ei --iters 25
python main.py --acq ucb --iters 25
python main.py --noise-std 0.10
python main.py --save outputs/bo
```

you should see it zoom in on the best peak fast, and still wander off sometimes to check.

## not perfect

- 1D, so the plots look nice. real materials have way more knobs
- it checks every point on a grid to pick the next one. fine in 1D, terrible in 10D
- the fake function is much nicer than a real lab

## maybe later

- more dimensions with a smarter search
- constraints (some materials are just not allowed)
- real data
- more than one goal (strong *and* light *and* cheap, pick two)
