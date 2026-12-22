# Batik Kawung from a Single Petal (IF2123 paper code)

Requirements: Python 3, NumPy, SciPy, Matplotlib.

Folder layout expected by the scripts: put the .py files in a `code/` folder next to `figures/`, then run from inside `code/`:

    python3 experiments.py     # writes ../results.json (Tables I-II, E1-E6)
    python3 make_figures.py    # writes ../figures/fig1..fig7

- ga2d.py: multivector class of G(2,0), geometric product, rotation v e^{I theta}, rotor sandwich, reflection u v u^{-1}, signed area
- kawung.py: seed arc, petal by two reflections, flower by four rotations, lattice field, D4 generator
- experiments.py: experiments E1-E6 (seed 2123)
- make_figures.py / render.py: figures used in the paper
