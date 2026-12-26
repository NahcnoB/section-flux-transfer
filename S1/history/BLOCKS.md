# Fixed-update scores in three consecutive windows

`block_stats.npz` contains evaluation statistics only for the 105 main conditions. Each condition contributes a front and a rear patch in three nonoverlapping 300-frame windows (zero-based endpoints 91–390, 391–690 and 691–990, inclusive). The windows reuse the same trajectory. They do not add independent conditions.

Use `i` from `data/design.csv` with `i < 210`. The arrays `b{i}` have shape (3, 2, 2, nc) in window, site, component and corner order. Sites are front then rear, components are u then v, and corner order matches wet-vector selection by `Grid(r).c`. The entries are means of the residual (archived reference minus original prediction). Arrays `N{i}` and `ss{i}` have shape (3, 2), giving reference and residual energies, respectively, including h². For a fixed two-component increment d relative to the original prediction, scored on site j, the three errors in percent are

```python
b = z[f'b{i}'][:, j]
N = z[f'N{i}'][:, j]
ss = z[f'ss{i}'][:, j]
v = d[:, grid.c]
E = 100*np.sqrt((ss + 300*h*h*np.sum(v*(v - 2*b), axis=(1,2)))/N)
```

Use the full 900-frame correction unchanged in every window, including any preliminary adjustment of the baseline. Do not average block percentages to obtain a full-window score. Sum the numerators and denominators separately before normalizing. The archived means determine only the scores of static updates. They are not inputs for selecting the correction.

