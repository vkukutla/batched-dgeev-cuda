# Vector Fitting Explorer

[← README](../../README.md#vector-fitting-explorer)

[`index.html`](index.html) is a single self-contained page. Download it and open it in a browser.

It fits a response `f(s) = d + Σ r / (s − p)`, sampled at 240 log-spaced points `s = jω`, `ω` from 1 to 1000. The response is random on load; the pole table at the bottom edits it.

## One iteration

```mermaid
flowchart TD
    A["trial poles"] --> B["linear least squares:<br/>p(s) ≈ σ(s) f(s)"]
    B --> C["zeros of σ<br/>(Ehrlich–Aberth)"]
    C --> D["mirror unstable zeros<br/>into the left half plane"]
    D --> E["new poles:<br/>least squares for residues and d"]
    E --> A
```

With the trial poles $a_n$,

$$\sigma(s) = \tilde d + \sum_n \frac{\tilde c_n}{s - a_n}, \qquad p(s) = d + \sum_n \frac{c_n}{s - a_n}, \qquad p(s) \approx \sigma(s)\, f(s).$$

The poles of the next iteration are the zeros of $\sigma$.

| Method | What differs |
|---|---|
| Relaxed vector fitting | $\tilde d$ is an unknown, with one extra row that rules out $\sigma = 0$ |
| Original vector fitting | $\tilde d = 1$ |
| Sanathanan–Koerner | the basis stays on the starting poles; each step is reweighted by $1/\lvert\sigma\rvert$ of the previous one |

## Things to know

- The data have no noise, so with enough poles all three methods converge within a few iterations.
- With more poles than the response has, the least-squares problem is rank deficient. A very small regularization towards $\sigma = 1$ keeps the spare poles harmless in the two vector-fitting methods.
- The page has its own JavaScript fitting code. It does not call this library; it shows the same eigenvalue problem the library's [Ehrlich–Aberth path](../algorithms.md) solves in batches.
