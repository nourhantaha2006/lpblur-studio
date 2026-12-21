# LPBlur Studio

A local graphical interface around the enhancement pipeline in this project:
`src/methods.py`, `src/metrics.py` and the tuned `results/params.json`, run on
blurred license plates from the LPBlur dataset.

Everything is offline. Nothing is uploaded, no account is needed, and the only
requirements are the ones the project already uses: `numpy`, `scipy`, `pillow`.

## Run it

From this folder:

```
python3 app.py
```

It prints a local address and opens it in your browser. Press Ctrl+C to stop.

If you also want to browse your own copy of the dataset instead of only the
bundled demo pairs:

```
LPBLUR_ROOT=/path/to/LPBlur python3 app.py
```

(WSL: use the Linux path, e.g. `/mnt/c/Users/you/Downloads/LPBlur`.)

## Live version

https://lpblur-studio.onrender.com

A public copy that runs on a server, so a link is all anyone needs. It is
hosted free on Render: the instance sleeps after 15 minutes with no visitors
and takes about a minute to wake on the next visit (the browser shows a
loading page in the meantime). Plates you upload there live in memory only and
are lost when the instance restarts; the twelve bundled demo pairs are always
there.

## Run it in Colab

The same app runs on a hosted Colab runtime, with the notebook
`LPBlur_Studio_Colab.ipynb` in this folder. The notebook starts the app, opens a
public tunnel to it (a cloudflared quick tunnel) and prints the link to open.
Colab's own port proxy is kept only as a last resort: it answered HTTP ERROR 500
even with the app listening on every interface. Three things matter there:

* The app listens on every interface, because the tunnel reaches it from outside
  the machine. Set `LPBLUR_HOST=0.0.0.0` for that; the notebook does it for you.
  Left unset, the app binds `127.0.0.1` exactly as before, so nothing off your
  machine can reach it.
* Ports are picked by `LPBLUR_PORT` (default 8770), same as locally.
* The tunnel link is random and only lives while the Colab session runs.

## What is on screen

* **Viewer** — the blurred plate and the result, wipe slider in the middle.
  `Δ added` shows the difference image (result − input, ×3, mid-grey = no
  change), `Reference` shows the sharp ground-truth plate.
* **Operators** — all fourteen operators from `methods.build_methods()` with
  their tuned parameters. Click one to run it. `Run all 14` sweeps the whole
  set and opens the comparison wall. Thirteen of the fourteen carry test-split
  numbers; Richardson-Lucy with the adaptive PSF runs live but has no row in the
  project's results table, and the list says so instead of showing a number.
* **Pipeline trace** — the intermediate stages of the selected operator, in
  order, as they are produced.
* **Metrics** — PSNR, SSIM, MSE and edge energy for this plate, computed with
  `metrics.py` against the sharp reference. Runtime is the real wall-clock time.
* **ΔPSNR ladder** — the committed 600-pair test-split numbers from
  `results/summary.csv`, so the per-plate reading can be compared with the
  project's own results table.
* **Numbers** (button, or `N`, or `/#numbers`) — the full results table for the
  600-pair test split: PSNR, SSIM, MSE, edge energy, ΔPSNR, per-image win count
  and runtime for every operator, plus the tuned parameters the pipeline is
  actually running. Nothing on that panel is computed here; it is the project's
  `results/summary.csv` and `results/params.json` rendered.

Keyboard: `↑`/`↓` switch operator, `R` random plate, `G` full sweep, `Esc`
closes the sweep.

## Where the numbers come from

Two different things are shown and they are labelled separately:

* Live numbers (badges, metric cards, trace) are computed for the plate that is
  loaded, by `metrics.py`.
* The ladder and the Numbers table are the means over the 600 test pairs, read
  from `results/summary.csv` — the same table as the report. The test size is
  taken from the operator rows of that table (n = 600 each), not from its
  `blur (input)` row, whose n is doubled by a merge artifact in the upstream
  file while its means stay correct.

If a plate is loaded without a sharp reference (`Load plate`), full-reference
metrics are hidden rather than guessed; only edge energy and Laplacian variance
are shown.

## Provenance of the code

`pipeline/methods.py` and `pipeline/metrics.py` are byte-identical copies of
`src/methods.py` and `src/metrics.py` in the repository (verify with
`sha256sum`). `pipeline/params.json` is `results/params.json`, written by
`src/tune.py`. `app.py` adds only the interface: it calls those functions, it
does not add operators, parameters or metrics.

The trace frames are produced by the same functions: Richardson-Lucy at 1, 5 and
15 iterations before the final 30, the candidate blur lengths of the adaptive
PSF search, the first stage of each combined operator, and the low-pass /
high-pass pair of unsharp masking. Where an operator has no intermediate stage,
the trace shows input → result → difference.

## Demo pairs

`demo/` holds twelve plate pairs cropped from the project's own figures
(`results/figures/example_01..12.png`), which are the twelve visual comparisons
the project already produced, so the demo plates are real LPBlur images. The
dataset itself is not in the repository (it is a 10k-image download), which is
why the demo set exists; point `LPBLUR_ROOT` at the real folder to use any of
the 10,408 pairs.
