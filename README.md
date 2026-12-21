# Robust statistics methods for outlier detection

This collection contains 338 Python function modules and the ProgressBar class adapted from [FSDA](https://github.com/UniprJRC/FSDA). The methods cover robust estimation, regression, multivariate analysis, clustering, and statistical and general utilities.

## Where to start

- [FSR](FSR.py) uses forward search to detect regression outliers.
- [FSM](FSM.py) searches for outliers in multivariate data.
- [LXS](LXS.py) fits robust regression models with least trimmed or least median squares.
- [tclust](tclust.py) fits clusters while trimming atypical observations.

## Running the code

This is a source collection. Many modules use relative imports from the full fsda_python package, including shared helpers such as _common.py and _forward.py. Those helpers, package initialization files and examples are excluded here. Use the complete package with NumPy and SciPy to run methods that depend on them.

Some options are still under development. See each function's docstring for supported inputs and outputs.

