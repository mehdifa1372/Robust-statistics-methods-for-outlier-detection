"""Format a two-dimensional array or table for readable console output."""

import numpy as np


def tabledisp(data, *, decimals=4, row_labels=None, column_labels=None):
    """Print and return an aligned text representation of tabular data.

    Numeric values are shown with ``decimals`` digits after the decimal point.
    DataFrame-like objects retain their column names and row index by default.
    Labels may be supplied explicitly for array inputs.
    """
    if not isinstance(decimals, (int, np.integer)) or isinstance(decimals, bool) or decimals < 0:
        raise ValueError("decimals must be a nonnegative integer")

    inferred_rows = None
    inferred_columns = None
    if hasattr(data, "to_numpy") and hasattr(data, "columns"):
        values = data.to_numpy(dtype=object)
        inferred_columns = [str(value) for value in data.columns]
        inferred_rows = [str(value) for value in getattr(data, "index", range(len(values)))]
    else:
        values = np.asarray(data, dtype=object)
    if values.ndim != 2:
        raise ValueError("data must be two-dimensional")
    nrows, ncols = values.shape
    if nrows == 0 or ncols == 0:
        raise ValueError("data must have at least one row and one column")

    rows = inferred_rows if row_labels is None else [str(value) for value in row_labels]
    columns = inferred_columns if column_labels is None else [str(value) for value in column_labels]
    if rows is not None and len(rows) != nrows:
        raise ValueError("row_labels must have one value per row")
    if columns is not None and len(columns) != ncols:
        raise ValueError("column_labels must have one value per column")

    def render(value):
        if value is None:
            return ""
        if isinstance(value, (float, np.floating)):
            return "nan" if np.isnan(value) else f"{value:.{decimals}f}"
        if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            return str(value)
        return str(value)

    body = [[render(value) for value in row] for row in values]
    has_rows = rows is not None
    widths = [max(len(item) for item in [*([] if columns is None else [columns[j]]),
                                        *(row[j] for row in body)])
              for j in range(ncols)]
    if has_rows:
        row_width = max(len(""), *(len(value) for value in rows))
        left_width = row_width + 2
    else:
        left_width = 0

    lines = []
    if columns is not None:
        header = [columns[j].rjust(widths[j]) for j in range(ncols)]
        lines.append((" " * left_width if has_rows else "") + "  ".join(header))
    for i, row in enumerate(body):
        prefix = f"{rows[i]:>{row_width}}  " if has_rows else ""
        lines.append(prefix + "  ".join(value.rjust(widths[j]) for j, value in enumerate(row)))
    output = "\n".join(lines)
    print(output)
    return output
