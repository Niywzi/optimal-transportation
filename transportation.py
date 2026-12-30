"""Operations Research, Project 1, Part D. Routes use zero-based (row, column) pairs."""

from dataclasses import dataclass

import numpy as np

TOL = 1e-9


@dataclass
class Result:
    X: np.ndarray
    cost: float
    basis: list
    u: np.ndarray
    v: np.ndarray
    iterations: int
    entries_checked: int
    fallbacks: int
    trace: list


def _data(C, supply, demand):
    C, s, d = (np.asarray(a, dtype=float) for a in (C, supply, demand))
    if C.ndim != 2 or not C.size or s.shape != (C.shape[0],) or d.shape != (C.shape[1],):
        raise ValueError("Give one supply per row and one demand per column.")
    if not all(np.isfinite(a).all() for a in (C, s, d)):
        raise ValueError("All entries should be finite.")
    if (s < 0).any() or (d < 0).any():
        raise ValueError("Supply and demand should be nonnegative.")

    # First we should check that total supply and total demand are equal.
    if abs(s.sum() - d.sum()) > TOL:
        raise ValueError("Total supply and total demand are different.")
    return C, s, d


def initial_plan(C, supply, demand, method="northwest"):
    """Return X and the list of basic routes, including routes with zero shipments."""
    C, s, d = _data(C, supply, demand)
    m, n = C.shape
    s, d = s.copy(), d.copy()
    X = np.zeros_like(C)
    if method == "northwest":
        order = range(C.size)
    elif method == "least_cost":
        order = np.argsort(C.ravel(), kind="stable")
    else:
        raise ValueError("Choose 'northwest' or 'least_cost'.")

    # In row-major order we skip a row or column as soon as we finish it.
    for k in order:
        i, j = divmod(int(k), n)
        if s[i] > 0 and d[j] > 0:
            X[i, j] = min(s[i], d[j])
            s[i] -= X[i, j]
            d[j] -= X[i, j]

    # We can finish a row and a column at the same time, like we did in D(d).
    # So we keep track of the basis separately from X.
    group = list(range(m + n))
    basis = []

    def root(a):
        while a != group[a]:
            group[a] = group[group[a]]
            a = group[a]
        return a

    def connect(i, j):
        a, b = root(i), root(m + j)
        if a != b:
            group[a] = b
            basis.append((i, j))

    for k in np.flatnonzero(X):
        connect(*divmod(int(k), n))

    # Only add a zero shipment if it connects two separate parts of the graph.
    for k in range(C.size):
        if len(basis) == m + n - 1:
            break
        connect(*divmod(k, n))
    return X, sorted(basis)


def _tree(m, n, basis):
    # Factories come first. Retailer j is at position m + j.
    tree = [{} for _ in range(m + n)]
    if len(basis) != m + n - 1:
        raise ValueError("The basis should have m + n - 1 routes.")
    for i, j in basis:
        if not all(isinstance(k, (int, np.integer)) for k in (i, j)):
            raise ValueError("Route indices should be integers.")
        if not (0 <= i < m and 0 <= j < n):
            raise ValueError("A route is outside the cost matrix.")
        tree[i][m + j] = tree[m + j][i] = (i, j)

    # With exactly m + n - 1 routes, reaching all the nodes is enough.
    parent, order = _walk(tree)
    if len(order) != m + n:
        raise ValueError("The basic routes should form a spanning tree.")
    return tree, parent, order


def _walk(tree, start=0, stop=None):
    parent = [-1] * len(tree)
    parent[start] = start
    order = [start]
    for a in order:
        for b in tree[a]:
            if parent[b] == -1:
                parent[b] = a
                order.append(b)
                if b == stop:
                    return parent, order
    return parent, order


def _check_amounts(amounts):
    if not np.isfinite(amounts).all() or np.min(amounts) < -TOL:
        raise ValueError("The initial basis or the current solution is infeasible.")
    amounts[amounts <= 0] = 0.0


def _record(trace, entering, leaving, theta, reduced_cost, cost):
    trace.append(dict(entering=entering, leaving=leaving, step=float(theta),
                      reduced_cost=float(reduced_cost), cost=float(cost)))


def _first_negative(R):
    # The first True in row-major order gives us Bland's entering route.
    index = int(np.argmax(R < -TOL))
    if R.flat[index] < -TOL:
        return divmod(index, R.shape[1])
    return None


def revised_simplex(C, supply, demand, basis, *, trace=False):
    """Solve from a feasible list of (i, j) routes, with v[-1] fixed at zero."""
    C, s, d = _data(C, supply, demand)
    m, n = C.shape
    routes = [tuple(route) for route in basis]
    _tree(m, n, routes)
    M = m + n - 1
    rhs = np.r_[s, d[:-1]]
    history = []
    iterations = 0

    # A column has a 1 for the factory and a 1 for the retailer.
    # We leave out the second 1 if it belongs to the row we removed.
    def column(i, j):
        a = np.zeros(M)
        a[i] = 1
        if j < n - 1:
            a[m + j] = 1
        return a

    B = np.column_stack([column(i, j) for i, j in routes])
    while True:
        # We can get the amounts and the potentials without finding the inverse of B.
        rows, cols = zip(*routes)
        cB = C[rows, cols]
        xB = np.linalg.solve(B, rhs)
        _check_amounts(xB)
        y = np.linalg.solve(B.T, cB)
        u, v = y[:m], np.r_[y[m:], 0.0]
        R = C - u[:, None] - v
        R[rows, cols] = 0
        entering = _first_negative(R)
        if entering is None:
            X = np.zeros_like(C)
            X[rows, cols] = xB
            return Result(X, float(cB @ xB), sorted(routes), u, v, iterations,
                          (iterations + 1) * C.size, 0, history)

        a = column(*entering)
        h = np.linalg.solve(B, a)
        # We subtract theta*h. Only the positive entries can limit the step.
        # If two ratios are equal, compare the route indices, not the column slots.
        theta, leaving, k = min((xB[k] / h[k], routes[k], k)
                                for k in np.flatnonzero(h > TOL))
        if trace:
            _record(history, entering, leaving, theta, R[entering],
                    cB @ xB + theta * R[entering])
        routes[k] = entering
        B[:, k] = a
        iterations += 1


def _shipments(tree, parent, order, s, d):
    # At a leaf we only have one route left, so we know how much to send.
    remaining = np.r_[s, d]
    X = np.zeros((len(s), len(d)))
    for a in reversed(order[1:]):
        b = parent[a]
        X[tree[a][b]] = remaining[a]
        remaining[b] -= remaining[a]
    _check_amounts(X)
    return X


def _potentials(C, tree):
    parent, order = _walk(tree)
    values = np.zeros(len(tree))
    # I started with u1 = 0. Each time we know one end, we can find the other.
    for a in order[1:]:
        b = parent[a]
        values[a] = C[tree[a][b]] - values[b]
    m = C.shape[0]
    return values[:m], values[m:]


def _cycle(tree, X, entering):
    i, j = entering
    target = X.shape[0] + j
    parent, _ = _walk(tree, i, target)
    # We add on the new route, so we subtract on the first edge back.
    path = []
    a = target
    while a != i:
        b = parent[a]
        path.append(tree[a][b])
        a = b
    minus = path[::2]
    plus = [entering] + path[1::2]
    theta, leaving = min((X[route], route) for route in minus)
    return plus, minus, theta, leaving


def _price(C, u, v, basic, height, first, bland):
    """Check groups of rows. Keep the same potentials for the whole search."""
    m, n = C.shape
    blocks = (m + height - 1) // height
    checked = 0
    for offset in range(blocks):
        block = (first + offset) % blocks
        start = block * height
        rows = slice(start, min(start + height, m))
        R = C[rows] - u[rows, None] - v
        R[basic[rows]] = 0
        checked += R.size
        if bland:
            route = _first_negative(R)
        else:
            k = int(np.argmin(R))
            route = divmod(k, n) if R.flat[k] < -TOL else None
        if route is not None:
            i, j = route
            return (start + i, j), R[i, j], (block + 1) % blocks, checked

    # One group without a negative cost isn't enough. Here we checked them all.
    return None, 0.0, 0, checked


def _run_modi(C, supply, demand, basis, block_rows, trace):
    C, s, d = _data(C, supply, demand)
    m, n = C.shape
    routes = [tuple(route) for route in basis]
    tree, parent, order = _tree(m, n, routes)
    X = _shipments(tree, parent, order, s, d)
    basic = np.zeros(C.shape, dtype=bool)
    for route in routes:
        basic[route] = True

    fast = block_rows is not None
    height = block_rows if fast else m
    first = iterations = checked = fallbacks = 0
    history = []
    cost = float(np.sum(C * X))
    while True:
        u, v = _potentials(C, tree)
        entering, r, first, count = _price(C, u, v, basic, height, first, not fast)
        checked += count
        if entering is None:
            final_basis = [divmod(int(k), n) for k in np.flatnonzero(basic)]
            return Result(X, float(np.sum(C * X)), final_basis, u, v, iterations,
                          checked, fallbacks, history)

        plus, minus, theta, leaving = _cycle(tree, X, entering)
        if fast and theta <= TOL:
            # We haven't changed X yet. Redo this choice with Bland's rule.
            entering, r, first, count = _price(C, u, v, basic, height, 0, True)
            checked += count
            fallbacks += 1
            plus, minus, theta, leaving = _cycle(tree, X, entering)

        for route in plus:
            X[route] += theta
        for route in minus:
            X[route] -= theta

        # When two routes reach zero we still remove just one of them.
        i, j = leaving
        del tree[i][m + j], tree[m + j][i]
        basic[leaving] = False
        i, j = entering
        tree[i][m + j] = tree[m + j][i] = entering
        basic[entering] = True
        iterations += 1
        cost += theta * r
        if trace:
            _record(history, entering, leaving, theta, r, cost)


def modi(C, supply, demand, basis, *, trace=False):
    """Use the full reduced-cost matrix and Bland's rule."""
    return _run_modi(C, supply, demand, basis, None, trace)


def accelerated_modi(C, supply, demand, basis, *, block_rows=None, trace=False):
    """Start the next search one block after the one that gave us a route."""
    if block_rows is None:
        block_rows = max(1, int(np.ceil(np.sqrt(len(supply)))))
    if not isinstance(block_rows, (int, np.integer)) or block_rows < 1:
        raise ValueError("The block size should be a positive integer.")
    return _run_modi(C, supply, demand, basis, int(block_rows), trace)


if __name__ == "__main__":
    C = np.array([[8, 6, 10, 9], [9, 12, 13, 7], [14, 9, 16, 5]])
    s = [35, 50, 40]
    d = [30, 25, 40, 30]
    for method in ("northwest", "least_cost"):
        X0, basis = initial_plan(C, s, d, method)
        print(f"\n{method}, initial cost = {np.sum(C * X0):g}")
        for solve in (revised_simplex, modi, accelerated_modi):
            result = solve(C, s, d, basis)
            print(f"{solve.__name__:18} cost = {result.cost:g}, "
                  f"pivots = {result.iterations}, entries checked = {result.entries_checked}")
            print(result.X)
