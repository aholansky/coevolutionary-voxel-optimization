"""Exact integer scores for the sum of squared ore-count differences."""

from __future__ import annotations

from itertools import product
from math import prod

from mcstego.parity_v2 import Edit, Options
from mcstego.voxel_episode import stable_digest

Path = tuple[int, ...]
Score = tuple[int, Path]
Matrix = tuple[tuple[int, ...], ...]


def interaction(a: Edit, b: Edit, width: int) -> int:
    """Cross term: number of shared windows times 2 and both signs."""
    overlap = prod(max(0, width - abs(p - q))
                   for p, q in zip(a.position, b.position, strict=True))
    return 2 * a.delta * b.delta * overlap


class WindowProblem:
    def __init__(self, options: Options, width: int = 8) -> None:
        if width < 1 or any(not row for row in options):
            raise ValueError("Expected positive width and nonempty conditional action sets")
        self.options = options
        self.base = width ** 3
        self.earlier: list[dict[int, Matrix]] = []
        for j, current in enumerate(options):
            row: dict[int, Matrix] = {}
            for i, previous in enumerate(options[:j]):
                matrix = tuple(tuple(interaction(a, b, width) for b in current) for a in previous)
                if any(any(pair) for pair in matrix):
                    row[i] = matrix
            self.earlier.append(row)

    def increments(self, prefix: Path) -> tuple[int, ...]:
        """Cost change for each legal next action; reward is its opposite."""
        j = len(prefix)
        return tuple(self.base + sum(matrix[prefix[i]][a] for i, matrix in self.earlier[j].items())
                     for a in range(len(self.options[j])))

    def cost(self, assignment: Path) -> int:
        return sum(self.increments(assignment[:j])[a] for j, a in enumerate(assignment))

    def greedy(self) -> Score:
        path: Path = ()
        score = 0
        for _ in self.options:
            cost, action = min((cost, action) for action, cost in enumerate(self.increments(path)))
            path += (action,)
            score += cost
        return score, path

    def seeded_random(self, seed: int) -> Score:
        path = tuple(int.from_bytes(stable_digest("window-random-v1", seed, i), "big") % len(row)
                     for i, row in enumerate(self.options))
        return self.cost(path), path

    def beam(self, width: int) -> Score:
        if width < 1:
            raise ValueError("Beam width must be positive")
        frontier: list[Score] = [(0, ())]
        for _ in self.options:
            frontier = sorted(
                (score + cost, path + (a,))
                for score, path in frontier
                for a, cost in enumerate(self.increments(path))
            )[:width]
        # Include the completed greedy incumbent: pruning may discard its path.
        return min(frontier[0], self.greedy())

    def components(self) -> tuple[tuple[int, ...], ...]:
        neighbors = [set() for _ in self.options]
        for j, row in enumerate(self.earlier):
            for i in row:
                neighbors[i].add(j)
                neighbors[j].add(i)
        unseen = set(range(len(self.options)))
        components = []
        while unseen:
            root = min(unseen)
            unseen.remove(root)
            component = [root]
            stack = [root]
            while stack:
                for node in neighbors[stack.pop()] & unseen:
                    unseen.remove(node)
                    component.append(node)
                    stack.append(node)
            components.append(tuple(sorted(component)))
        return tuple(components)

    def oracle(self, max_assignments: int) -> tuple[Score | None, int]:
        """Enumerate each independent component exactly; report required work."""
        components = self.components()
        required = sum(prod(len(self.options[j]) for j in part) for part in components)
        if required > max_assignments:
            return None, required
        path = [0] * len(self.options)
        total = 0
        for part in components:
            edges = [(part.index(i), at, self.earlier[j][i])
                     for at, j in enumerate(part) for i in self.earlier[j]]
            constant = self.base * len(part)
            cost, sequence = min(
                (constant + sum(m[choices[i]][choices[j]] for i, j, m in edges), choices)
                for choices in product(*(range(len(self.options[j])) for j in part))
            )
            for j, action in zip(part, sequence, strict=True):
                path[j] = action
            total += cost
        return (total, tuple(path)), required

    def edits(self, assignment: Path) -> tuple[Edit, ...]:
        return tuple(row[a] for row, a in zip(self.options, assignment, strict=True))
