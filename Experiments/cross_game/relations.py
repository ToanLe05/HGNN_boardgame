"""Relational groups extracted from the resolved Ludii description and topology."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
import re

import jpype

KINDS = ("adjacent", "orthogonal", "vertical", "line", "region", "connection",
         "loop", "move")
SOURCE, TARGET, AFFECTED = 1, 2, 4


@dataclass(frozen=True, order=True)
class Group:
    kind: str
    members: tuple[tuple[int, int], ...]


def group(kind, nodes):
    return Group(kind, tuple((node, 0) for node in sorted(set(nodes))))


def expressions(text):
    tokens = re.findall(r'"(?:\\.|[^"\\])*"|[(){}]|[^()\s{}]+', text)
    pending = [[]]
    for token in tokens:
        if token in ("(", "{"):
            pending.append([])
        elif token in (")", "}"):
            child = pending.pop()
            pending[-1].append(child)
        else:
            pending[-1].append(token)
    if len(pending) != 1:
        raise ValueError("Unbalanced expanded Ludii description")
    return pending[0]


def forms(tree, *prefix):
    if tree[:len(prefix)] == list(prefix):
        yield tree
    for node in tree:
        if isinstance(node, list):
            yield from forms(node, *prefix)


def lines_in_grid(grid, length, *, planar=False):
    """Translate fixed-length grid directions to the sites in a rule expression."""
    result = set()
    directions = product((-1, 0, 1), repeat=3)
    for direction in directions:
        if next((axis for axis in direction if axis), 0) != 1 or (planar and direction[2]):
            continue
        for begin in grid:
            line = [grid.get(tuple(a + b * step for a, b in zip(begin, direction)))
                    for step in range(length)]
            if all(site is not None for site in line):
                result.add(tuple(sorted(line)))
    return result


class Geometry:
    def __init__(self, environment):
        self.environment = environment
        self.rule = expressions(environment.expanded)
        self.origins = defaultdict(set)
        self.goal_sites = defaultdict(set)
        self.stack_limit = 1
        for condition in forms(self.rule, "<"):
            if (len(condition) == 3 and isinstance(condition[1], list) and
                    condition[1][:2] == ["size", "Stack"] and str(condition[2]).isdigit()):
                self.stack_limit = int(condition[2])

        base = environment.start().context
        container = base.containerState(0)
        site_type = environment.site_type
        indexes = [int(e.index()) for e in environment.elements]
        separators = set()
        is_layered = (any(form[1] == '"Dot0"' for form in forms(self.rule, "place") if len(form) >= 2)
                      and "(board (rectangle" in environment.expanded
                      and bool(list(forms(self.rule, "is", "Line"))))
        if is_layered:
            separators = {site for site in indexes if container.what(site, site_type) and
                          str(environment.game.equipment().components()[container.what(site, site_type)].name()) == "Dot0"}
        if '"BlackCellsSetup"' in environment.raw:
            phases = {int(environment.topology.elementPhase(site_type, site)) for site in indexes
                      if container.who(site, site_type) in (1, 2)}
            if len(phases) != 1:
                raise ValueError("Unable to identify the playable draughts phase")
            indexes = [site for site in indexes if int(environment.topology.elementPhase(site_type, site)) in phases]
        sites = sorted(set(indexes) - separators)
        self.slots = tuple((site, level) for site in sites for level in range(self.stack_limit))
        self.nodes = {slot: idx for idx, slot in enumerate(self.slots)}
        elements = {int(e.index()): e for e in environment.elements}
        planar = {site: (float(elements[site].centroid().getX()), float(elements[site].centroid().getY()))
                  for site in sites}
        shape = {}
        if separators:
            rows = sorted({round(y, 7) for _, y in planar.values()})
            width = len({round(x, 7) for x, _ in planar.values()})
            xs = sorted({round(x, 7) for x, _ in planar.values()})
            if width < 2 or len(rows) != width * width:
                raise ValueError("Cannot decode the layered rectangle")
            shape = {(site, 0): (xs.index(round(x, 7)), rows.index(round(y, 7)) % width,
                                rows.index(round(y, 7)) // width) for site, (x, y) in planar.items()}
        elif environment.spec.get("layout") == "cube_z_major":
            width = round(len(sites) ** (1 / 3))
            if width ** 3 != len(sites) or sites != list(range(len(sites))):
                raise ValueError("Expected contiguous z-major coordinates")
            shape = {(site, 0): (site % width, site // width % width, site // (width * width))
                     for site in sites}
        elif self.stack_limit > 1:
            ys = sorted({round(y, 7) for _, y in planar.values()})
            # The Ludii board may skew the rendered coordinates. Rows keep equal
            # height and their local ordering determines the column.
            shape = {}
            for row, row_y in enumerate(ys):
                columns = sorted(site for site in sites if round(planar[site][1], 7) == row_y)
                columns.sort(key=lambda site: planar[site][0])
                if len(columns) != self.stack_limit or len(ys) != self.stack_limit:
                    raise ValueError("The stacked line rules expect a square layer")
                for col, site in enumerate(columns):
                    for level in range(self.stack_limit):
                        shape[(site, level)] = (col, row, level)
        coords = [shape.get(slot, (*planar[slot[0]], slot[1])) for slot in self.slots]
        self.coordinates = tuple(self.normalize(coords))

        local = set(self.slots)
        neighbours = [set() for _ in self.slots]
        if separators or environment.spec.get("layout") == "cube_z_major":
            by_coord = {xyz: slot for slot, xyz in shape.items()}
            for slot, xyz in shape.items():
                for axis in range(3):
                    point = tuple(value + (axis == i) for i, value in enumerate(xyz))
                    if point in by_coord:
                        edge_kind = "vertical" if axis == 2 else "orthogonal"
                        self.add(edge_kind, (slot, by_coord[point]), "layered board topology", neighbours)
        else:
            for slot in self.slots:
                site, level = slot
                element = elements[site]
                orthogonal = {int(e.index()) for e in element.orthogonal()}
                for other in element.adjacent():
                    node = (int(other.index()), level)
                    if node in local:
                        kind = "orthogonal" if node[0] in orthogonal else "adjacent"
                        self.add(kind, (slot, node), "Ludii topology.adjacent", neighbours)
                if (site, level + 1) in local:
                    self.add("vertical", (slot, (site, level + 1)), "stack level below legal height", neighbours)
        self.degrees = tuple(len(rows) for rows in neighbours)
        self._line_groups(shape, bool(separators))
        self._regions(base, sites, elements)
        self.groups = tuple(sorted(self.origins))
        self.promotes = bool(list(forms(self.rule, "promote")))
        self.scores = bool(list(forms(self.rule, "set", "Score")) or list(forms(self.rule, "byScore")))
        self.placement = bool(list(forms(self.rule, "move", "Add")))
        self.motion = tuple(bool(list(forms(self.rule, "move", name))) for name in ("Step", "Hop", "Slide"))
        self.components = tuple(environment.game.equipment().components())
        self.faces = frozenset(index for index, component in enumerate(self.components)
                               if component is not None and component.getFlips() is not None and component.owner() == 0)

    @staticmethod
    def normalize(coords):
        minimum = [min(col) for col in zip(*coords)]
        maximum = [max(col) for col in zip(*coords)]
        for point in coords:
            yield tuple((v - lo) / (hi - lo) if hi > lo else None for v, lo, hi in zip(point, minimum, maximum))

    def add(self, kind, slots, origin, neighbours=None):
        nodes = [self.nodes[slot] for slot in slots if slot in self.nodes]
        if nodes:
            self.origins[group(kind, nodes)].add(origin)
        if neighbours is not None and len(nodes) == 2:
            a, b = nodes
            neighbours[a].add(b)
            neighbours[b].add(a)

    def _line_groups(self, shape, layered):
        for rule in forms(self.rule, "is", "Line"):
            if not shape or len(rule) not in (3, 4) or not str(rule[2]).isdigit():
                raise ValueError(f"Unsupported line geometry: {rule}")
            length = int(rule[2])
            if len(rule) == 4 and rule[3] != "byLevel:True":
                raise ValueError(f"Unsupported line modifier: {rule[3]}")
            grid = {coord: slot for slot, coord in shape.items()}
            for line in lines_in_grid(grid, length, planar=layered):
                self.add("line", line, " ".join(rule))
            if layered:
                # The independent all-Sites clause visits the same column in
                # each board band through ahead/steps clauses.
                for query in forms(self.rule, "all", "Sites"):
                    steps = [str(form[2]).partition(":")[2] for form in forms(query, "ahead") if len(form) == 4]
                    if not steps:
                        continue
                    stride = length + 1
                    if steps != [str(stride * n) for n in range(1, length)]:
                        raise ValueError("Unhandled cross-layer ahead expression")
                    for x in range(length):
                        for y in range(length):
                            self.add("line", [grid[(x, y, z)] for z in range(length)],
                                     "all Sites using ahead steps:" + ",".join(steps))
        for query in forms(self.rule, "all", "Sites"):
            for expression in forms(query, "sites"):
                if (len(expression) == 2 and isinstance(expression[1], list) and
                        len(expression[1]) >= 3 and all(str(v).isdigit() for v in expression[1])):
                    self.add("line", [(int(v), 0) for v in expression[1]], "all Sites explicit in rule")

    def _regions(self, context, sites, elements):
        env = self.environment
        directions = env.topology.sides(env.site_type)
        sides = {str(entry.getKey()): {int(element.index()) for element in entry.getValue()}
                 for entry in directions.entrySet()}
        corners = {int(element.index()) for element in env.topology.corners(env.site_type)}
        connection = list(forms(self.rule, "is", "Connected"))

        def add_region(kind, locations, label, owner=None):
            selected = set(locations).intersection(sites)
            if owner in (0, 1, 2):
                self.goal_sites[owner].update(selected)
            self.add(kind, [(site, level) for site in selected for level in range(self.stack_limit)], label)

        for region in env.game.equipment().regions():
            owner = int(region.owner())
            terms = [term for r in forms(self.rule, "regions", f"P{owner}")
                     for term in forms(r, "sites", "Side")]
            if terms and connection:
                for term in terms:
                    add_region("connection", sides[term[2]], f"regions P{owner} / sites Side {term[2]}", owner)
            else:
                add_region("region", map(int, region.eval(context)), f"equipment region P{owner}", owner)
        for rule in connection:
            if len(rule) < 4:
                continue
            if rule[3] == "Corners":
                for corner in corners:
                    add_region("connection", (corner,), "is Connected Corners", 0)
            elif rule[3] in ("Sides", "SidesNoCorners"):
                excluded = corners if rule[3] == "SidesNoCorners" else set()
                for side, selected in sides.items():
                    add_region("connection", selected - excluded, " ".join(rule) + " " + side, 0)
        if list(forms(self.rule, "is", "Loop")):
            # Expose the goal and existing board adjacency, not generated paths.
            for relation in tuple(self.origins):
                if relation.kind in ("adjacent", "orthogonal"):
                    self.add("loop", [self.slots[index] for index, _ in relation.members], "is Loop")
        if list(forms(self.rule, "sites", "Centre")) or list(forms(self.rule, "centrePoint")):
            centre = {int(e.index()) for e in env.topology.centre(env.site_type)}
            add_region("region", centre, "sites Centre / centrePoint")
            for expr in forms(self.rule, "sites", "Around"):
                if list(forms(expr, "sites", "Centre")):
                    ring = {int(e.index()) for site in centre for e in elements[site].adjacent()} - centre
                    add_region("region", ring, "sites Around (sites Centre)")

    def provenance(self):
        by_kind = defaultdict(lambda: {"groups": 0, "incidences": 0, "size_3_or_more": 0,
                                       "higher_order_incidences": 0, "size_histogram": Counter(), "rules": set()})
        for relation, origins in self.origins.items():
            row = by_kind[relation.kind]
            row["groups"] += 1
            size = len(relation.members)
            row["incidences"] += size
            row["size_3_or_more"] += size >= 3
            row["higher_order_incidences"] += size if size >= 3 else 0
            row["size_histogram"][size] += 1
            row["rules"].update(origins)
        return {kind: {**row, "rules": sorted(row["rules"])} for kind, row in by_kind.items()}
