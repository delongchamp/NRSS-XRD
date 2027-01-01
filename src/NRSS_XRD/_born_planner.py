"""Work and workspace estimates for exact Born routes."""
from dataclasses import dataclass, replace
from math import isqrt


@dataclass(frozen=True, slots=True)
class Route:
    method: str
    algorithm: str
    radius: int
    tail: float | None
    exclusion: str | None = None
    tile: int = 0
    batch: int = 0
    axis_batch: int = 0
    host_bytes: int = 0
    device_bytes: int = 0
    cost: int = 0


@dataclass(frozen=True, slots=True)
class Work:
    rays: int
    sites: int
    components: int
    fields: int
    workspace: int
    cuda: bool

    @property
    def fixed(self):
        q, n, c, f = self.rays, self.sites, self.components, self.fields
        # Native operands, Gram and its Hermitian/eigensolver copies, and
        # projection (including conjugation, intermediates and analyzed output).
        return 16*(3*n + q*(n*c + 12*c*c + 12*f*max(c, 9) + 24))

    def admit(self, route, host, device):
        if route.exclusion:
            return route
        q, n, c = self.rays, self.sites, self.components
        cuda = self.cuda
        # Keep a separate allowance for lazily initialized CUDA library scratch.
        fixed = self.fixed + (32 << 20 if cuda else 0)
        host_fixed = self.fixed if not cuda else 16*(3*n + q*(12*self.fields*9 + 24))
        available = device if cuda else host
        scratch = min(self.workspace, max(0, available - fixed))
        d = 2*route.radius + 1
        algo = route.algorithm
        fast = route.method.endswith("_fast")
        axis_batch = 0
        if algo == "zero":
            tile = batch = cost = temporary = 0
        elif algo == "reciprocal":
            per_order = max(128*n, 64*(n+c+3))
            tile = min(256, self.workspace // per_order, scratch // per_order)
            batch = 1
            orders = d**3
            launches = _ceil(orders, tile) if tile else 0
            # Relative operation costs include the complex phase and small Gram
            # contractions. GPU launch costs also favor filling the actual tiles.
            weight = 2 if cuda else 9
            cost = q*(weight*orders*(n+n*c+c*c) + launches*(12000 if cuda else 800))
            temporary = tile*per_order
            if cuda:
                # Coordinates, weights and integer phase indices are staged on host.
                host_fixed += tile*128
                tile = tile if host_fixed <= host else 0
        else:
            # The three real kernels keep bounded lag blocks, including on
            # separable axes that previously allocated the full lag vector.
            per_tile = 128 + 64*c
            desired = 16 if fast else 8
            max_tile = min(n, isqrt(self.workspace//4096))
            lag_counts = {"separable": 3*d, "finite_plane": d*d+d,
                          "geometric_axis": d+1, "direct": d**3}
            lags = lag_counts[algo]
            batch = min(desired, lags, max(0, scratch-per_tile)//256)
            require = per_tile + 256*batch
            tile = min(max_tile, isqrt(scratch//require)) if batch else 0
            if tile and (algo == "finite_plane" or (algo == "separable" and route.method.startswith("gaussian"))):
                axis_batch = min(d, (scratch//tile**2-per_tile)//256)
                require = per_tile+256*max(batch, axis_batch)
            temporary = tile**2*require
            blocks = _ceil(n, tile) if tile else 0
            # A diagonal block evaluates both halves. Off-diagonal blocks are
            # paired by the Hermitian implementation.
            pairs = n*n
            if fast:
                full, last = divmod(n, max(tile, 1))
                pairs = (pairs+full*tile**2+last**2)//2
                blocks = blocks*(blocks+1)//2
            if algo == "separable":
                kernel = 3 if d == 1 else 3*d
                loops = 3*_ceil(d, max(axis_batch, 1))
            elif algo == "finite_plane":
                kernel, loops = 2*lags, _ceil(d*d, max(batch, 1))+_ceil(d, max(axis_batch, 1))
            else:
                kernel, loops = 3*lags, _ceil(lags, max(batch, 1))
            cost = q*(pairs*(kernel+c)*(4 if cuda else 90)+blocks*(c*c+loops*(8000 if cuda else 200)))
        if ((algo != "zero" and not tile) or
                (cuda and (fixed+temporary > device or host_fixed > host)) or
                (not cuda and fixed+temporary > host)):
            return replace(route, exclusion="insufficient workspace or live memory for minimum tile")
        return replace(route, tile=tile, batch=batch, axis_batch=axis_batch, cost=cost,
                       host_bytes=host_fixed+(0 if cuda else temporary),
                       device_bytes=fixed+temporary if cuda else 0)


def _ceil(value, block):
    return (value+block-1)//block


def choose(routes, *, stable_reciprocal=False):
    """Choose among admitted routes, retaining their separate exclusion reasons."""
    allowed = [route for route in routes if route.exclusion is None]
    return min(allowed, key=lambda r: (
        stable_reciprocal and r.algorithm != "reciprocal", r.cost), default=None)
