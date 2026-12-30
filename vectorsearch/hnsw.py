"""HNSW: Hierarchical Navigable Small World graphs.

Every vector is a node linked to some of its near neighbours. To search, start
somewhere and keep moving to whichever neighbour is closer to the query. A few
nodes also appear in sparse upper layers, whose long links work like motorways:
the search crosses the data quickly at the top, then descends for precision.

    M                links per node (twice as many on the bottom layer)
    ef_construction  candidates kept while inserting: higher = better graph
    ef_search        candidates kept while searching: higher = better recall
"""
import heapq
import math

import numpy as np

from .base import Index, squared_norms


class HNSWIndex(Index):
    def __init__(self, M=16, ef_construction=100, ef_search=50, seed=0):
        super().__init__()
        self.M, self.M0 = M, 2 * M
        self.ef_construction, self.ef_search = ef_construction, ef_search
        self.rng = np.random.default_rng(seed)
        self.level_scale = 1 / math.log(M)

    # ------------------------------------------------------------- build
    def build(self, X):
        self.start(X)
        for node in range(len(self.X)):
            self.insert(node)
        return self

    def start(self, X):
        """Prepare an empty graph; then call insert(0), insert(1), ..."""
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.sq = squared_norms(self.X)
        n = len(self.X)
        self.bottom = np.zeros((n, self.M0), dtype=np.int32)  # layer 0 links
        self.degree = np.zeros(n, dtype=np.int32)
        self.upper = []                    # layers 1, 2, ...: {node: links}
        self.entry, self.top = None, -1
        self.size = 0
        self._seen = np.zeros(n, dtype=np.int64)
        self._visit = 0

    def insert(self, node):
        q = self.X[node]
        level = int(-math.log(1 - self.rng.random()) * self.level_scale)
        while len(self.upper) < level:
            self.upper.append({})
        for layer in range(1, level + 1):
            self.upper[layer - 1][node] = np.empty(0, dtype=np.int32)
        self.size += 1

        if self.entry is None:
            self.entry, self.top = node, level
            return

        entry = [self._point(q, self.entry)]
        for layer in range(self.top, level, -1):       # fast descent
            entry = self._search_layer(q, entry, 1, layer)
        for layer in range(min(level, self.top), -1, -1):
            found = self._search_layer(q, entry, self.ef_construction, layer)
            chosen = self._select(found, self.M)
            self._set_links(node, layer, chosen)
            for other in chosen:
                self._add_link(other, node, layer)
            entry = found
        if level > self.top:
            self.entry, self.top = node, level

    def _select(self, found, m):
        """Pick up to m links that point in different directions.

        A candidate is skipped if it is closer to an already chosen link than
        to the node itself: that link already leads there. This keeps the few
        long links that connect separate clusters.
        """
        found = sorted(found)
        ids = np.array([i for _, i in found])
        between = self._pairwise(ids)
        chosen = []
        for pos, (d, _) in enumerate(found):
            if not chosen or between[pos, chosen].min() >= d:
                chosen.append(pos)
                if len(chosen) == m:
                    break
        return ids[chosen].tolist()

    def _add_link(self, node, new, layer):
        links = self._links(node, layer)
        limit = self.M0 if layer == 0 else self.M
        if len(links) < limit:
            if layer == 0:
                self.bottom[node, self.degree[node]] = new
                self.degree[node] += 1
            else:
                self.upper[layer - 1][node] = np.append(links, np.int32(new))
            return
        ids = np.append(links, new)                    # full: choose again
        d = self._distances(self.X[node], ids)
        self._set_links(node, layer, self._select(list(zip(d.tolist(), ids.tolist())), limit))

    def _set_links(self, node, layer, ids):
        if layer == 0:
            self.bottom[node, :len(ids)] = ids
            self.degree[node] = len(ids)
        else:
            self.upper[layer - 1][node] = np.array(ids, dtype=np.int32)

    def _links(self, node, layer):
        if layer == 0:
            return self.bottom[node, :self.degree[node]]
        return self.upper[layer - 1][node]

    # ------------------------------------------------------------ search
    def search(self, q, k=10, ef=None, allowed_mask=None):
        """`allowed_mask`: optional boolean array. The search still walks
        through forbidden nodes, but never returns them."""
        q = np.asarray(q, dtype=np.float32)
        ef = max(ef or self.ef_search, k)
        entry = [self._point(q, self.entry)]
        self.scored += 1
        for layer in range(self.top, 0, -1):
            entry = self._search_layer(q, entry, 1, layer, count=True)
        found = sorted(self._search_layer(q, entry, ef, 0, allowed_mask, count=True))[:k]
        return (np.array([i for _, i in found], dtype=np.int64),
                np.array([d for d, _ in found], dtype=np.float32))

    def _search_layer(self, q, entry, ef, layer, allowed=None, count=False):
        """Best-first walk that remembers the `ef` best nodes seen so far."""
        self._visit += 1
        seen, visit = self._seen, self._visit
        for _, node in entry:
            seen[node] = visit
        frontier = list(entry)                         # nearest first
        heapq.heapify(frontier)
        best = [(-d, i) for d, i in entry if allowed is None or allowed[i]]
        heapq.heapify(best)                            # farthest first
        while frontier:
            d, node = heapq.heappop(frontier)
            if len(best) >= ef and d > -best[0][0]:
                break                                  # nothing left can help
            links = self._links(node, layer)
            links = links[seen[links] != visit]
            if len(links) == 0:
                continue
            seen[links] = visit
            distances = self._distances(q, links)
            if count:
                self.scored += len(links)
            for dist, other in zip(distances.tolist(), links.tolist()):
                if len(best) < ef or dist < -best[0][0]:
                    heapq.heappush(frontier, (dist, other))
                    if allowed is None or allowed[other]:
                        heapq.heappush(best, (-dist, other))
                        if len(best) > ef:
                            heapq.heappop(best)
        return [(-d, i) for d, i in best]

    def _distances(self, q, ids):
        return self.sq[ids] - 2 * (self.X[ids] @ q) + q @ q

    def _point(self, q, node):
        return float(self._distances(q, np.array([node]))[0]), node

    def _pairwise(self, ids):
        V, sq = self.X[ids], self.sq[ids]
        return sq[:, None] + sq[None, :] - 2 * (V @ V.T)

    def memory_bytes(self):
        upper = sum(4 * (self.M + 1) * len(layer) for layer in self.upper)
        return self.X.nbytes + self.bottom.nbytes + self.degree.nbytes + upper
