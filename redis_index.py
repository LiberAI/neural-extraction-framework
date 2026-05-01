# =============== Redis Entity Linking ===============

import sys
from typing import Dict, List, Optional, Tuple


def _safe_print(msg: str) -> None:
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode("ascii", errors="replace").decode("ascii"), file=sys.stderr)


class RedisEntityLinking:
    """Redis-based entity linking; hard-requires Redis (no surface fallbacks here)."""
    def __init__(
        self,
        host: str,
        port: int,
        password: Optional[str],
        connect_timeout: float = 2.0,
        verbose: bool = True,
        redirect_cap: int = 20,
    ):
        self.available = False
        self.redis_forms = None
        self.redis_redir = None
        self.verbose = verbose
        self.redirect_cap = redirect_cap
        try:
            import redis  # local import so script still loads without it
            common = dict(host=host, port=port, password=password,
                          socket_connect_timeout=connect_timeout, socket_timeout=2.0, decode_responses=True)
            self.redis_forms = redis.Redis(db=0, **common)
            self.redis_redir  = redis.Redis(db=1, **common)
            self.available = bool(self.redis_forms.ping() and self.redis_redir.ping())
            if self.verbose:
                _safe_print("✓ Connected to Redis" if self.available else "✗ Redis ping failed")
        except Exception as e:
            _safe_print(f"✗ Redis connection error (pipeline will drop ungrounded triples): {e}")

    def _redirect(self, uri: str, max_hops: int = 10) -> str:
        if not self.available:
            return uri
        seen = set()
        cur = uri
        for _ in range(max_hops):
            if cur in seen:
                break
            seen.add(cur)
            nxt = self.redis_redir.get(cur)
            if not nxt:
                return cur
            cur = nxt
        return cur

    def lookup(self, surface_form: str, top_k: int = 5, thr: float = 0.01) -> List[Tuple[str, float]]:
        """
        Strict Redis grounding: one HGETALL on the input string as-is, then
        follow db1 redirects on the top `self.redirect_cap` URIs by raw count.
        No surface-form variants (lower/title/underscores).
        """
        if not self.available or not surface_form.strip():
            return []

        raw = self.redis_forms.hgetall(surface_form)  # {uri: count}
        if not raw:
            return []

        # Cap before redirecting: redirect chasing is the dominant cost on
        # popular keys (e.g. "India" has >1000 candidates we'd discard anyway).
        top_raw = sorted(raw.items(), key=lambda kv: int(kv[1]), reverse=True)[: self.redirect_cap]

        counts: Dict[str, int] = {}
        for uri, v in top_raw:
            canon = self._redirect(uri)
            counts[canon] = counts.get(canon, 0) + int(v)

        max_support = max(counts.values()) or 1
        items = [(uri, c / max_support) for uri, c in counts.items() if (c / max_support) >= thr]
        items.sort(key=lambda x: x[1], reverse=True)
        return items[:top_k]