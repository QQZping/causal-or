"""Material requirements planning (MRP): BOM explosion, netting, lot sizing, lead times."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def _validate_bom(bom: Mapping[str, Sequence[Tuple[str, float]]]) -> Dict[str, List[Tuple[str, float]]]:
    if not isinstance(bom, Mapping) or len(bom) == 0:
        raise ValueError("bom must be a non-empty mapping item -> [(component, quantity), ...]")
    clean: Dict[str, List[Tuple[str, float]]] = {}
    for parent, children in bom.items():
        if not isinstance(children, (list, tuple)):
            raise ValueError(f"children of '{parent}' must be a list of (component, quantity) pairs")
        clean[str(parent)] = []
        for entry in children:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError("each BOM entry must be (component, quantity)")
            comp, qty = entry
            qty = float(qty)
            if not np.isfinite(qty) or qty <= 0:
                raise ValueError("BOM quantities must be finite and positive")
            clean[str(parent)].append((str(comp), qty))
    return clean


def low_level_codes(bom: Mapping[str, Sequence[Tuple[str, float]]]) -> Dict[str, int]:
    """Low-level codes: how deep each item sits below the end items.

    End items (not used as a component anywhere) have level 0; a component has level
    ``1 + max(level of its parents)``, so an item shared by several parents is planned
    only after all of them. Raises ``ValueError`` on cycles.
    """
    clean = _validate_bom(bom)
    all_items = set(clean) | {c for v in clean.values() for c, _ in v}
    parents: Dict[str, List[str]] = {item: [] for item in all_items}
    for parent, kids in clean.items():
        for comp, _ in kids:
            parents[comp].append(parent)
    memo: Dict[str, int] = {}

    def visit(item: str, stack: Tuple[str, ...]) -> int:
        if item in memo:
            return memo[item]
        if item in stack:
            raise ValueError(f"BOM contains a cycle through '{item}'")
        if not parents[item]:
            memo[item] = 0
            return 0
        val = 1 + max(visit(p, stack + (item,)) for p in parents[item])
        memo[item] = val
        return val

    for item in sorted(all_items):
        visit(item, ())
    return {item: memo[item] for item in sorted(all_items)}


@dataclass
class MRPResult:
    horizon: int
    records: Dict[str, Dict[str, np.ndarray]]
    exceptions: List[Dict[str, Any]]
    low_level: Dict[str, int]
    lot_policy: Dict[str, str]

    def item(self, item: str) -> Dict[str, np.ndarray]:
        return self.records[item]

    def summary(self) -> str:
        lines = [f"MRP plan ({self.horizon} periods, {len(self.records)} items, {len(self.exceptions)} exceptions)"]
        for item in sorted(self.records, key=lambda x: (self.low_level[x], x)):
            rec = self.records[item]
            orders = [(t, float(q)) for t, q in enumerate(rec["receipts"]) if q > 1e-9]
            lines.append(f"  {item:>6s} (L{self.low_level[item]}): receipts={[(t, round(q, 1)) for t, q in orders]} "
                         f"releases={[(t, round(float(q), 1)) for t, q in enumerate(rec['releases']) if q > 1e-9]}")
        for ex in self.exceptions:
            lines.append(f"  ! {ex['item']} period {ex['period']}: {ex['type']} ({ex['quantity']:.1f} units, lead time {ex['required_lead_time']})")
        return "\n".join(lines)


class MRP:
    """Single-level BOM explosion with time-phased netting and simple lot-sizing rules.

    Parameters
    ----------
    bom : mapping item -> list of (component, quantity_per)
    lead_time : mapping item -> non-negative integer lead time in periods
    lot_policy : ``"lot_for_lot"`` (order exactly the net requirement) or ``"fixed"``
        (order in multiples of ``lot_size``). A per-item override can be passed via
        ``item_policy``.
    lot_size : positive float or mapping item -> float (required for fixed policies)
    item_policy : optional mapping item -> policy name overriding ``lot_policy``

    Netting logic per item and period ``t`` (processed in low-level-code order):
    ``projected_before = available + scheduled_receipt[t] - gross[t]``; if this falls
    below the safety stock target, a receipt is planned to restore it. Planned receipts
    are time-phased back by the item's lead time into planned order releases; a release
    that falls before period 0 is recorded as a ``past_due`` exception and clamped to
    period 0 so that component requirements stay visible. Component gross requirements
    are ``quantity_per * planned_releases`` of the parent in the same period.
    """

    def __init__(
        self,
        bom: Mapping[str, Sequence[Tuple[str, float]]],
        lead_time: Mapping[str, int],
        lot_policy: str = "lot_for_lot",
        lot_size: Any = None,
        item_policy: Optional[Mapping[str, str]] = None,
    ):
        self.bom = _validate_bom(bom)
        self.low_level = low_level_codes(self.bom)
        self.items = sorted(self.low_level)
        self.lead_time: Dict[str, int] = {}
        for item in self.items:
            if item not in lead_time:
                raise ValueError(f"lead_time missing for item '{item}'")
            lt = lead_time[item]
            if int(lt) != lt or lt < 0:
                raise ValueError("lead times must be non-negative integers")
            self.lead_time[item] = int(lt)
        allowed = {"lot_for_lot", "fixed"}
        if lot_policy not in allowed:
            raise ValueError("lot_policy must be 'lot_for_lot' or 'fixed'")
        self.item_policy: Dict[str, str] = {}
        for item in self.items:
            pol = (item_policy or {}).get(item, lot_policy)
            if pol not in allowed:
                raise ValueError(f"invalid lot policy '{pol}' for item '{item}'")
            self.item_policy[item] = pol
        self.lot_size: Dict[str, float] = {}
        for item in self.items:
            if self.item_policy[item] == "fixed":
                if isinstance(lot_size, Mapping):
                    if item not in lot_size:
                        raise ValueError(f"lot_size missing for fixed-policy item '{item}'")
                    q = float(lot_size[item])
                else:
                    if lot_size is None:
                        raise ValueError("fixed lot policy requires lot_size")
                    q = float(lot_size)
                if not np.isfinite(q) or q <= 0:
                    raise ValueError("lot_size must be finite and positive")
                self.lot_size[item] = q

    def _lot_quantity(self, item: str, net: float) -> float:
        if self.item_policy[item] == "lot_for_lot":
            return net
        q = self.lot_size[item]
        return float(math.ceil(net / q - 1e-9) * q)

    def plan(
        self,
        gross_requirements: Mapping[str, Sequence[float]],
        on_hand: Optional[Mapping[str, float]] = None,
        scheduled_receipts: Optional[Mapping[str, Sequence[float]]] = None,
        safety_stock: Any = None,
        horizon: Optional[int] = None,
    ) -> MRPResult:
        on_hand = dict(on_hand or {})
        scheduled_receipts = dict(scheduled_receipts or {})
        for mapping_name, mapping in (("gross_requirements", gross_requirements), ("on_hand", on_hand),
                                      ("scheduled_receipts", scheduled_receipts)):
            for key in mapping:
                if key not in self.items:
                    raise ValueError(f"{mapping_name} refers to unknown item '{key}'")
        lengths = {len(np.asarray(v, dtype=float).reshape(-1)) for v in gross_requirements.values()}
        lengths |= {len(np.asarray(v, dtype=float).reshape(-1)) for v in scheduled_receipts.values()}
        if horizon is None:
            if not lengths:
                raise ValueError("provide gross_requirements or horizon")
            horizon = max(lengths)
        horizon = int(horizon)
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        if any(l > horizon for l in lengths):
            raise ValueError("input arrays longer than the horizon")
        # normalise inputs
        ext_gross = {item: np.zeros(horizon) for item in self.items}
        for item, vals in gross_requirements.items():
            arr = np.asarray(vals, dtype=float).reshape(-1)
            if np.any(~np.isfinite(arr)) or np.any(arr < 0):
                raise ValueError("gross requirements must be finite and non-negative")
            ext_gross[item][: arr.size] = arr
        sched = {item: np.zeros(horizon) for item in self.items}
        for item, vals in scheduled_receipts.items():
            arr = np.asarray(vals, dtype=float).reshape(-1)
            if np.any(~np.isfinite(arr)) or np.any(arr < 0):
                raise ValueError("scheduled receipts must be finite and non-negative")
            sched[item][: arr.size] = arr
        ss_arrays: Dict[str, np.ndarray] = {}
        for item in self.items:
            if isinstance(safety_stock, Mapping):
                val = safety_stock.get(item, 0.0)
            else:
                val = 0.0 if safety_stock is None else safety_stock
            arr = np.asarray(val, dtype=float).reshape(-1)
            if arr.size == 1:
                arr = np.full(horizon, float(arr[0]))
            if arr.size < horizon:
                arr = np.concatenate([arr, np.full(horizon - arr.size, arr[-1])])
            if arr.size > horizon or np.any(~np.isfinite(arr)) or np.any(arr < 0):
                raise ValueError("invalid safety_stock specification")
            ss_arrays[item] = arr
        for item, val in on_hand.items():
            if not np.isfinite(val) or val < 0:
                raise ValueError("on_hand values must be finite and non-negative")

        records: Dict[str, Dict[str, np.ndarray]] = {}
        exceptions: List[Dict[str, Any]] = []
        exploded: Dict[str, np.ndarray] = {item: np.zeros(horizon) for item in self.items}
        order = sorted(self.items, key=lambda it: (self.low_level[it], it))
        for item in order:
            gross = ext_gross[item] + exploded[item]
            receipts = np.zeros(horizon)
            releases = np.zeros(horizon)
            net = np.zeros(horizon)
            projected = np.zeros(horizon)
            available = float(on_hand.get(item, 0.0))
            lt = self.lead_time[item]
            for t in range(horizon):
                before = available + sched[item][t] - gross[t]
                need = ss_arrays[item][t] - before
                if need > 1e-9:
                    net[t] = need
                    receipt = self._lot_quantity(item, need)
                    receipts[t] = receipt
                    available = before + receipt
                    release_period = t - lt
                    if release_period < 0:
                        exceptions.append({
                            "item": item, "period": int(t), "type": "past_due",
                            "quantity": float(receipt), "required_lead_time": int(lt),
                            "planned_release_period": 0,
                        })
                        release_period = 0
                    releases[release_period] += receipt
                else:
                    available = before
                projected[t] = available
            records[item] = {
                "gross": gross,
                "scheduled": sched[item].copy(),
                "safety_stock": ss_arrays[item].copy(),
                "net": net,
                "receipts": receipts,
                "releases": releases,
                "projected": projected,
            }
            for comp, qty in self.bom.get(item, []):
                exploded[comp] += qty * releases
        return MRPResult(horizon=horizon, records=records, exceptions=exceptions,
                         low_level=dict(self.low_level), lot_policy=dict(self.item_policy))
