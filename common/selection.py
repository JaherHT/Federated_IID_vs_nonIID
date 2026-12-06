"""Aggregator policies based on the team's AggregatorSelector proposal."""
import math
import random


class AggregatorSelector:
    def __init__(self, client_ids, seed=42):
        ids = list(client_ids)
        if len(ids) != len(set(ids)) or any(not isinstance(cid, str) or not cid for cid in ids):
            raise ValueError("Client ids must be unique nonempty strings")
        self.client_ids = sorted(ids)
        self.random = random.Random(seed)
        self.selection_count = dict.fromkeys(ids, 0)
        self.rr_index = 0
        self.last_decision = {}

    def register(self, client_id):
        if client_id not in self.selection_count:
            self.client_ids.append(client_id)
            self.client_ids.sort()
            self.selection_count[client_id] = 0

    def select(self, clients, policy="adaptive"):
        if policy not in {"round_robin", "lottery", "adaptive"}:
            raise ValueError(f"Unknown policy: {policy}")
        active = sorted([c for c in clients if c.get("active", True) and c.get("id") in self.selection_count], key=lambda c: c["id"])
        if len({c["id"] for c in active}) != len(active):
            raise ValueError("Duplicate candidate ids")
        if not active:
            raise RuntimeError("No registered active clients")
        scored = {}
        if policy == "adaptive":
            eligible = []
            for client in active:
                try:
                    scored[client["id"]] = self.score(client)
                    eligible.append(client)
                except (ValueError, KeyError, TypeError):
                    continue
            active = eligible
            if not active:
                raise RuntimeError("Adaptive selection needs fresh CPU, RAM, latency and reliability measurements")
            selected = self.adaptive(active)
        elif policy == "round_robin":
            selected = self.round_robin(active)
        else:
            selected = self.lottery(active)
        self.last_decision = {"policy": policy, "selected": selected, "scores": scored,
                              "candidates": [{**c, "selections_before": self.selection_count[c["id"]]} for c in active],
                              "reason": {"adaptive": "highest_resource_score", "round_robin": "next_active_registered_client",
                                         "lottery": "uniform_seeded_draw"}[policy]}
        self.selection_count[selected] += 1
        return selected

    def round_robin(self, clients):
        active_ids = {c["id"] for c in clients}
        for _ in self.client_ids:
            cid = self.client_ids[self.rr_index]
            self.rr_index = (self.rr_index+1) % len(self.client_ids)
            if cid in active_ids:
                return cid
        raise RuntimeError("No registered active clients")

    def lottery(self, clients):
        return self.random.choice(clients)["id"]

    def score(self, client):
        values = {}
        for key in ("cpu", "ram", "latency_ms", "reliability"):
            raw = client[key]
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
                raise ValueError(f"Invalid {key}")
            values[key] = float(raw)
        if not 0 <= values["cpu"] <= 100 or not 0 <= values["ram"] <= 100:
            raise ValueError("CPU/RAM must be percentages")
        if values["latency_ms"] < 0 or not 0 <= values["reliability"] <= 1:
            raise ValueError("Invalid latency or reliability")
        fairness = 1/(1+self.selection_count[client["id"]])
        return (.30*(1-values["cpu"]/100) + .20*(1-values["ram"]/100)
                + .25/(1+values["latency_ms"]/100) + .15*values["reliability"] + .10*fairness)

    def adaptive(self, clients):
        return max(clients, key=self.score)["id"]
