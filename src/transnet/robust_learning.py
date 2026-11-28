"""End-to-end local DQN and teacher-guided DQN for topology transfer.

Uses the v1 observation contract. No old operational checkpoint is loaded.
Teacher queries occur only on training ODs and student-visited training states.
"""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import random

import networkx as nx
import numpy as np
import torch
from torch import nn

from .topology_transfer import FEATURES, GraphRoutingPolicy, attack, observation, sample_pairs, evaluate

SCHEMA = "transnet-local-dqn-v2"


@dataclass(frozen=True)
class Method:
    architecture: str = "gnn"
    training: str = "guided"
    radius: int = 2
    mask_prior: bool = False


METHODS = {
    "mlp_guided": Method("mlp"),
    "gnn_bc": Method(training="bc"),
    "gnn_rl": Method(training="rl"),
    "gnn_guided": Method(),
    "gnn_1hop": Method(radius=1),
    "gnn_no_prior": Method(mask_prior=True),
}


class RoutingNetwork(nn.Module):
    def __init__(self, method: Method, hidden: int = 32):
        super().__init__()
        self.method, self.hidden = method, hidden
        if method.architecture == "gnn":
            self.network = GraphRoutingPolicy(hidden=hidden)
        elif method.architecture == "mlp":
            # Same observed graph/features, pooled rather than message passing.
            # Match parameter budget, not just hidden width: a GNN has more
            # learned matrices than the pooled MLP. Defaults: 6753 vs 6733.
            graph_budget = 6 * hidden * hidden + (2 * len(FEATURES) + 5) * hidden + 1
            width = min(range(1, 4 * hidden + 1), key=lambda w:
                        abs(w * w + (4 * len(FEATURES) + 3) * w + 1 - graph_budget))
            self.network = nn.Sequential(nn.Linear(4 * len(FEATURES), width), nn.ReLU(),
                                         nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))
        else:
            raise ValueError("Unknown architecture")

    def forward(self, data):
        if self.method.mask_prior:
            # Hide every nominal-map input, including static degrees, at every
            # observed node. Clone so other methods cannot inherit the mask.
            features = data[0].clone()
            features[:, 2:5] = 0.
            data = (features, *data[1:])
        if self.method.architecture == "gnn":
            return self.network(data)
        features, arcs, candidates, _, _ = data
        rows = []
        for candidate in candidates:
            successors = arcs[1, arcs[0] == candidate]
            context = features[successors] if len(successors) else features.new_zeros((1, len(FEATURES)))
            rows.append(torch.cat((features[0], features[candidate], context.mean(0), context.max(0).values)))
        return self.network(torch.stack(rows)).squeeze(1)

    def save(self, path, metadata):
        torch.save({"schema": SCHEMA, "features": FEATURES, "method": asdict(self.method),
                    "hidden": self.hidden, "state_dict": self.state_dict(), "metadata": metadata}, path)

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("schema") != SCHEMA or tuple(state.get("features", ())) != FEATURES:
            raise ValueError("Incompatible checkpoint schema; retrain rather than padding old weights.")
        model = cls(Method(**state["method"]), state["hidden"])
        model.load_state_dict(state["state_dict"])
        return model.eval()


def fingerprint(model):
    return hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()


def teacher_distribution(graph, current, target, visited, actions):
    # A teacher continuation cannot revisit a node forbidden to the student.
    allowed = graph.subgraph(set(graph) - (visited - {current}))
    if target not in allowed:
        return None
    distance = nx.single_source_shortest_path_length(allowed.reverse(copy=False), target)
    costs = [distance.get(node, float("inf")) for node in actions]
    best = min(costs, default=float("inf"))
    if not np.isfinite(best):
        return None
    labels = torch.tensor([float(cost == best) for cost in costs])
    return labels / labels.sum()


def transition_reward(network, current, nxt, target, success, failure):
    # Potential shaping uses only the declared nominal map. Terminal potential
    # is zero, so early failure is never rewarded for nominal progress.
    distance = network.distances[target]
    potential = lambda u: -min(distance.get(u, 64), 64) / 64
    after = 0. if success or failure else potential(nxt)
    return (1. if success else -1. if failure else -.01) + .95 * after - potential(current)


def optimize(model, target, optimizer, replay, rng, mode, batch_size=8):
    batch = rng.sample(list(replay), min(batch_size, len(replay)))
    losses = []
    for data, choice, reward, next_data, labels in batch:
        values = model(data)
        loss = values.sum() * 0
        if mode != "bc":
            with torch.no_grad():
                # Double DQN: online chooses; frozen target evaluates.
                future = (target(next_data)[model(next_data).argmax()] if next_data is not None
                          else values.new_tensor(0.))
                expected = reward + .95 * future
            loss = nn.functional.smooth_l1_loss(values[choice], expected)
        if mode != "rl" and labels is not None:
            # All shortest continuations are valid, avoiding arbitrary tie labels.
            loss = loss - (labels * nn.functional.log_softmax(values, 0)).sum()
        losses.append(loss)
    optimizer.zero_grad(set_to_none=True)
    loss = torch.stack(losses).mean()
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite training loss")
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 5.)
    optimizer.step()
    return float(loss.detach())


def train(network, method_name, episodes, seed, output, validation_pairs=48, initial=None):
    """Each run receives identical exogenous scenarios for a domain/seed/budget.

    Guided imitation queries the learner state (online dataset aggregation).
    RL uses a bounded replay buffer and a separately frozen target network.
    """
    method = METHODS[method_name]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    learner_rng = random.Random(seed + 10000000)
    model = copy.deepcopy(initial) if initial is not None else RoutingNetwork(method)
    if model.method != method:
        raise ValueError("Fine tuning must keep architecture and information contract")
    target = copy.deepcopy(model).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=.0005)
    replay = deque(maxlen=2048)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    val_pairs = sample_pairs(network, "validation", validation_pairs, 1000001)
    val_graphs = [attack(network, scope, kind, .1, 1000010 + k)
                  for k, (scope, kind) in enumerate((("edge", "random"), ("node", "random"),
                                                    ("edge", "targeted"), ("node", "targeted")))]
    best, history, updates, queries = -1., [], 0, 0
    scenario_digest = hashlib.sha256()
    interval = max(1, episodes // 10)
    for episode in range(1, episodes + 1):
        scope, kind = rng.choice(["node", "edge"]), rng.choice(["random", "targeted"])
        fraction, attack_seed = rng.choice([0., .05, .1, .2]), rng.randrange(1000000)
        origin, destination = rng.choice(network.splits["train"])
        scenario_digest.update(json.dumps([scope, kind, fraction, attack_seed, origin, destination]).encode())
        graph = attack(network, scope, kind, fraction, attack_seed)
        current, visited = origin, {origin}
        if origin in graph and destination in graph:
            for step in range(64):
                data = observation(network, graph, current, destination, visited, method.radius, method.mask_prior)
                if data is None:
                    break
                labels = None if method.training == "rl" else teacher_distribution(
                    graph, current, destination, visited, data[3])
                queries += int(method.training != "rl")
                epsilon = max(.05, .35 * (1 - episode / episodes))
                with torch.no_grad():
                    choice = (learner_rng.randrange(len(data[3])) if learner_rng.random() < epsilon
                              else int(model(data).argmax()))
                nxt = data[3][choice]
                new_visited = visited | {nxt}
                success = nxt == destination
                next_data = None if success else observation(
                    network, graph, nxt, destination, new_visited, method.radius, method.mask_prior)
                failed = not success and (next_data is None or step == 63)
                if failed:
                    next_data = None
                reward = transition_reward(network, current, nxt, destination, success, failed)
                replay.append((data, choice, reward, next_data, labels))
                optimize(model, target, optimizer, replay, learner_rng, method.training)
                updates += 1
                if updates % 100 == 0:
                    target.load_state_dict(model.state_dict())
                current, visited = nxt, new_visited
                if success or failed:
                    break
        if episode % interval == 0 or episode == episodes:
            with torch.no_grad():
                score = float(np.mean([evaluate(model, network, graph, val_pairs,
                    radius=method.radius, mask_prior=method.mask_prior)["service_rate"] for graph in val_graphs]))
            record = {"episode": episode, "validation_service_rate": score,
                      "updates": updates, "teacher_queries": queries}
            history.append(record)
            print(json.dumps({"domain": network.name, "method": method_name, "seed": seed, **record}), flush=True)
            if score > best:
                best = score
                model.save(output / "best.pt", {"domain": network.name, "seed": seed,
                           "selected_episode": episode, "source_validation_score": score,
                           "training_algorithm": method.training})
            (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    record = {"episodes": episodes, "scenario_sha256": scenario_digest.hexdigest(),
              "updates": updates, "teacher_queries": queries, "method": method_name,
              "parameters": sum(p.numel() for p in model.parameters())}
    temporary = output / "TRAINING_COMPLETE.tmp"
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(output / "TRAINING_COMPLETE.json")
    return RoutingNetwork.load(output / "best.pt")
