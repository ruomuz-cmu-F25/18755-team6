"""Exact continuation for the sealed v2 learner, including replay and RNG state.

The episode, reward, validation and optimizer logic matches robust_learning.train.
Runtime state is saved every 200 episodes and upon a guardian pause request.
"""
from collections import deque
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import numpy as np
import torch
from .robust_learning import (METHODS, RoutingNetwork, fingerprint, observation,
    sample_pairs, evaluate, teacher_distribution, transition_reward, optimize)
from .freight_transfer import attack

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
    resume_path = output / "resume.pt"
    contract = dict(episodes=episodes, seed=seed, method=method_name,
                    validation_pairs=validation_pairs, data_sha256=network.source_sha256,
                    initial_fingerprint=fingerprint(initial) if initial is not None else None,
                    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    start, scenario_trace = 1, []
    if resume_path.exists():
        # This is our own local runtime checkpoint, never a downloaded payload.
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if state["contract"] != contract:
            raise ValueError("Training resume contract changed")
        model.load_state_dict(state["model"])
        target.load_state_dict(state["target"])
        optimizer.load_state_dict(state["optimizer"])
        replay.extend(state["replay"])
        rng.setstate(state["rng"])
        learner_rng.setstate(state["learner_rng"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        best, history = state["best"], state["history"]
        updates, queries = state["updates"], state["queries"]
        scenario_trace = state["scenario_trace"]
        for entry in scenario_trace:
            scenario_digest.update(entry.encode())
        start = state["episode"] + 1
        print("EXACT RESUME", method_name, seed, start, flush=True)
    for episode in range(start, episodes + 1):
        scope, kind = rng.choice(["node", "edge"]), rng.choice(["random", "targeted"])
        fraction, attack_seed = rng.choice([0., .05, .1, .2]), rng.randrange(1000000)
        origin, destination = rng.choice(network.splits["train"])
        trace_entry = json.dumps([scope, kind, fraction, attack_seed, origin, destination])
        scenario_trace.append(trace_entry)
        scenario_digest.update(trace_entry.encode())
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
        pause_file = os.environ.get("TRANSNET_PAUSE_REQUEST")
        pause = bool(pause_file and Path(pause_file).exists())
        if episode % 200 == 0 or episode == episodes or pause:
            state = dict(contract=contract, episode=episode, model=model.state_dict(),
                target=target.state_dict(), optimizer=optimizer.state_dict(), replay=list(replay),
                rng=rng.getstate(), learner_rng=learner_rng.getstate(),
                torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                numpy_rng=np.random.get_state(), best=best, history=history,
                updates=updates, queries=queries, scenario_trace=scenario_trace)
            temporary = resume_path.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(resume_path)
            if pause:
                print("Training state saved for exact resume", output, episode, flush=True)
                raise SystemExit(75)
    record = {"episodes": episodes, "scenario_sha256": scenario_digest.hexdigest(),
              "updates": updates, "teacher_queries": queries, "method": method_name,
              "parameters": sum(p.numel() for p in model.parameters())}
    temporary = output / "TRAINING_COMPLETE.tmp"
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(output / "TRAINING_COMPLETE.json")
    return RoutingNetwork.load(output / "best.pt")
