"""Domain-neutral local-neighborhood reinforcement-learning students."""
from __future__ import annotations

import numpy as np

from .domains import LocalEdge, LocalObservation, TransportationDomain


def local_action_features(observation: LocalObservation, edge: LocalEdge) -> np.ndarray:
    """Candidate edge plus permutation-invariant 1-hop neighbourhood summaries."""
    candidates = np.vstack([candidate.features() for candidate in observation.local_edges])
    second_hop = np.vstack([candidate.features() for candidate in observation.second_hop_edges]) if observation.second_hop_edges else np.zeros((1, 6))
    return np.concatenate((edge.features(), candidates.mean(axis=0), candidates.max(axis=0), second_hop.mean(axis=0), second_hop.max(axis=0)))


class LocalFeaturePolicy:
    """Small shared linear scorer retained as a transparent baseline."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.weights = np.zeros(30, dtype=float)

    def choose(self, observation: LocalObservation, epsilon: float = 0.0) -> str | None:
        if not observation.local_edges:
            return None
        if self.rng.random() < epsilon:
            return str(self.rng.choice([edge.edge_id for edge in observation.local_edges]))
        scores = np.array([self.weights @ local_action_features(observation, edge) for edge in observation.local_edges])
        return observation.local_edges[int(self.rng.choice(np.flatnonzero(scores == scores.max())))].edge_id


class LocalNeighborhoodQStudent:
    """Non-linear, ID-free Q student over a candidate edge and 1-hop context.

    This is intentionally a local MLP, not a GNN: it is a stronger baseline
    suitable for identical action semantics across transport domains.
    """

    def __init__(self, hidden_size: int = 24, alpha: float = 0.01, discount: float = 0.95, seed: int = 42) -> None:
        self.alpha, self.discount = alpha, discount
        self.rng = np.random.default_rng(seed)
        self.hidden = self.rng.normal(0.0, 0.1, (30, hidden_size))
        self.output = self.rng.normal(0.0, 0.1, hidden_size)

    def value(self, observation: LocalObservation, edge: LocalEdge) -> float:
        hidden = np.maximum(0.0, local_action_features(observation, edge) @ self.hidden)
        return float(hidden @ self.output)

    def choose(self, observation: LocalObservation, epsilon: float = 0.0) -> str | None:
        if not observation.local_edges:
            return None
        if self.rng.random() < epsilon:
            return str(self.rng.choice([edge.edge_id for edge in observation.local_edges]))
        values = np.array([self.value(observation, edge) for edge in observation.local_edges])
        return observation.local_edges[int(self.rng.choice(np.flatnonzero(values == values.max())))].edge_id

    def update(self, observation: LocalObservation, action: str, reward: float, next_observation: LocalObservation | None, done: bool) -> None:
        edge = next(candidate for candidate in observation.local_edges if candidate.edge_id == action)
        features = local_action_features(observation, edge)
        pre_activation = features @ self.hidden
        activation = np.maximum(0.0, pre_activation)
        prediction = float(activation @ self.output)
        future = 0.0 if done or next_observation is None else max((self.value(next_observation, candidate) for candidate in next_observation.local_edges), default=0.0)
        error = reward + self.discount * future - prediction
        old_output = self.output.copy()
        self.output += self.alpha * error * activation
        self.hidden += self.alpha * error * np.outer(features, old_output * (pre_activation > 0))

    def imitate(self, observation: LocalObservation, teacher_action: str, weight: float = 0.2) -> None:
        """Margin-style distillation from a full-information teacher action."""
        selected = next((edge for edge in observation.local_edges if edge.edge_id == teacher_action), None)
        if selected is None:
            return
        features = local_action_features(observation, selected)
        pre_activation = features @ self.hidden
        activation = np.maximum(0.0, pre_activation)
        alternatives = [self.value(observation, edge) for edge in observation.local_edges if edge.edge_id != teacher_action]
        error = max(0.0, 1.0 + max(alternatives, default=0.0) - float(activation @ self.output))
        if error == 0:
            return
        old_output = self.output.copy()
        self.output += self.alpha * weight * error * activation
        self.hidden += self.alpha * weight * error * np.outer(features, old_output * (pre_activation > 0))

    def train_episode(self, domain: TransportationDomain, epsilon: float = 0.1, max_steps: int = 32, reset: bool = True, teacher_actions: dict[str, tuple[str, ...]] | None = None) -> float:
        observation = domain.reset() if reset else domain.current_observation()
        total_reward = 0.0
        for _ in range(max_steps):
            if teacher_actions is not None and hasattr(domain, "teacher_next_action"):
                teacher_action = domain.teacher_next_action()
                if teacher_action is not None:
                    self.imitate(observation, teacher_action)
            elif teacher_actions is not None and hasattr(domain, "environment"):
                environment = domain.environment
                if environment.current is not None:
                    route = teacher_actions.get(environment.current.request_id, ())
                    leg = len(environment.held_flights)
                    if leg < len(route):
                        self.imitate(observation, route[leg])
            action = self.choose(observation, epsilon)
            next_observation, reward, done, _ = domain.step(action)
            if action is not None:
                self.update(observation, action, reward, next_observation, done)
            total_reward += reward
            if done:
                break
            if next_observation is None:
                break
            observation = next_observation
        return total_reward


class LocalGraphQStudent:
    """Local message-passing GNN with Q-learning and optional teacher imitation.

    Actions remain outgoing edges.  Each candidate receives its own encoded edge
    message plus permutation-invariant 1-hop and 2-hop neighbourhood messages;
    no node ID or domain label is an input.
    """

    def __init__(self, hidden_size: int = 24, alpha: float = 0.01, discount: float = 0.95, seed: int = 42) -> None:
        self.alpha, self.discount = alpha, discount
        self.rng = np.random.default_rng(seed)
        self.encoder = self.rng.normal(0, .1, (6, hidden_size))
        self.message = self.rng.normal(0, .1, (hidden_size * 3, hidden_size))
        self.output = self.rng.normal(0, .1, hidden_size)
        self._cached_observation: LocalObservation | None = None

    def _inputs(self, observation: LocalObservation) -> np.ndarray:
        """Per-candidate message inputs [own edge, 1-hop mean, 2-hop mean].

        The encoder is fixed (only message/output layers learn), so inputs are
        cached per observation and stay valid across updates.
        """
        if self._cached_observation is not observation:
            hidden_size = self.encoder.shape[1]
            encode = lambda items: np.maximum(0., np.array([item.features() for item in items]).reshape(-1, 6) @ self.encoder)
            local = encode(observation.local_edges)
            second = encode(observation.second_hop_edges) if observation.second_hop_edges else np.zeros((1, hidden_size))
            context = np.concatenate((local.mean(axis=0), second.mean(axis=0)))
            self._cached_inputs = np.hstack((local, np.tile(context, (len(local), 1))))
            self._cached_index = {edge.edge_id: index for index, edge in enumerate(observation.local_edges)}
            self._cached_observation = observation
        return self._cached_inputs

    def values(self, observation: LocalObservation) -> np.ndarray:
        if not observation.local_edges:
            return np.zeros(0)
        return np.maximum(0., self._inputs(observation) @ self.message) @ self.output

    def value(self, observation: LocalObservation, edge: LocalEdge) -> float:
        values = self.values(observation)
        return float(values[self._cached_index[edge.edge_id]])

    def choose(self, observation: LocalObservation, epsilon: float = 0.) -> str | None:
        if not observation.local_edges:
            return None
        if self.rng.random() < epsilon:
            return str(self.rng.choice([edge.edge_id for edge in observation.local_edges]))
        values = self.values(observation)
        return observation.local_edges[int(self.rng.choice(np.flatnonzero(values == values.max())))].edge_id

    def _learn(self, observation: LocalObservation, action: str, target: float, weight: float = 1.) -> None:
        message_input = self._inputs(observation)[self._cached_index[action]]
        hidden = np.maximum(0., message_input @ self.message)
        error = target - float(hidden @ self.output)
        old_output = self.output.copy()
        self.output += self.alpha * weight * error * hidden
        self.message += self.alpha * weight * error * np.outer(message_input, old_output * (hidden > 0))

    def update(self, observation: LocalObservation, action: str, reward: float, next_observation: LocalObservation | None, done: bool) -> None:
        future = 0. if done or next_observation is None or not next_observation.local_edges else float(self.values(next_observation).max())
        self._learn(observation, action, reward + self.discount * future)

    def imitate(self, observation: LocalObservation, teacher_action: str, weight: float = .2) -> None:
        if teacher_action not in {edge.edge_id for edge in observation.local_edges}:
            return
        values = self.values(observation)
        others = np.delete(values, self._cached_index[teacher_action])
        self._learn(observation, teacher_action, 1. + (others.max() if len(others) else 0.), weight)

    def distill(self, observation: LocalObservation, teacher_probs: dict[str, float], weight: float = .2, temperature: float = .1) -> None:
        """Soft-target distillation: one cross-entropy step from softmax(Q/T) toward the teacher distribution."""
        if not teacher_probs or not observation.local_edges:
            return
        values = self.values(observation)
        student = np.exp((values - values.max()) / temperature)
        student /= student.sum()
        teacher = np.array([teacher_probs.get(edge.edge_id, 0.) for edge in observation.local_edges])
        for edge, value, gradient in zip(observation.local_edges, values, (student - teacher) / temperature):
            self._learn(observation, edge.edge_id, value - gradient, weight)

    def guide(self, domain: TransportationDomain, observation: LocalObservation, guidance: str | None) -> None:
        """Apply teacher guidance from a domain that exposes a full-information teacher."""
        if guidance == "soft" and hasattr(domain, "teacher_action_distribution"):
            self.distill(observation, domain.teacher_action_distribution())
        elif guidance == "margin" and hasattr(domain, "teacher_next_action"):
            teacher_action = domain.teacher_next_action()
            if teacher_action is not None:
                self.imitate(observation, teacher_action)

    def train_episode(self, domain: TransportationDomain, epsilon: float = .1, max_steps: int = 32, reset: bool = True, teacher_actions: dict[str, tuple[str, ...]] | None = None, guidance: str | None = None) -> float:
        observation = domain.reset() if reset else domain.current_observation()
        total = 0.
        for _ in range(max_steps):
            if guidance is not None:
                self.guide(domain, observation, guidance)
            elif teacher_actions is not None and hasattr(domain, "teacher_next_action"):
                teacher_action = domain.teacher_next_action()
                if teacher_action is not None:
                    self.imitate(observation, teacher_action)
            elif teacher_actions is not None and hasattr(domain, "environment"):
                environment = domain.environment
                if environment.current is not None:
                    route = teacher_actions.get(environment.current.request_id, ())
                    leg = len(environment.held_flights)
                    if leg < len(route): self.imitate(observation, route[leg])
            action = self.choose(observation, epsilon)
            next_observation, reward, done, info = domain.step(action)
            if action is not None: self.update(observation, action, reward, next_observation, done or bool(info.get("request_done")))
            total += reward
            if done or next_observation is None: break
            observation = next_observation
        return total
