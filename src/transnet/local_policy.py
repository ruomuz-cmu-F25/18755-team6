"""Domain-neutral local-neighborhood reinforcement-learning students."""
from __future__ import annotations

import numpy as np

from .domains import LocalEdge, LocalObservation, TransportationDomain


def local_action_features(observation: LocalObservation, edge: LocalEdge) -> np.ndarray:
    """Candidate edge plus permutation-invariant 1-hop neighbourhood summaries."""
    return np.concatenate((edge.features(), observation.neighborhood_context))


class LocalFeaturePolicy:
    """Small shared linear scorer retained as a transparent baseline."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.weights = np.zeros(30, dtype=float)

    def choose(self, observation: LocalObservation, epsilon: float = 0.0) -> str | None:
        """Epsilon-greedy choice by a linear score w . features(candidate edge, context)."""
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
        """Q value of one candidate edge: 30 features -> ReLU hidden layer -> scalar."""
        features = local_action_features(observation, edge)
        if self.hidden.shape[0] != len(features):
            raise ValueError(f"Incompatible legacy checkpoint: expected {len(features)} input features, got {self.hidden.shape[0]}. Retrain with the current schema.")
        hidden = np.maximum(0.0, features @ self.hidden)
        return float(hidden @ self.output)

    def choose(self, observation: LocalObservation, epsilon: float = 0.0) -> str | None:
        """Epsilon-greedy over candidate edges; ties break uniformly at random."""
        if not observation.local_edges:
            return None
        if self.rng.random() < epsilon:
            return str(self.rng.choice([edge.edge_id for edge in observation.local_edges]))
        values = np.array([self.value(observation, edge) for edge in observation.local_edges])
        return observation.local_edges[int(self.rng.choice(np.flatnonzero(values == values.max())))].edge_id

    def update(self, observation: LocalObservation, action: str, reward: float, next_observation: LocalObservation | None, done: bool) -> None:
        """One semi-gradient Q-learning step on the chosen edge.

        Target = reward + discount x max next Q (0 when done). Both layers are updated
        by backpropagating the TD error through the ReLU.
        """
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
        """Run one episode, optionally imitating the teacher before each step.

        If the domain exposes ``teacher_next_action`` that label is used; otherwise,
        for the airline adapter, the next leg of the teacher route in
        ``teacher_actions`` is used. Returns the total reward.
        """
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
        self._cached_context: tuple[np.ndarray, np.ndarray] | None = None

    def _hidden(self, observation: LocalObservation, edge: LocalEdge) -> tuple[np.ndarray, np.ndarray]:
        """Message-passing forward pass for one candidate edge.

        Encode every visible edge with a shared ReLU layer, mean-pool the 1-hop and
        2-hop encodings (cached per observation), concatenate them with the candidate's
        encoding and apply the message layer. Returns (hidden, message_input).
        """
        encode = lambda item: np.maximum(0., item.features() @ self.encoder)
        if self._cached_observation is not observation:
            local = np.maximum(0., observation.local_feature_matrix @ self.encoder)
            second = (np.maximum(0., observation.second_hop_feature_matrix @ self.encoder)
                      if observation.second_hop_edges else np.zeros((1, self.encoder.shape[1])))
            self._cached_context = (local.mean(axis=0), second.mean(axis=0))
            self._cached_observation = observation
        local_mean, second_mean = self._cached_context
        message_input = np.concatenate((encode(edge), local_mean, second_mean))
        return np.maximum(0., message_input @ self.message), message_input

    def value(self, observation: LocalObservation, edge: LocalEdge) -> float:
        """Q value of one candidate edge from the message-passing hidden state."""
        hidden, _ = self._hidden(observation, edge)
        return float(hidden @ self.output)

    def choose(self, observation: LocalObservation, epsilon: float = 0.) -> str | None:
        """Epsilon-greedy over candidate edges; ties break uniformly at random."""
        if not observation.local_edges:
            return None
        if self.rng.random() < epsilon:
            return str(self.rng.choice([edge.edge_id for edge in observation.local_edges]))
        values = np.array([self.value(observation, edge) for edge in observation.local_edges])
        return observation.local_edges[int(self.rng.choice(np.flatnonzero(values == values.max())))].edge_id

    def _learn(self, observation: LocalObservation, action: str, target: float, weight: float = 1.) -> None:
        """Gradient step moving Q(observation, action) toward ``target``.

        Updates output, message and encoder weights; the encoder gradient flows through
        the candidate encoding and both pooled contexts. Clears the context cache.
        """
        edge = next(candidate for candidate in observation.local_edges if candidate.edge_id == action)
        hidden, message_input = self._hidden(observation, edge)
        prediction = float(hidden @ self.output)
        error = target - prediction
        old_output = self.output.copy()
        old_message = self.message.copy()
        gradient = old_output * (hidden > 0)
        encoded_gradient = old_message @ gradient
        size = self.encoder.shape[1]
        encoder_gradient = np.zeros_like(self.encoder)
        # Backpropagate through the candidate and both pooled contexts. The
        # previous implementation left the encoder fixed at random weights.
        def add_encoder_gradient(item, upstream):
            values = item.features()
            return np.outer(values, upstream * (values @ self.encoder > 0))
        encoder_gradient += add_encoder_gradient(edge, encoded_gradient[:size])
        local = observation.local_feature_matrix
        encoder_gradient += local.T @ ((local @ self.encoder > 0) * (encoded_gradient[size:2 * size] / len(local)))
        second = observation.second_hop_feature_matrix
        if len(second):
            encoder_gradient += second.T @ ((second @ self.encoder > 0) * (encoded_gradient[2 * size:] / len(second)))
        scale = self.alpha * weight * error
        self.output += scale * hidden
        self.message += scale * np.outer(message_input, gradient)
        self.encoder += scale * encoder_gradient
        self._cached_observation = None

    def update(self, observation: LocalObservation, action: str, reward: float, next_observation: LocalObservation | None, done: bool) -> None:
        """Q-learning step with target reward + discount x max next Q."""
        future = 0. if done or next_observation is None else max((self.value(next_observation, edge) for edge in next_observation.local_edges), default=0.)
        self._learn(observation, action, reward + self.discount * future)

    def imitate(self, observation: LocalObservation, teacher_action: str, weight: float = .2) -> None:
        """Margin imitation: push the teacher's edge 1 above the best alternative."""
        selected = next((edge for edge in observation.local_edges if edge.edge_id == teacher_action), None)
        if selected is None:
            return
        margin_target = 1. + max((self.value(observation, edge) for edge in observation.local_edges if edge.edge_id != teacher_action), default=0.)
        self._learn(observation, teacher_action, margin_target, weight)

    def train_episode(self, domain: TransportationDomain, epsilon: float = .1, max_steps: int = 32, reset: bool = True, teacher_actions: dict[str, tuple[str, ...]] | None = None) -> float:
        """Same episode loop as LocalNeighborhoodQStudent.train_episode."""
        observation = domain.reset() if reset else domain.current_observation()
        total = 0.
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
                    if leg < len(route): self.imitate(observation, route[leg])
            action = self.choose(observation, epsilon)
            next_observation, reward, done, _ = domain.step(action)
            if action is not None: self.update(observation, action, reward, next_observation, done)
            total += reward
            if done or next_observation is None: break
            observation = next_observation
        return total
