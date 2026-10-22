# Operational resilience approach

## Question

After an airport disruption, how much passenger service can be preserved by a
global capacity-aware recovery policy, and how much of that performance can a
policy with only local observations retain?

## Operational state and disruption

- A flight is a directed, time-stamped resource with an origin, destination,
  scheduled departure and arrival, aircraft tail, and sellable seats.
- An airport failure cancels every flight arriving at or departing from that
  airport during the disruption window.
- An exogenous delay first affects selected flights. Delay then propagates along
  chronological rotations of the same aircraft tail, respecting a configurable
  minimum turnaround time.
- Passenger requests have an origin, destination, earliest departure, party
  size, and value of service. DB1B supplies aggregate OD demand; converting it
  into departure-time requests is an explicit modelling step, not an observed
  fact.

## Teacher: exact global recovery oracle

For every request, enumerate all loop-free, time-feasible itineraries with a
minimum connection time and a maximum number of legs. The teacher solves a
binary integer program:

`max sum(request itinerary utility * chosen itinerary)`

subject to: at most one itinerary per request; and, for every flight, total
assigned passengers do not exceed its remaining seats. Utility rewards served
passengers and penalizes elapsed travel time and connections.

`solve_global_teacher` uses SciPy's mixed-integer solver. A teacher label is
called optimal only if the solver returns an optimal status. The guarantee is
relative to this fixed timetable, candidate itinerary set, capacity values, and
utility function. It does not claim global optimality for unconstrained airline
operations, aircraft repositioning, crew scheduling, or demand generation.

## Student: partial-information policy

The final student policy acts sequentially for each disrupted request. Its
observation is limited to the passenger's current airport/time/destination and
locally visible departing flights with their remaining seats and local delay
state. It does not observe future requests, full-network capacities, or the
teacher assignment. Its action is a next flight or an explicit no-service
choice. One episode processes a batch of demand requests and updates remaining
flight seats after every accepted assignment.

Training must mix random and targeted failures, delay seeds, demand draws, and
airport subsets. Evaluation must use held-out seeds and report teacher, local
RL student, and a non-learning local greedy baseline using identical episodes.

The implemented first student is a feature-based linear Q learner rather than a
GNN. Its features exclude airport IDs and global graph state, so it can reuse
the same action scorer over different local flight options; this is a stronger
baseline than the previous airport-ID Q table, but cross-network generalization
still must be demonstrated empirically.

## Required metrics

- served passengers and service rate;
- unserved demand;
- mean arrival delay and excess travel time;
- cancelled flights and propagated-delay minutes;
- seat utilization and recovery cost;
- student-to-teacher objective ratio, including confidence intervals over held-
  out episodes.

## Formal training protocol

The checked-in configuration in `configs/operational_training.json` defines the
formal run: 100,000 demand-weighted episodes over disjoint Q2 train,
validation, and test dates; 150 requests per episode; balanced random and
targeted airport failures; evaluation every 2,000 episodes; and checkpoints.
The short daily experiments are pipeline checks only and must not be substituted
for this protocol.

## Data status

The repository has BTS on-time flight times, cancellations, delays, and tail
numbers, plus DB1B OD demand. It does not yet have aligned T-100 `Seats` data.
Until those seats are loaded, no operational experiment may claim real seat-
capacity results; the current flight-count network analysis remains preliminary.
