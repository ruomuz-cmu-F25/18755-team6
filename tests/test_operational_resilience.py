from transnet.operational_resilience import (
    Flight,
    LocalLinearQStudent,
    PassengerRequest,
    SequentialFlightReroutingEnv,
    apply_airport_failure,
    apply_route_failure,
    enumerate_itineraries,
    propagate_tail_delays,
    recover_disrupted_schedule,
    solve_global_teacher,
)


def test_global_teacher_is_optimal_for_capacity_contention():
    flights = [Flight("F1", "A", "B", 60, 120, seats=1)]
    requests = [
        PassengerRequest("low", "A", "B", 0, service_value=100),
        PassengerRequest("high", "A", "B", 0, service_value=200),
    ]
    solution = solve_global_teacher(flights, requests)
    assert solution.is_optimal
    assert solution.assignments["high"] is not None
    assert solution.assignments["low"] is None


def test_airport_failure_and_tail_delay_propagation():
    flights = [
        Flight("F1", "A", "B", 60, 120, 10, tail_number="N1"),
        Flight("F2", "B", "C", 150, 210, 10, tail_number="N1"),
    ]
    delayed = {flight.flight_id: flight for flight in propagate_tail_delays(flights, {"F1": 80}, minimum_turnaround=45)}
    assert delayed["F2"].scheduled_departure == 245
    assert delayed["F1"].delay_minutes == 80
    assert delayed["F2"].delay_minutes == 95
    assert apply_airport_failure(flights, {"B"})[0].cancelled


def test_tail_delay_updates_a_flight_without_a_tail_number():
    delayed = propagate_tail_delays([Flight("F1", "A", "B", 60, 120, 10)], {"F1": 30})
    assert delayed[0].scheduled_departure == 90
    assert delayed[0].delay_minutes == 30


def test_independent_route_failure_cancels_only_selected_directed_route():
    flights = [
        Flight("F1", "A", "B", 60, 120, 10),
        Flight("F2", "B", "A", 60, 120, 10),
    ]
    disrupted = {flight.flight_id: flight for flight in apply_route_failure(flights, {("A", "B")})}
    assert disrupted["F1"].cancelled
    assert not disrupted["F2"].cancelled


def test_recovery_controller_enforces_airport_slot_capacity():
    flights = [Flight("F1", "A", "B", 60, 120, 10), Flight("F2", "A", "C", 65, 125, 10)]
    recovered = {flight.flight_id: flight for flight in recover_disrupted_schedule(flights, departure_slots_per_hour=1)}
    assert recovered["F2"].scheduled_departure == 120


def test_local_student_trains_on_multi_request_capacity_episode():
    flights = [
        Flight("direct", "A", "C", 60, 120, seats=1),
        Flight("leg1", "A", "B", 60, 90, seats=2),
        Flight("leg2", "B", "C", 140, 180, seats=2),
    ]
    requests = [PassengerRequest("r1", "A", "C", 0), PassengerRequest("r2", "A", "C", 0)]
    environment = SequentialFlightReroutingEnv(flights, requests)
    student = LocalLinearQStudent(seed=7)
    student.train(environment, episodes=30)
    assert isinstance(student.evaluate(environment), float)


def test_sequential_rewards_match_teacher_itinerary_utility():
    flights = [Flight("F1", "A", "B", 60, 120, 2), Flight("F2", "B", "C", 170, 230, 2)]
    request = PassengerRequest("r", "A", "C", 0)
    environment = SequentialFlightReroutingEnv(flights, [request])
    environment.reset()
    first, _, _ = environment.step("F1")
    second, _, _ = environment.step("F2")
    expected = enumerate_itineraries(flights, request)[0].utility
    assert first + second == expected
