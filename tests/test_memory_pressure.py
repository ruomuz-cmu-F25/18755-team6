from transnet.memory_pressure import pressure_action,MIB,commit_headroom_bytes


def test_low_ram_with_ample_commit_does_not_interrupt_small_worker():
    assert pressure_action(350*MIB,400*MIB,8000*MIB,3000*MIB,600*MIB) is None


def test_actual_commit_exhaustion_still_protects_system():
    assert pressure_action(350*MIB,400*MIB,128*MIB,3000*MIB,600*MIB)=='Critical system commit reserve'
    assert pressure_action(350*MIB,400*MIB,700*MIB,3000*MIB,600*MIB)=='request_pause'


def test_worker_growth_is_bounded_even_when_system_has_headroom():
    assert pressure_action(4000*MIB,8000*MIB,12000*MIB,3000*MIB,600*MIB)=='Experiment memory limit exceeded'


def test_unavailable_commit_metrics_fall_back_to_existing_ram_guard():
    assert pressure_action(350*MIB,400*MIB,None,3000*MIB,600*MIB)=='request_pause'


def test_strict_ram_mode_remains_available_for_guard_integration_test():
    assert pressure_action(350*MIB,400*MIB,8000*MIB,3000*MIB,600*MIB,True)=='request_pause'


def test_commit_measurement_is_nonnegative_when_available():
    value=commit_headroom_bytes()
    assert value is None or value>=0
