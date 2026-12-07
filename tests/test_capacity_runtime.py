import copy
import json
import numpy as np
import pytest
from transnet.domains import LocalEdge,LocalObservation
from transnet.local_policy import local_action_features
from transnet.capacity_study import (new_student,run_episode,save_training_state,restore_training_state)
from transnet.operational_resilience import Flight,PassengerRequest


def test_cached_features_are_identical_to_original_definition():
    edges=tuple(LocalEdge(str(i),"B",i/3,-i/4,.1*i,.2*i,True,i/3-1) for i in range(6))
    second=edges+edges
    obs=LocalObservation("A","D",edges,2,second_hop_edges=second)
    x=np.vstack([e.features() for e in edges]);y=np.vstack([e.features() for e in second])
    expected=np.concatenate((edges[0].features(),x.mean(0),x.max(0),y.mean(0),y.max(0)))
    assert np.array_equal(local_action_features(obs,edges[0]),expected)
    assert obs.neighborhood_context is obs.neighborhood_context
    assert not obs.local_feature_matrix.flags.writeable
    masked=obs.with_feature_mask((0,1))
    assert np.count_nonzero(masked.local_feature_matrix[:,:2])==0
    assert np.count_nonzero(masked.second_hop_feature_matrix[:,:2])==0
    assert np.array_equal(obs.local_feature_matrix,x)


def test_episode_resume_restores_weights_and_exploration_state(tmp_path):
    variant="mlp_guided_2hop"
    flights=[Flight("ab","A","B",0,30,4),Flight("ac","A","C",0,40,4),Flight("bc","B","C",80,120,4)]
    demand=[PassengerRequest("r","A","C",0)]
    student=new_student(variant,42)
    for _ in range(2):
        run_episode(flights,demand,variant,student,training=True,epsilon=.4)
    save_training_state(tmp_path,student,variant,42,10,1.,[{"episode":10}],"plan")
    restored,episode,best,history=restore_training_state(tmp_path,variant,42,"plan")
    assert episode==10 and best==1 and history==[{"episode":10}]
    for _ in range(3):
        run_episode(flights,demand,variant,student,training=True,epsilon=.4)
        run_episode(flights,demand,variant,restored,training=True,epsilon=.4)
    assert np.array_equal(student.hidden,restored.hidden)
    assert np.array_equal(student.output,restored.output)
    assert json.dumps(student.rng.bit_generator.state)==json.dumps(restored.rng.bit_generator.state)
    with pytest.raises(ValueError,match="mismatch"):
        restore_training_state(tmp_path,variant,42,"different")


def test_fast_individual_teacher_matches_full_enumeration():
    from transnet.operational_resilience import best_individual_itinerary,enumerate_itineraries
    import random
    for seed in range(30):
        rng=random.Random(seed);flights=[];outgoing={}
        for i in range(25):
            u,v=rng.sample(["A","B","C","D","E"],2);t=rng.randrange(0,500)
            flight=Flight(str(i),u,v,t,t+rng.randrange(10,120),rng.randrange(1,5))
            flights.append(flight);outgoing.setdefault(u,[]).append(flight)
        request=PassengerRequest("r","A","E",0,passengers=2)
        result=best_individual_itinerary(outgoing,request,max_legs=4)
        optimum=max([0]+[x.utility for x in enumerate_itineraries(flights,request,max_legs=4)])
        assert (result.utility if result else 0)==optimum


def test_fast_teacher_certifies_only_jointly_feasible_individual_optima():
    from transnet.operational_resilience import solve_global_teacher
    flights=[Flight("f","A","B",0,60,2)]
    requests=[PassengerRequest("r1","A","B",0),PassengerRequest("r2","A","B",0)]
    result=solve_global_teacher(flights,requests)
    assert result.is_optimal and result.objective_value==1880
    assert "certify" in result.solver_message
    constrained=solve_global_teacher([Flight("f","A","B",0,60,1)],requests)
    assert constrained.is_optimal and constrained.objective_value==940
