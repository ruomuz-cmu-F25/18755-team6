"""Small shared Q MLP with candidate-specific visible continuations."""
import numpy as np


class CapacityMLP:
    def __init__(self,hidden_size=24,alpha=.001,discount=1.,seed=42):
        self.alpha,self.discount=alpha,discount
        self.rng=np.random.default_rng(seed)
        self.hidden=self.rng.normal(0.,.1,(30,hidden_size))
        self.output=self.rng.normal(0.,.1,hidden_size)
        self.hidden_bias=np.zeros(hidden_size)
        self.output_bias=0.

    def values(self,observation):
        features=observation.action_feature_matrix
        return np.maximum(0.,features@self.hidden+self.hidden_bias)@self.output+self.output_bias

    def value(self,observation,edge):
        i=next(i for i,e in enumerate(observation.local_edges) if e.edge_id==edge.edge_id)
        features=observation.action_feature_matrix[i]
        return float(np.maximum(0.,features@self.hidden+self.hidden_bias)@self.output+self.output_bias)

    def choose(self,observation,epsilon=0.):
        if self.rng.random()<epsilon:
            i=int(self.rng.integers(len(observation.local_edges)))
        else:
            values=self.values(observation)
            i=int(self.rng.choice(np.flatnonzero(values==values.max())))
        return observation.local_edges[i].edge_id

    def _gradient(self,features,error,weight=1.):
        before=features@self.hidden+self.hidden_bias
        activation=np.maximum(0.,before)
        old_output=self.output.copy()
        self.output+=self.alpha*weight*error*activation
        hidden_error=error*old_output*(before>0)
        self.hidden+=self.alpha*weight*np.outer(features,hidden_error)
        self.hidden_bias+=self.alpha*weight*hidden_error
        self.output_bias+=self.alpha*weight*error

    def update(self,observation,action,reward,next_observation,done):
        i=next(i for i,e in enumerate(observation.local_edges) if e.edge_id==action)
        features=observation.action_feature_matrix[i]
        future=0. if done else float(self.values(next_observation).max())
        prediction=float(np.maximum(0.,features@self.hidden+self.hidden_bias)@self.output+self.output_bias)
        self._gradient(features,reward+self.discount*future-prediction)

    def imitate(self,observation,teacher_action,weight=.2):
        # Cross-entropy on the current source teacher action; no ranking
        # information exists when only one action is available.
        if len(observation.local_edges)<2:return
        i=next(i for i,e in enumerate(observation.local_edges) if e.edge_id==teacher_action)
        features=observation.action_feature_matrix
        before=features@self.hidden+self.hidden_bias
        activation=np.maximum(0.,before)
        logits=activation@self.output+self.output_bias
        probabilities=np.exp(logits-logits.max());probabilities/=probabilities.sum()
        error=-probabilities;error[i]+=1.
        hidden_error=error[:,None]*self.output[None,:]*(before>0)
        self.output+=self.alpha*weight*(activation.T@error)
        self.hidden+=self.alpha*weight*(features.T@hidden_error)
        self.hidden_bias+=self.alpha*weight*hidden_error.sum(0)
        # A shared output intercept cancels from softmax, so CE leaves it fixed.
