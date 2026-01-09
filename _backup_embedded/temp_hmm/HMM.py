import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pandas import DataFrame as DF
from tqdm import tqdm


def had_prod(A, B):
    """Compute the Hadamard product of two matrices."""
    # return np.multiply(A, B)
    # return np.exp(np.log(A) + np.log(B))

    # avoid zero values in A or B
    out = np.zeros_like(A)
    non_zero_mask = np.logical_and(A > 0, B > 0)
    out[non_zero_mask] = np.exp(np.log(A[non_zero_mask]) + np.log(B[non_zero_mask]))
    return out


def plot_heatmap(
    data, title, xLabel, yLabel, annot=False, fmt=".1f", cmap="viridis", show=True
):
    """Plot a heatmap of the data with the given title and axis labels using seaborn."""
    sns.heatmap(data, annot=annot, fmt=fmt, cmap=cmap)
    plt.title(title)
    plt.xlabel(xLabel)
    plt.ylabel(yLabel)
    if show:
        plt.show()
    return plt

def plot_likelihood(
    likelihood_list, title = "Log-Likelihood", show = True):
    plt.plot(likelihood_list)
    plt.show()
    return None



class HMM(object):
    """
    A class for implementing HMMs.

    Attributes
    ----------
    envShape : list
        A two element list specifying the shape of the environment
    states : list
        A list of states specified by their (x, y) coordinates
    observations : list
        A list specifying the sequence of observations
    transition_probs : numpy.ndarray
        An N x N array encoding the transition probabilities, where
        T[i,j] is the probability of transitioning from state i to state j.
        N is the total number of states (envShape[0]*envShape[1])
    emission_probs : numpy.ndarray
        An M x N array encoding the emission probabilities, where
        M[k,i] is the probability of observing k from state i.
    start_probs : numpy.ndarray
        An N x 1 array encoding the prior probabilities

    Methods
    -------
    train(observations)
        Estimates the HMM parameters using a set of observation sequences
    viterbi(observations)
        Implements the Viterbi algorithm on a given observation sequence
    setParams(T, M, pi)
        Sets the transition (T), emission (M), and prior (pi) distributions
    getParams
        Queries the transition (T), emission (M), and prior (pi) distributions
    sub2ind(i, j)
        Convert integer (i,j) coordinates to linear index.
    """

    def __init__(
        self,
        envShape,
        transition_probs=None,
        emission_probs=None,
        start_probs=None,
    ) -> None:
        """
        Initialize the class.

        Attributes
        ----------
        envShape : list
            A two element list specifying the shape of the environment
        transition_probs : numpy.ndarray, optional
            An N x N array encoding the transition probabilities, where
            transition_probs[i,j] is the probability of transitioning from state i to state j.
            N is the total number of states (envShape[0]*envShape[1])
        emission_probs : numpy.ndarray, optional
            An M x N array encoding the emission probabilities, where
            emission_probs[k,i] is the probability of observing k from state i.
        pi : numpy.ndarray, optional
            An N x 1 array encoding the prior probabilities
        """
        self.envShape = envShape
        self.num_states = envShape[0] * envShape[1]
        self.states = [i for i in range(envShape[0] * envShape[1])]

        if transition_probs is None:
            self._standard_transition_probs()
        else:
            self.transition_probs = transition_probs
        if emission_probs is None:
            self._standard_emission_probs()
        else:
            self.emission_probs = emission_probs
        if start_probs is None:
            self._standard_start_probs()
        else:
            self.start_probs = start_probs

        # print(self.emission_probs)
        # print(self.emission_probs.shape)

        # assert self.num_states == self.emission_probs.shape[1]
        self.state_map = self._generate_state_map(self.states)
        self.likelihoods = []

        return None

    def setParams(self, transition_probs, emission_probs, pi) -> None:
        """Set the transition, emission, and prior probabilities."""
        self.transition_probs = transition_probs
        self.emission_probs = emission_probs
        self.start_probs = pi
        return None

    def getParams(self):
        """Get the transition, emission, and prior probabilities."""
        return (self.transition_probs, self.emission_probs, self.start_probs)

    # Estimate the transition and observation likelihoods and the
    # prior over the initial state based upon training data
    def train(self, observations, max_num_iter=50):
        """
        Estimate HMM parameters from training data via Baum-Welch.

        Parameters
        ----------
        observations : list
            A list specifying a set of observation sequences
            where observations[i] denotes a distinct sequence

        max_num_iter : int
            Number of max iters that Baum Welch Will Train For
        """
        # Changing our observations to the encoding
        observations = [[self.obs2ind(ob) for ob in obs] for obs in observations]
        last_prob = float("inf")

        for iter in tqdm(range(max_num_iter)):
            # Initializing our new params
            new_trans_probs = np.zeros(self.transition_probs.shape)
            new_emission_probs = np.zeros(self.emission_probs.shape)
            new_start_prob = np.zeros(self.num_states)
            normaling_const = np.zeros(self.transition_probs.shape[0])
            
            
            for obs in observations:
                alpha, normalizing_constant_t = self.forward(obs)
                beta = self.backward(obs, normalizing_constant_t)

                gamma = self.computeGamma(alpha, beta)
                Xis = self.computeXis(alpha, beta, obs)

                new_start_prob += gamma[0]

                new_trans_probs += Xis.sum(axis=0)

                one_hot_encoding = self._one_hot_encode(
                    obs, self.emission_probs.shape[0]
                )

                new_emission_probs += one_hot_encoding.T @ gamma
                
                # print(gamma)

                normaling_const += gamma.sum(axis=0)

            

            self.start_probs = new_start_prob / len(observations)
            

            self.transition_probs = new_trans_probs / normaling_const.reshape(-1, 1)
            self.transition_probs = np.nan_to_num(self.transition_probs)

            self.emission_probs = new_emission_probs / normaling_const
            self.emission_probs = np.nan_to_num(self.emission_probs)

            # Check for convergence
            c_scales = [np.sum(np.log(self.forward(obs)[1])) for obs in observations]
            self.likelihoods.append(np.mean(c_scales))
            curr_prob = 0
            for c_scale in c_scales:
                curr_prob -= c_scale
            if (last_prob - curr_prob) > 0.001:
                last_prob = curr_prob
            else:
                print(f'Converged {(last_prob - curr_prob)}')
                break

        print(f"transition_probs: {DF(self.transition_probs)}")
        print(f"emission_probs: {DF(self.emission_probs)}")
        print(f"start_probs: {DF(self.start_probs)}")

        plot_heatmap(
            self.transition_probs,
            "s",
            "s",
            "s",
        )
        self.plot_likelihoods()
        
        return None

    def forward(self, obs):
        """
        Implement one forward step.

        Returns
        -------
        alpha : numpy.ndarray
            T x N array denoting the alpha at each time-step

        normalizing_constant_t : numpy.ndarray
            T x 1 array denoting the normalization constant
        """
        time = len(obs)
        alpha = np.zeros(
            (time, self.num_states),
        )
        normalizing_constant_t = np.zeros(time)

        alpha[0] = self.emission_probs[obs[0]] * self.start_probs.T
        normalizing_constant_t[0] = sum(alpha[0])
        alpha[0] = alpha[0] / normalizing_constant_t[0]

        for t in range(1, time):

            alpha[t] = had_prod(self.emission_probs[obs[t]], (
                self.transition_probs @ alpha[t - 1]
            ))
            normalizing_constant_t[t] = sum(alpha[t])
            alpha[t] = alpha[t] / normalizing_constant_t[t]

        return alpha, normalizing_constant_t
    
    def plot_likelihoods(self):
        plt.plot(self.likelihoods)
        plt.title('Log-Likelihood')
        plt.xlabel('Iterations')
        plt.show()

    def backward(self, obs, normalizing_constant_t):
        """
        Implement backward step.

        Returns
        -------
        beta : numpy.ndarray
            T x N array denoting the beta at each time-step for state j
        """
        time = len(obs)

        beta = np.zeros(
            (time, self.num_states),
        )

        beta[time - 1] = 1
        for t in range(time - 2, -1, -1):
            beta[t] = (
                self.transition_probs.T @ (had_prod(beta[t + 1], self.emission_probs[obs[t + 1]]))
            ) / normalizing_constant_t[t]

        return beta

    def computeGamma(self, alpha, beta, norm=None):
        """
        Compute P(X[t] | Z^T).

        Returns
        -------
        gamma : numpy.ndarray
            T x N array denoting the gamma at each time-step for state j
        """
        alphbeta = had_prod(alpha, beta)
        gamma = alphbeta / np.vstack(alphbeta.sum(axis=1))
        return gamma

    def computeXis(self, alpha, beta, obs):
        """
        Compute xi as an array comprised of each xi-xj pair.

        Returns
        -------
        Xis : numpy.ndarray
            (T-1) x N x N array denoting the Xis at each time-step for each transition (i,j)
        """

        Xis = np.einsum(
            "ti,tj,ji,tj -> tij",
            alpha[:-1],
            beta[1:],
            self.transition_probs,
            self.emission_probs[obs][1:],
        )
        Xis = Xis / Xis.sum(axis=(1, 2)).reshape(Xis.shape[0], 1, 1)

        return Xis
    
    def viterbi(self, observations):
        
        obs_map = self._generate_obs_map(observations)
        
        len_O = len(observations)
        
        trellis = np.zeros((self.num_states, len_O),)
        pointers = np.zeros((self.num_states, len_O),)
        
        trellis[:,0] = self.start_probs * self.emission_probs[obs_map[0]]
        
        for o in range(1,len_O):
            for s in range(self.num_states):
                k = np.argmax(trellis[:,o-1] * self.transition_probs[s,:].T * self.emission_probs[obs_map[o],s])
                # k = np.argmax(np.array([trellis[k, o-1] * self.transition_probs[s,k] * self.emission_probs[o,s] for k in range(self.num_states)]))
                trellis[s,o] = trellis[k, o-1] * self.transition_probs[s,k] * self.emission_probs[obs_map[o],s]
                pointers[s,o] = k 
                
        best_path = []
        k = np.argmax(trellis[:, len_O - 1])
        for o in range(len_O-1,-1,-1):
            best_path.insert(0,self.ind2sub(k))
            k = int(pointers[k,o])
            
        print(len(best_path))
        return best_path
        # big_K = np.einsum('ko,ks,os->kso',trellis[:,:-1], self.transition_probs.T, self.emission_probs[1:])
        # K = np.argmax(big_K, axis = 0)
        # trellis = max(big_K,axis = 0)
        # print(K)
        
        

    # def viterbi(self, observations):
    #     """
    #     Implement the Viterbi algorithm.

    #     Parameters
    #     ----------
    #     observations : list
    #         A list specifying the sequence of observations, where each o
    #         observation is a string (e.g., 'r')

    #     Returns
    #     -------
    #     states : list
    #         List of predicted sequence of states, each specified as (x, y) pair
    #     """
    #     # print("viterbi")
    #     # print(f"start probs: {self.start_probs}")
    #     # print(f"emission probs: {self.emission_probs}")
    #     obs_map = self._generate_obs_map(observations)

    #     # Find total states,observations
    #     num_observations = len(observations)
    #     num_states = self.num_states

    #     # initialize data
    #     # Path stores the state sequence giving maximum probability
    #     old_path = np.zeros((num_observations, num_states))
    #     new_path = np.zeros((num_observations, num_states))

    #     # Find initial delta
    #     # Map observation to an index
    #     # delta[s] stores the probability of most probable path ending in state 's'
    #     ob_ind = obs_map[0]
    #     self.emission_probs[ob_ind, :]
    #     delta = had_prod(np.transpose(self.emission_probs[ob_ind, :]), self.start_probs)
    #     delta = np.nan_to_num(delta / np.nansum(delta))

    #     # initialize path
    #     old_path[0, :] = [i for i in range(num_states)]

    #     # Find delta[t][x] for each state 'x' at the iteration 't'
    #     # delta[t][x] can be found using delta[t-1][x] and taking the maximum possible path
    #     for curr_t in range(1, num_observations):

    #         # Map observation to an index
    #         ob_ind = obs_map[curr_t]
    #         # Find temp and take max along each row to get delta
    #         temp = had_prod(delta, self.transition_probs.T)
    #         temp = had_prod(temp, self.emission_probs[ob_ind, :])

    #         # Update delta and scale it
    #         delta = np.nan_to_num(temp.max(axis=1).T / np.sum(delta))

    #         # Find state which is most probable using argmax
    #         # Convert to a list for easier processing
    #         max_temp = np.nan_to_num(np.ravel(temp.argmax(axis=1).T).tolist())

    #         # Update path
    #         for s in range(num_states):
    #             new_path[:curr_t, s] = old_path[0:curr_t, max_temp[s]]

    #         new_path[curr_t, :] = [i for i in range(num_states)]
    #         old_path = new_path.copy()

    #     # Find the state in last stage, giving maximum probability
    #     final_max = np.argmax(np.ravel(delta))
    #     best_path = old_path[:, final_max].tolist()
    #     best_path_map = [self.state_map[i] for i in best_path]

    #     best_tups = [self.ind2sub(i) for i in best_path_map]
    #     return best_tups

    def getLogStartProb(self, state):
        """Return the log probability of a particular state."""
        return np.log(self.start_probs[state])

    def getLogTransProb(self, fromState, toState):
        """Return the log probability associated with a state transition."""
        return np.log(self.transition_probs[toState, fromState])

    def getLogOutputProb(self, state, output):
        """Return the log probability of a state-dependent observation."""
        return np.log(self.emission_probs[output, state])

    def sub2ind(self, i, j):
        """Convert subscript (i,j) to linear index."""
        return self.envShape[1] * i + j

    def ind2sub(self, ind):
        """Convert linear index to subscript (i,j)."""
        return (ind // self.envShape[1], ind % self.envShape[1])

    def obs2ind(self, obs) -> int:
        """Convert observation string to linear index."""
        obsToInt = {"r": 0, "g": 1, "b": 2, "y": 3}
        return obsToInt[obs]

    def _generate_state_map(self, states):
        state_map = {}
        for i, o in enumerate(states):
            state_map[i] = o
        return state_map

    def _generate_obs_map(self, observations):
        return [self.obs2ind(obs) for obs in observations]

    def _standard_transition_probs(self):
        # Initial estimate of the transition function
        # where transition_probs[sub2ind(i',j'), sub2ind(i,j)] is the likelihood
        # of transitioning from (i,j) --> (i',j')
        self.transition_probs = np.zeros((self.num_states, self.num_states))

        # Self-transitions
        for i in range(self.num_states):
            self.transition_probs[i, i] = 0.2
        # Black rooms
        self.transition_probs[self.sub2ind(0, 0), self.sub2ind(0, 0)] = 1.0
        self.transition_probs[self.sub2ind(1, 1), self.sub2ind(1, 1)] = 1.0
        self.transition_probs[self.sub2ind(0, 3), self.sub2ind(0, 3)] = 1.0
        self.transition_probs[self.sub2ind(3, 2), self.sub2ind(3, 2)] = 1.0
        # (1, 0) -->
        self.transition_probs[self.sub2ind(2, 0), self.sub2ind(1, 0)] = 0.8
        # (2, 0) -->
        self.transition_probs[self.sub2ind(1, 0), self.sub2ind(2, 0)] = 0.8 / 3.0
        self.transition_probs[self.sub2ind(2, 1), self.sub2ind(2, 0)] = 0.8 / 3.0
        self.transition_probs[self.sub2ind(3, 0), self.sub2ind(2, 0)] = 0.8 / 3.0
        # (3, 0) -->
        self.transition_probs[self.sub2ind(2, 0), self.sub2ind(3, 0)] = 0.8 / 2.0
        self.transition_probs[self.sub2ind(3, 1), self.sub2ind(3, 0)] = 0.8 / 2.0
        # (0, 1) --> (0, 2)
        self.transition_probs[self.sub2ind(0, 2), self.sub2ind(0, 1)] = 0.8
        # (2, 1) -->
        self.transition_probs[self.sub2ind(2, 0), self.sub2ind(2, 1)] = 0.8 / 3.0
        self.transition_probs[self.sub2ind(3, 1), self.sub2ind(2, 1)] = 0.8 / 3.0
        self.transition_probs[self.sub2ind(2, 2), self.sub2ind(2, 1)] = 0.8 / 3.0
        # (3, 1) -->
        self.transition_probs[self.sub2ind(2, 1), self.sub2ind(3, 1)] = 0.8 / 2.0
        self.transition_probs[self.sub2ind(3, 0), self.sub2ind(3, 1)] = 0.8 / 2.0
        # (0, 2) -->
        self.transition_probs[self.sub2ind(0, 1), self.sub2ind(0, 2)] = 0.8 / 2.0
        self.transition_probs[self.sub2ind(1, 2), self.sub2ind(0, 2)] = 0.8 / 2.0
        # (1, 2) -->
        self.transition_probs[self.sub2ind(0, 2), self.sub2ind(1, 2)] = 0.8 / 3.0
        self.transition_probs[self.sub2ind(2, 2), self.sub2ind(1, 2)] = 0.8 / 3.0
        self.transition_probs[self.sub2ind(1, 3), self.sub2ind(1, 2)] = 0.8 / 3.0
        # (2, 2) -->
        self.transition_probs[self.sub2ind(1, 2), self.sub2ind(2, 2)] = 0.8 / 3.0
        self.transition_probs[self.sub2ind(2, 1), self.sub2ind(2, 2)] = 0.8 / 3.0
        self.transition_probs[self.sub2ind(2, 3), self.sub2ind(2, 2)] = 0.8 / 3.0
        # (1, 3) -->
        self.transition_probs[self.sub2ind(1, 2), self.sub2ind(1, 3)] = 0.8 / 2.0
        self.transition_probs[self.sub2ind(2, 3), self.sub2ind(1, 3)] = 0.8 / 2.0
        # (2, 3) -->
        self.transition_probs[self.sub2ind(1, 3), self.sub2ind(2, 3)] = 0.8 / 3.0
        self.transition_probs[self.sub2ind(3, 3), self.sub2ind(2, 3)] = 0.8 / 3.0
        self.transition_probs[self.sub2ind(2, 2), self.sub2ind(2, 3)] = 0.8 / 3.0
        # (3, 3) --> (2, 3)
        self.transition_probs[self.sub2ind(2, 3), self.sub2ind(3, 3)] = 0.8
        return None

    def _standard_emission_probs(self):
        # Initial estimates of emission likelihoods, where
        # emission_probs[k, sub2ind(i,j)]: likelihood of observation k from state (i, j)
        self.emission_probs = np.ones((4, 16)) * 0.1

        # Black states
        self.emission_probs[:, self.sub2ind(0, 0)] = 0.25
        self.emission_probs[:, self.sub2ind(1, 1)] = 0.25
        self.emission_probs[:, self.sub2ind(0, 3)] = 0.25
        self.emission_probs[:, self.sub2ind(3, 2)] = 0.25

        self.emission_probs[self.obs2ind("r"), self.sub2ind(0, 1)] = 0.7
        self.emission_probs[self.obs2ind("g"), self.sub2ind(0, 2)] = 0.7
        self.emission_probs[self.obs2ind("g"), self.sub2ind(1, 0)] = 0.7
        self.emission_probs[self.obs2ind("b"), self.sub2ind(1, 2)] = 0.7
        self.emission_probs[self.obs2ind("r"), self.sub2ind(1, 3)] = 0.7
        self.emission_probs[self.obs2ind("y"), self.sub2ind(2, 0)] = 0.7
        self.emission_probs[self.obs2ind("g"), self.sub2ind(2, 1)] = 0.7
        self.emission_probs[self.obs2ind("r"), self.sub2ind(2, 2)] = 0.7
        self.emission_probs[self.obs2ind("y"), self.sub2ind(2, 3)] = 0.7
        self.emission_probs[self.obs2ind("b"), self.sub2ind(3, 0)] = 0.7
        self.emission_probs[self.obs2ind("y"), self.sub2ind(3, 1)] = 0.7
        self.emission_probs[self.obs2ind("b"), self.sub2ind(3, 3)] = 0.7
        return None

    def _standard_start_probs(self):
        # Initialize estimates of prior probabilities where
        # start_probs[(i, j)] is the likelihood of starting in state (i, j)
        self.start_probs = np.ones((16, 1)) / 12
        self.start_probs[self.sub2ind(0, 0)] = 0.0
        self.start_probs[self.sub2ind(1, 1)] = 0.0
        self.start_probs[self.sub2ind(0, 3)] = 0.0
        self.start_probs[self.sub2ind(3, 2)] = 0.0
        return None

    def _one_hot_encode(self, seq, C):
        """
        Converts sequence of index observations into a one-hot-encoding

        Returns
        ------
        OHE : numpy.ndarray
            T x C array encoding seq
'
        """
        b = np.zeros((len(seq), C))
        b[np.arange(len(seq)), seq] = 1
        return b
