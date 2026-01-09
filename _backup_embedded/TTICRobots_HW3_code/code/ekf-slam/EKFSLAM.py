import numpy as np
import matplotlib.pyplot as plt
from Renderer import Renderer
from Visualization import Visualization

class EKFSLAM(object):
    """A class for implementing EKF-based SLAM

        Attributes
        ----------
        mu :           The mean vector (numpy.array)
        Sigma :        The covariance matrix (numpy.array)
        R :            The process model covariance matrix (numpy.array)
        Q :            The measurement model covariance matrix (numpy.array)
        XGT :          Array of ground-truth poses (optional, may be None) (numpy.array)
        MGT :          Ground-truth map (optional, may be None)

        Methods
        -------
        prediction :   Perform the prediction step
        update :       Perform the measurement update step
        augmentState : Add a new landmark(s) to the state
        run :          Main EKF-SLAM loop
        render :       Render the filter
    """

    def __init__(self, mu, Sigma, R, Q, XGT = None, MGT = None):
        """Initialize the class

            Args
            ----------
            mu :           The initial mean vector (numpy.array)
            Sigma :        The initial covariance matrix (numpy.array)
            R :            The process model covariance matrix (numpy.array)
            Q :            The measurement model covariance matrix (numpy.array)
            XGT :          Array of ground-truth poses (optional, may be None) (numpy.array)
            MGT :          Ground-truth map (optional, may be None)
        """
        self.mu = mu
        self.Sigma = Sigma
        self.R = R
        self.Q = Q

        self.XGT = XGT
        self.MGT = MGT

        if (self.XGT is not None and self.MGT is not None):
            xmin = min(np.amin(XGT[1, :]) - 2, np.amin(MGT[1, :]) - 2)
            xmax = min(np.amax(XGT[1, :]) + 2, np.amax(MGT[1, :]) + 2)
            ymin = min(np.amin(XGT[2, :]) - 2, np.amin(MGT[2, :]) - 2)
            ymax = min(np.amax(XGT[2, :]) + 2, np.amax(MGT[2, :]) + 2)
            xLim = np.array((xmin, xmax))
            yLim = np.array((ymin, ymax))
        else:
            xLim = np.array((-8.0, 8.0))
            yLim = np.array((-8.0, 8.0))

        self.renderer = Renderer(xLim, yLim, 3, 'red', 'green')

        # Draws the ground-truth map
        if self.MGT is not None:
            self.renderer.drawMap(self.MGT)
            
        self.mu_bar = self.mu
        self.Sigma_bar = self.Sigma
        
        self.mu_rec = self.mu # most recent prediction
        self.Sigma_rec = self.mu


        # You may find it useful to keep a dictionary that maps a feature ID
        # to the corresponding index in the mean vector and covariance matrix
        self.mapLUT = {}
        
    def _f_function(self, u):
        x_t_pred = self.mu[0] + (u[0]) * np.cos(self.mu[2])
        y_t_pred = self.mu[1] + (u[0]) * np.sin(self.mu[2])
        theta_t_pred = self.angleWrap(self.mu[2] + u[1])
        res = np.array([x_t_pred, y_t_pred, theta_t_pred])
        return res
    
    def _F_Jacobian(self, u):
        return np.array([
            [1, 0, -1 * (u[0]) * np.cos(self.mu[2])],
            [0, 1, (u[0]) * np.sin(self.mu[2])],
            [0, 0, 1]
        ])
        
    def _R_padded(self):
        # return np.array([
        #     [self.R[0,0], self.R[0,0], self.R[0,1]],
        #     [self.R[0,0], self.R[0,0], self.R[0,1]],
        #     [self.R[0,1], self.R[0,1], self.R[1,1]]
        # ])
        noise_jac = np.array([
            [np.cos(self.mu[2]), 0],
            [np.sin(self.mu[2]), 0],
            [0, 1]
        ])
        return noise_jac @ self.R @ noise_jac.T
        
    def _h_function(self, x, m):
        A = np.array([
            [np.cos(x[2]), np.sin(x[2])],
            [-np.sin(x[2]), np.cos(x[2])]
        ])
        
        return A @ (m - x[:2])
        
    def _H_Jacobian(self, mu, m):
        sintheta = np.sin(mu[2])
        costheta = np.cos(mu[2])
        deltx = (m[0] - mu[0])
        delty = (m[1] - mu[1])
        return np.array([
            [-costheta, -sintheta, -sintheta * deltx + costheta*delty, costheta, sintheta],
            [sintheta, -costheta, -costheta*deltx - sintheta * delty, -sintheta, costheta]
        ])
        
    def _pad_H(self, H, idx):
        """Pads H_t (2x5) such that the entries are at corresponding pose and map

        Args:
            H (numpy.array): 2x5 Jacobian matrix
            idx (int): describes index of map location in mu and Sigma
        """
        # 2xN matrix
        res_matrix = np.zeros(shape=(2,self.mu.shape[0]))
        res_matrix[:,:3] = H[:, :3]
        res_matrix[:, idx:idx+2] = H[:, 3:]
        return res_matrix
    
    def _g_function(self, x, z):
        return np.array([
            np.cos(x[2]) * z[0] - np.sin(x[2]) * z[1] + x[0],
            np.sin(x[2]) * z[0] + np.cos(x[2]) * z[1] + x[1]
        ])
        
    def _G_Jacobian(self, x, z_plus):
        return np.array([
            [1, 0, -np.sin(x[2]) * z_plus[0] - np.cos(x[2]) * z_plus[1]],
            [0, 1, np.cos(x[2]) * z_plus[0] - np.sin(x[2]) * z_plus[1]]
        ])
        
    def _pad_G(self, G):
        res_matrix = np.zeros(shape = (2, self.mu.shape[0]))
        res_matrix[:,:3] = G 
        return res_matrix
    
    def setMostRecent(self, mu, Sigma):
        self.mu_rec = mu 
        self.Sigma_rec = Sigma
        

    def prediction(self, u):
        """Perform the prediction step to determine the mean and covariance
           of the posterior belief given the current estimate for the mean
           and covariance, the control data, and the process model

            Args
            ----------
            u :  The forward distance and change in heading (numpy.array)
        """
        
        # Compute mu_bar
        f_res = self._f_function(u)
        self.mu_bar = np.concatenate([f_res, self.mu[3:]])
        self.mu_bar[2] = self.angleWrap(self.mu_bar[2])
        
        # Compute Sigma_bar
        F_Jacob = self._F_Jacobian(u)
        R_pad = self._R_padded()
        self.Sigma_bar = np.block([
            [F_Jacob @ self.Sigma[:3,:3] @ F_Jacob.T + R_pad, F_Jacob @ self.Sigma[:3, 3:]],
            [self.Sigma[3:, :3] @ F_Jacob.T, self.Sigma[3:, 3:]]
        ])
        
        self.setMostRecent(self.mu_bar, self.Sigma_bar)
    
        
        

    def update(self, z, id):
        """Perform the measurement update step to compute the posterior
           belief given the predictive posterior (mean and covariance) and
           the measurement data

            Args
            ----------
            z :  The Cartesian coordinates of the landmark
                 in the robot's reference frame (numpy.array)
            id : The ID of the observed landmark (int)
        """
        # TODO check to see if mu t-1 or newest mu estimate
        idx = self.mapLUT[id]
        
        m = [self.mu[idx], self.mu[idx+1]]
        # Compute Jacobian about the previous mu and map estimate
        H_Jac = self._H_Jacobian(self.mu, m)
        H_Jac = self._pad_H(H_Jac, idx)
        
        # Compute Kalman Gain
        K_t = self.Sigma_bar @ H_Jac.T \
            @ np.linalg.inv(H_Jac @ self.Sigma_bar @ H_Jac.T + self.Q)
            
        # Update estimate with measuremnet
        self.mu = self.mu_bar + K_t @ (z - self._h_function(self.mu_bar, m))
        self.mu[2] = self.angleWrap(self.mu[2])
        
        
        # Compute error covariance
        self.Sigma = (np.identity(self.Sigma.shape[0]) - (K_t @ H_Jac)) @ self.Sigma_bar
        
        self.mu_bar = self.mu 
        self.Sigma_bar = self.Sigma
        
        self.setMostRecent(self.mu, self.Sigma)
        
        

    def augmentState(self, z, id):
        """Augment the state vector to include the new landmark

            Args
            ----------
            z :  The Cartesian coordinates of the landmark
                 in the robot's reference frame (numpy.array)
            id : The ID of the observed landmark
        """
        # Add to lookup dictionary
        self.mapLUT[id] = self.mu_rec.shape[0]
        
        x_hat = self.mu_rec[:3]
        m_plus = self._g_function(x_hat, z)
        
        # Augment the state vector
        mu_plus = np.concatenate([self.mu_rec, m_plus])
        
        G_Jac = self._G_Jacobian(x_hat, z)
        G_Jac = self._pad_G(G_Jac)
        
        # Augment the error matrix
        Sigma_plus = np.block([
            [self.Sigma_rec, self.Sigma_rec @ G_Jac.T],
            [G_Jac @ self.Sigma_rec, G_Jac @ self.Sigma_rec @ G_Jac.T + self.Q]
        ])
        
        self.mu = mu_plus 
        self.Sigma = Sigma_plus
        
        self.setMostRecent(self.mu, self.Sigma)
        
    def prettyPrintPos(self):
        print(f'(x = {self.mu[0]}, y = {self.mu[1]}, theta = {self.mu[2] * 360 / (2*np.pi)}')

    def angleWrap(self, theta):
        """Ensure that a given angle is in the interval (-pi, pi)."""
        while theta < -np.pi:
            theta = theta + 2*np.pi

        while theta > np.pi:
            theta = theta - 2*np.pi

        return theta

    def run(self, U, Z):
        """The main loop of EKF-based SLAM

            Args
            ----------
            U :   Array of control inputs, one column per time step (numpy.array)
            Z :   Array of landmark observations in which each column
                  [t; id; x; y] denotes a separate measurement and is
                  represented by the time step (t), feature id (id),
                  and the observed (x, y) position relative to the robot
        """
        print(Z.shape)
        print(U.shape)
        
        mu_trajectory = []
        
        
        
        for t in range(np.size(U, 1)):
            
            u = U[1:,t]
            
            
            Zt = Z[:, Z[0] == t]
            print(Zt)
            
            self.prediction(u)
            augment_idxs = []
            
            if Zt.shape[1] == 0 and t != 0:
            # if True:
                self.mu = self.mu_rec 
                self.Sigma = self.Sigma_rec
            
            for j in range(Zt.shape[1]): # Iterate through all observations
                
                # We update only first 
                id = str(int(Zt[1,j]))
                if id in self.mapLUT:
                    # If seen landmark, we update our metrics
                    z = Zt[[2,3], j]
                    self.update(z, id)
                    
                else:
                    # We new landmark, we set aside to augment later
                    augment_idxs.append(j)
                    
            
            # For each of the unseen landmarks, we augment our state
            for j in augment_idxs:
                
                id = str(int(Zt[1,j]))
                z = Zt[[2,3], j]
                
                self.augmentState(z, id)
            mu_trajectory.append(self.mu[:3])
            
            # self.renderer.render(self.mu, self.Sigma, self.XGT[1:4, t], Zt, self.mapLUT)
                
        self.renderer.render(self.mu, self.Sigma, self.XGT[1:4, t], Zt, self.mapLUT)
        plt.savefig('Final_Pos_large_noise_ekf')
        
        mu_trajectory = np.array(mu_trajectory).T
        self.renderer.drawTrajectory(mu_trajectory,  self.XGT[1:4])
        plt.savefig('trajectory_large_noise_ekf')
            
            
                
            
        
        # You may want to call the visualization function between filter steps where
        #       self.XGT[1:4, t] is the column of XGT containing the pose the current iteration
        #       Zt are the columns in Z for the current iteration
        #       self.mapLUT is a dictionary where the landmark IDs are the keys
        #                   and the index in mu is the value
        #
        
