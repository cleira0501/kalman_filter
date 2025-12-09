import numpy as np

class KalmanFilter:

    def __init__(self, F, H, Q, R, P0, x0):
        """
        F : state transition matrix (in perfect world)
        H : measurement matrix (0 for not measurable 1 being measurable)
        Q : process noise covariance
        R : measurement/sensor noise covariance
        P0: initial estimate covariance (error/uncertainty in estimate)
        x0: initial state estimate
        """
        self.F = F
        self.H = H
        self.Q = Q
        self.R = R
        self.P = P0
        self.x = x0
        
    def kalman_predict(self, x, P, F, Q):
        """
        prediction step
        
        x: current state
        P: error/uncertainty in estimate
        F: state transition matrix
        Q: process noise
        """
        # State prediction of th enext time step
        # when the world is perfect
        x_pred = F @ x

        # Covariance/uncertainty prediction
        # FPF^T projects the existing uncertainty through the state-transition model
        P_pred = F @ P @ F.T + Q

        return x_pred, P_pred


    def kalman_update(self, x_pred, P_pred, z, H, R):
        """
        update step
        
        x_pred: predicted state from prediction step
        P_pred: predicted error/uncertainty in estimate
        z: actual measurement data
        H: what is measuable what isn't
        R: sensor uncertainty
        """

        # Predicted measurement, predicted state but only what can be measured
        z_pred = H @ x_pred

        # Measurement residual, aka the innovation
        y = z - z_pred  # difference between real measurmenet and predicted measurement
    
        # Innovation covariance
        # total error = predicted error in estimate + error in sensor
        S = H @ P_pred @ H.T + R

        # Kalman gain
        # predicted error/total error
        K = P_pred @ H.T @ np.linalg.inv(S)

        # Updated state
        # predicted state + the error between pred and mea * Kalman gain 
        x_upd = x_pred + K @ y

        # Update uncertainty in prediction
        I = np.eye(P_pred.shape[0]) # identity matrix
        # I - KH : reduces uncertainty in directions the measurement can see
        # multiply by prior predicted error in prediction to update
        P_upd = (I - K @ H) @ P_pred

        return x_upd, P_upd, K, y, S
    
    def step(self, z):
        """
        runs predition then update

        z: measurement data
        """
        x_pred, P_pred = self.kalman_predict(self.x, self.P, self.F, self.Q)
        x_upd, P_upd, K, y, S = self.kalman_update(x_pred, P_pred, z, self.H, self.R)
        self.x = x_upd # update state
        self.P = P_upd #update error in state prediction

        return x_upd, P_upd, K, y, S

