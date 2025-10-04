import numpy as np
import scipy.linalg


class FlexibleKalmanFilter:
    """
    A Kalman filter for tracking bounding boxes with constant velocity.

    The state vector is defined as:
    x_n = [xtl(n), ytl(n), xbr(n), ybr(n), vxtl(n), vytl(n), vxbr(n), vybr(n)]
    where:
        - xtl, ytl: top-left corner of the bounding box
        - xbr, ybr: bottom-right corner of the bounding box
        - vxtl, vytl: velocity of the top-left corner
        - vxbr, vybr: velocity of the bottom-right corner

    The process model is:
    x_(n+1) = F * x_n + w_n
    where:
        - F: State transition matrix (linear movement)
        - w_n: Process noise, assumed to be Gaussian with covariance Q

    The measurement model is:
    y_(n+1) = H * x_(n+1) + v_(n+1)
    where:
        - H: Measurement matrix, mapping the state space to measurement space
        - v_(n+1): Observation noise, assumed to be Gaussian with covariance R
    """

    def __init__(self, cfg):
        """
        Flexible Kalman Filter for tracking multiple tracks.

        Args:
            cfg (dict): Configuration dictionary with parameters for the Kalman filter.
        """
        # State and motion dimensions
        self.ndim = cfg.get("state_dimension", 4)
        self.dt = cfg.get("time_step", 1.0)
        self.model_type = cfg.get("model_type", "XYWH")  # Options: 'XYWH', 'XYAH', 'XYXY'

        # Process and measurement noise standard deviation weights
        self.std_position_process = cfg.get("std_weight_position_process", 1.0 / 20)
        self.std_velocity_process = cfg.get("std_weight_velocity_process", 1.0 / 160)
        self.std_position_measurement = cfg.get("std_weight_position_measurement", 1.0 / 10)
        self.std_velocity_measurement = cfg.get("std_weight_velocity_measurement", 1.0 / 80)

        # Default values for special cases in XYAH model
        self.xyah_position_noise = cfg.get("xyah_position_noise", 1e-2)
        self.xyah_velocity_noise = cfg.get("xyah_velocity_noise", 1e-5)

        # Flag to use adaptive noise (default True)
        self.use_adaptive_noise = cfg.get("use_adaptive_noise", True)

        # Initialize motion and observation matrices
        self._motion_mat = np.eye(2 * self.ndim, 2 * self.ndim)
        for i in range(self.ndim):
            self._motion_mat[i, self.ndim + i] = self.dt
        self._update_mat = np.eye(self.ndim, 2 * self.ndim)

        # Process noise covariance matrix (Q) (Base Configuration)
        position_variance = self.std_position_process ** 2
        velocity_variance = self.std_velocity_process ** 2
        self.base_process_covariance = np.zeros((2 * self.ndim, 2 * self.ndim))
        for i in range(self.ndim):
            self.base_process_covariance[i, i] = position_variance * (self.dt ** 2) / 2
            self.base_process_covariance[self.ndim + i, self.ndim + i] = velocity_variance * self.dt

        # Measurement noise covariance matrix (R)
        self.base_measurement_covariance = np.diag([
            self.std_position_measurement,
            self.std_position_measurement,
            self.std_velocity_measurement,
            self.std_velocity_measurement,
        ]) ** 2

    def _adjust_measurement(self, measurement):
        """
        Adjust the measurement format based on the model type.

        Args:
            measurement (np.ndarray): Input measurement array.

        Returns:
            np.ndarray: Adjusted measurement.
        """
        if self.model_type == "XYWH":
            return measurement
        if self.model_type == "XYXY":
            x, y, w, h = measurement.T
            return np.column_stack((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        elif self.model_type == "XYAH":
            x, y, w, h = measurement.T
            a = w / h
            return np.column_stack((x, y, a, h))

    def readjust_measurement(self, measurement):
        """
        Convert adjusted measurements back to XYWH format.

        Args:
            measurement (np.ndarray): Adjusted measurement array.

        Returns:
            np.ndarray: Measurement in XYWH format.
        """
        if self.model_type == "XYWH":
            return measurement
        if self.model_type == "XYXY":
            x1, y1, x2, y2 = measurement.T
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = x2 - x1, y2 - y1
            return np.column_stack((x, y, w, h))
        elif self.model_type == "XYAH":
            x, y, a, h = measurement.T
            w = a * h
            return np.column_stack((x, y, w, h))

    def _dynamic_process_covariance(self, mean):
        """
        Generate process noise covariance matrix (Q).

        Args:
            mean (np.ndarray): State mean vector.

        Returns:
            np.ndarray: Process noise covariance matrix.
        """
        # Start with the base process covariance matrix
        process_covariance = np.stack(mean.shape[0] * [self.base_process_covariance.copy()])

        # Adjust dynamically if adaptive noise is enabled
        if self.use_adaptive_noise:
            for i in range(self.ndim):  # Adjust position variances
                process_covariance[..., i, i] *= mean[..., 3] if i % 2 else mean[..., 2]
                process_covariance[..., self.ndim + i, self.ndim + i] *= mean[..., 3] if i % 2 else mean[..., 2]

        return (process_covariance + process_covariance.transpose([0, 2, 1])) / 2

    def _measurement_noise_covariance(self, measurement):
        """
        Generate measurement noise covariance matrix (R).

        Args:
            measurement (np.ndarray): Input measurement array.

        Returns:
            np.ndarray: Measurement noise covariance matrix.
        """
        # Start with the base measurement covariance matrix
        measurement_covariance = np.stack(measurement.shape[0] * [self.base_measurement_covariance.copy()])

        # Adjust dynamically if adaptive noise is enabled
        if self.use_adaptive_noise:
            for i in range(self.ndim):  # Adjust only position variances
                measurement_covariance[..., i, i] *= measurement[..., 3] if i % 2 else measurement[..., 2]

        return (measurement_covariance + measurement_covariance.transpose([0, 2, 1])) / 2

    def initiate(self, measurements):
        """
        Initialize the state for multiple tracks.

        Args:
            measurements (np.ndarray): Initial bounding boxes (n, 4).

        Returns:
            tuple: Batch means and covariances.
        """
        if len(measurements) == 0:
            return np.empty((0, self.ndim * 2)), np.empty((0, self.ndim * 2, self.ndim * 2))

        measurements = self._adjust_measurement(measurements)
        n = len(measurements)
        mean_pos = measurements
        mean_vel = np.zeros((n, self.ndim))
        mean = np.hstack((mean_pos, mean_vel))

        covariance = self._dynamic_process_covariance(mean)
        return mean, covariance

    def predict(self, means, covariances):
        """
        Predict the next state for multiple tracks.
        The prediction step of the Kalman filter is given by:
        x_(n+1|n) = F * x_n
        P_(n+1|n) = F * P_n * F.T + Q

        Args:
            means (np.ndarray): The state means (x_n) of shape (n_tracks, state_dim).
            covariances (np.ndarray): The state covariances (P_n) of shape (n_tracks, state_dim, state_dim).

        Returns:
        - predicted_means: The predicted state means (x_(n+1|n)) of shape (n_tracks, 8)
        - predicted_covariances: The predicted state covariances (P_(n+1|n)) of shape (n_tracks, 8, 8)
        """
        predicted_means = np.einsum('ij,nj->ni', self._motion_mat, means)
        predicted_covariances = np.einsum(
            'ij,njk,kl->nil', self._motion_mat, covariances, self._motion_mat.T
        ) + self._dynamic_process_covariance(means)

        return predicted_means, predicted_covariances

    def update(self, means, covariances, measurements):
        """
        Update the state for multiple tracks.
        The correction step of the Kalman filter is given by:
        K(n+1) = P_(n+1|n) * H.T * (H * P_(n+1|n) * H.T + R)^-1
        x_n = x_(n+1|n) + K(n+1) * (z(n+1) - H * x_(n+1|n))
        P_(n+1|n) = (I - K(n+1) * H) * P_(n+1|n)

        Args:
            means (np.ndarray): The predicted state means (x_(n+1|n)) of shape (n_tracks, 2 * ndim).
            covariances (np.ndarray): The predicted state covariances (P_(n+1|n)) of shape (n_tracks, 2 * ndim, 2 * ndim).
            measurements (np.ndarray): The observed measurements (z_(n+1)) of shape (n_tracks, ndim).

        Returns:
        - updated_means: The updated state means (x_(n+1|n+1)) of shape (n_tracks, 8)
        - updated_covariances: The updated state covariances (P_(n+1|n+1)) of shape (n_tracks, 8, 8)
        """
        measurements = self._adjust_measurement(measurements)
        projected_means, projected_covariances = self.project(means, covariances)

        # Invert each projected covariance matrix in batch
        # inv_projected_covariances = np.array([
        #     np.linalg.pinv(projected_covariances[i]) for i in range(projected_covariances.shape[0])
        # ])
        inv_projected_covariances = np.linalg.pinv(projected_covariances)

        # Kalman gain
        kalman_gain = np.einsum('nij,njk->nik', covariances,
                                np.einsum('ij,njk->nik', self._update_mat.T, inv_projected_covariances))

        # Update state estimate
        innovation = measurements - projected_means
        updated_means = means + np.einsum('nij,nj->ni', kalman_gain, innovation)

        # Update covariance estimate
        I_KH = np.eye(covariances.shape[-1])[None, :, :] - np.einsum(
            'nik,kj->nij', kalman_gain, self._update_mat
        )
        updated_covariances = np.einsum('nij,njk->nik', I_KH, covariances)

        return updated_means, updated_covariances

    def project(self, means, covariances):
        """
        Project the state to measurement space.

        Args:
            means (np.ndarray): State means (n_tracks, state_dim).
            covariances (np.ndarray): State covariances (n_tracks, state_dim, state_dim).

        Returns:
            tuple: Projected means and covariances.
        """
        projected_means = np.einsum('ij,nj->ni', self._update_mat, means)
        projected_covariances = np.einsum(
            'ij,njk,kl->nil', self._update_mat, covariances, self._update_mat.T
        ) + self._measurement_noise_covariance(means)

        return projected_means, projected_covariances

    def gating_distance(self, mean, covariance, measurements, only_position=False, metric="maha"):
        """
        Compute gating distances for all combinations of tracks and measurements.

        Args:
            mean (np.ndarray): State means (num_tracks, 2 * ndim).
            covariance (np.ndarray): State covariances (num_tracks, 2 * ndim, 2 * ndim).
            measurements (np.ndarray): Measurements (num_detections, ndim).
            only_position (bool): If True, use only x, y for distance.
            metric (str): Distance metric ('maha' or 'gaussian').

        Returns:
            np.ndarray: Gating distances (num_tracks, num_detections).
        """
        measurements = self._adjust_measurement(measurements)
        projected_mean, projected_cov = self.project(mean, covariance)

        if only_position:
            projected_mean = projected_mean[:, :2]
            projected_cov = projected_cov[:, :2, :2]
            measurements = measurements[:, :2]

        dists = np.zeros((mean.shape[0], measurements.shape[0]))

        if metric == "gaussian":
            for i, proj_mean in enumerate(projected_mean):
                diff = measurements - proj_mean
                dists[i] = np.sum(diff ** 2, axis=1)
        elif metric == "maha":
            for i, (proj_mean, proj_cov) in enumerate(zip(projected_mean, projected_cov)):
                proj_cov += np.eye(proj_cov.shape[-1]) * 1e-6
                try:
                    chol_factor = np.linalg.cholesky((proj_cov + proj_cov.T) / 2)
                    for j, measurement in enumerate(measurements):
                        diff = measurement - proj_mean
                        z = scipy.linalg.solve_triangular(chol_factor, diff, lower=True)
                        dists[i, j] = np.sum(z ** 2)

                except np.linalg.LinAlgError:
                    dists[i, :] = 1e30  # Assign a very large distance for singular matrices

        else:
            raise ValueError("Invalid metric.")

        return dists.T


if __name__ == "__main__":
    cfg = {
        "state_dimension": 4,
        "time_step": 1.0,
        "model_type": "XYAH",
        "std_weight_position_process": 1.0 / 20,
        "std_weight_velocity_process": 1.0 / 160,
        "std_weight_position_measurement": 1.0 / 10,
        "std_weight_velocity_measurement": 1.0 / 80,
        "xyah_position_noise": 1e-2,
        "xyah_velocity_noise": 1e-5,
        "use_height_only": False
    }

    kf = FlexibleKalmanFilter(cfg)
    measurement = np.array([[100, 50, 20, 40]])  # XYWH format
    mean, covariance = kf.initiate(measurement)
    mean, covariance = kf.predict(mean, covariance)
    measurement = np.array([[105, 55, 22, 42]])  # New measurement
    mean, covariance = kf.update(mean, covariance, measurement)
    measurement = np.array([[110, 60, 24, 44]])  # New measurement
    print(f"distance_maha={kf.gating_distance(mean, covariance, measurement)}")
    print(f"distance_gaussian={kf.gating_distance(mean, covariance, measurement, metric='gaussian')}")
