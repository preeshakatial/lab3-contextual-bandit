"""
Mock RLCMAB (Reinforcement Learning Contextual Multi-Armed Bandit) Sampler
This is a simulation module for testing bandit algorithms with 12 arms.
Each arm has a different reward distribution.
"""

import numpy as np


class sampler:
    """
    Multi-Armed Bandit Reward Sampler
    
    Simulates a 12-armed bandit where each arm has a different reward distribution.
    The distributions are seeded based on the roll number for reproducibility.
    """
    
    def __init__(self, roll_number):
        """
        Initialize the sampler with a specific roll number.
        
        Parameters:
        -----------
        roll_number : int
            Student roll number used for seeding random distributions
        """
        self.roll_number = roll_number
        self.num_arms = 12
        
        # Set seed for reproducibility
        np.random.seed(roll_number)
        
        # Define different reward distributions for each arm
        # Each arm has (mean, std_dev) for a Gaussian distribution
        # Some arms are better than others (higher mean)
        self.arm_params = [
            (0.35, 0.15),  # Arm 0: Low reward
            (0.48, 0.12),  # Arm 1: Medium-low reward
            (0.62, 0.18),  # Arm 2: Medium reward
            (0.41, 0.14),  # Arm 3: Low-medium reward
            (0.75, 0.10),  # Arm 4: High reward (one of the best)
            (0.38, 0.16),  # Arm 5: Low reward
            (0.55, 0.13),  # Arm 6: Medium reward
            (0.71, 0.11),  # Arm 7: High reward (one of the best)
            (0.44, 0.15),  # Arm 8: Medium-low reward
            (0.58, 0.14),  # Arm 9: Medium reward
            (0.33, 0.17),  # Arm 10: Low reward
            (0.67, 0.12),  # Arm 11: Medium-high reward
        ]
        
        # Initialize random state for each arm
        self.arm_states = [np.random.RandomState(roll_number + i) 
                          for i in range(self.num_arms)]
        
    def sample(self, arm):
        """
        Sample a reward from the specified arm.
        
        Parameters:
        -----------
        arm : int
            Arm index (0 to 11)
            
        Returns:
        --------
        float
            Sampled reward value (clipped to [0, 1])
        """
        if arm < 0 or arm >= self.num_arms:
            raise ValueError(f"Invalid arm index {arm}. Must be between 0 and {self.num_arms-1}")
        
        mean, std = self.arm_params[arm]
        
        # Sample from Gaussian distribution and clip to [0, 1]
        reward = self.arm_states[arm].normal(mean, std)
        reward = np.clip(reward, 0.0, 1.0)
        
        return reward
    
    def get_true_means(self):
        """
        Get the true mean rewards for all arms (for evaluation purposes).
        
        Returns:
        --------
        list
            List of true mean rewards for each arm
        """
        return [mean for mean, _ in self.arm_params]
    
    def get_optimal_arm(self):
        """
        Get the index of the arm with highest expected reward.
        
        Returns:
        --------
        int
            Index of the optimal arm
        """
        means = self.get_true_means()
        return int(np.argmax(means))


if __name__ == "__main__":
    # Test the sampler
    print("Testing RLCMAB Sampler")
    print("=" * 60)
    
    test_sampler = sampler(57)
    
    print(f"\nTrue mean rewards for each arm:")
    means = test_sampler.get_true_means()
    for i, mean in enumerate(means):
        print(f"Arm {i:2d}: mean = {mean:.4f}")
    
    print(f"\nOptimal arm: {test_sampler.get_optimal_arm()} "
          f"(mean = {max(means):.4f})")
    
    print("\nSampling 5 rewards from each arm:")
    for arm in range(12):
        samples = [test_sampler.sample(arm) for _ in range(5)]
        avg = np.mean(samples)
        print(f"Arm {arm:2d}: {[f'{s:.4f}' for s in samples]} -> avg = {avg:.4f}")
