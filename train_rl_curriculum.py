# train_rl_curriculum.py (COMPLETE & ROBUST - Updated for Singleton Manager)
import os
import sys
import multiprocessing as mp
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.vec_env import VecEnv
import time
import warnings
from datetime import datetime

# Import the environment
from carla_traffic_rl_env import CarlaTrafficEnv
from carla_manager import test_connection


class ProgressCallback(BaseCallback):
    """
    Custom callback for tracking training progress and logging statistics.
    """
    def __init__(self, verbose=0):
        super(ProgressCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.start_time = None
        
    def _on_training_start(self):
        """Called at the beginning of training."""
        self.start_time = time.time()
        
    def _on_step(self):
        """Called after each step."""
        # Check if any environment is done
        if len(self.locals.get('dones', [])) > 0:
            for idx, done in enumerate(self.locals['dones']):
                if done:
                    # Extract episode info if available
                    info = self.locals.get('infos', [{}])[idx]
                    if 'episode' in info:
                        ep_info = info['episode']
                        self.episode_rewards.append(ep_info['r'])
                        self.episode_lengths.append(ep_info['l'])
        
        return True
    
    def _on_training_end(self):
        """Called at the end of training."""
        elapsed_time = time.time() - self.start_time
        print(f"\nTraining completed in {elapsed_time:.2f} seconds")


class PettingZooVecEnv(VecEnv):
    """
    Custom VecEnv that wraps a PettingZoo Parallel environment for Stable-Baselines3.
    Properly implements the VecEnv interface with all required methods.
    """
    def __init__(self, num_vehicles=120, episode_length=1000, town='Town05',
                 reward_shaping_alpha=0.3):
        """
        Initialize the vectorized environment.
        
        Args:
            num_vehicles (int): Number of traffic vehicles to spawn
            episode_length (int): Maximum steps per episode
            town (str): CARLA town/map to use
            reward_shaping_alpha (float): Reward shaping parameter
        """
        print("\n" + "="*70)
        print("INITIALIZING PETTINGZOO VECTORIZED ENVIRONMENT")
        print("="*70)
        
        # Create the PettingZoo environment
        self.pz_env = CarlaTrafficEnv(
            num_traffic_vehicles=num_vehicles,
            episode_length=episode_length,
            town=town,
            reward_shaping_alpha=reward_shaping_alpha
        )
        
        self.possible_agents = self.pz_env.possible_agents
        self.num_agents = len(self.possible_agents)
        
        # VecEnv properties
        self.num_envs = self.num_agents
        self.observation_space = self.pz_env.observation_space(self.possible_agents[0])
        self.action_space = self.pz_env.action_space(self.possible_agents[0])
        
        # State tracking
        self.obs_dict = {}
        self.info_dict = {}
        self.actions_to_step = None
        self.episode_count = 0
        
        print(f"✓ PettingZooVecEnv Initialized:")
        print(f"  - Num Envs (Agents): {self.num_envs}")
        print(f"  - Observation Space: {self.observation_space}")
        print(f"  - Action Space: {self.action_space}")
        print(f"  - Num Vehicles: {self.pz_env.num_traffic_vehicles}")
        print(f"  - Episode Length: {self.pz_env.episode_length}")
        print("="*70 + "\n")

    def reset(self):
        """
        Reset all environments and return initial observations.
        
        Returns:
            np.ndarray: Stacked observations for all agents
        """
        self.obs_dict, self.info_dict = self.pz_env.reset()
        self.episode_count += 1
        
        # Stack observations in consistent agent order
        obs = np.stack([self.obs_dict[agent] for agent in self.possible_agents])
        return obs

    def step_async(self, actions):
        """
        Tell environments to take actions (async part of step).
        
        Args:
            actions (np.ndarray): Actions for all agents
        """
        # Convert action array to dict for PettingZoo
        self.actions_to_step = {
            agent: actions[i] 
            for i, agent in enumerate(self.possible_agents)
        }

    def step_wait(self):
        """
        Wait for the step to complete and return results.
        
        Returns:
            tuple: (observations, rewards, dones, infos)
        """
        # Step the PettingZoo environment
        (self.obs_dict, rewards_dict, terms_dict, 
         truncs_dict, self.info_dict) = self.pz_env.step(self.actions_to_step)
        
        # Check if episode ended (all agents removed)
        if not self.pz_env.agents:
            # Episode finished - reset environment
            obs = self.reset()
            dones = np.ones(self.num_agents, dtype=bool)
            rewards = np.zeros(self.num_agents, dtype=np.float32)
            infos = [self.info_dict.get(agent, {}) for agent in self.possible_agents]
        else:
            # Episode continuing
            obs = np.stack([self.obs_dict[agent] for agent in self.possible_agents])
            rewards = np.array([rewards_dict[agent] for agent in self.possible_agents], 
                             dtype=np.float32)
            terms = np.array([terms_dict[agent] for agent in self.possible_agents])
            truncs = np.array([truncs_dict[agent] for agent in self.possible_agents])
            dones = terms | truncs
            infos = [self.info_dict.get(agent, {}) for agent in self.possible_agents]
        
        return obs, rewards, dones, infos

    def step(self, actions):
        """
        Synchronous step (calls step_async then step_wait).
        
        Args:
            actions (np.ndarray): Actions for all agents
            
        Returns:
            tuple: (observations, rewards, dones, infos)
        """
        self.step_async(actions)
        return self.step_wait()

    def close(self):
        """Close the environment and clean up resources."""
        print("\nClosing PettingZooVecEnv...")
        try:
            self.pz_env.close()
            print("✓ PettingZooVecEnv closed")
        except Exception as e:
            print(f"✗ Error closing environment: {e}")

    def get_attr(self, attr_name, indices=None):
        """Get attribute from environment."""
        if indices is None:
            indices = range(self.num_envs)
        return [getattr(self.pz_env, attr_name)] * len(indices)

    def set_attr(self, attr_name, value, indices=None):
        """Set attribute in environment."""
        if indices is None:
            indices = range(self.num_envs)
        setattr(self.pz_env, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        """Call method on environment."""
        if indices is None:
            indices = range(self.num_envs)
        method = getattr(self.pz_env, method_name)
        return [method(*method_args, **method_kwargs)] * len(indices)

    def env_is_wrapped(self, wrapper_class, indices=None):
        """Check if environment is wrapped."""
        if indices is None:
            indices = range(self.num_envs)
        return [False] * len(indices)

    def seed(self, seed=None):
        """Set random seed."""
        if seed is not None:
            np.random.seed(seed)
            self.pz_env.reset(seed=seed)

    def get_images(self):
        """Get images from environments (not supported)."""
        return [None] * self.num_envs


def verify_carla_connection(host='localhost', port=2000, max_retries=3):
    """
    Verify connection to CARLA server before starting training.
    
    Args:
        host (str): CARLA server host
        port (int): CARLA server port
        max_retries (int): Maximum connection attempts
        
    Returns:
        bool: True if connection successful
        
    Raises:
        ConnectionError: If connection fails after all retries
    """
    print("\n" + "="*70)
    print("VERIFYING CARLA SERVER CONNECTION")
    print("="*70)
    
    for attempt in range(max_retries):
        print(f"\nAttempt {attempt + 1}/{max_retries}...")
        
        if test_connection(host=host, port=port):
            print("\n" + "="*70)
            print("✓ CARLA SERVER CONNECTION VERIFIED")
            print("="*70 + "\n")
            return True
        
        if attempt < max_retries - 1:
            print(f"Retrying in 5 seconds...")
            time.sleep(5)
    
    print("\n" + "="*70)
    print("✗ FAILED TO CONNECT TO CARLA SERVER")
    print("="*70)
    print("\nPlease ensure:")
    print("  1. CARLA server is running (CarlaUE4.exe or ./CarlaUE4.sh)")
    print(f"  2. Server is listening on {host}:{port}")
    print("  3. No firewall is blocking the connection")
    print("="*70 + "\n")
    
    raise ConnectionError(f"Could not connect to CARLA server at {host}:{port}")


def run_training_phase(
    phase_name,
    num_vehicles,
    total_timesteps,
    save_dir,
    log_dir,
    load_model_path=None,
    episode_length=1000,
    town='Town05',
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=256
):
    """
    Run a single training phase of the curriculum.
    
    Args:
        phase_name (str): Name of the training phase
        num_vehicles (int): Number of traffic vehicles
        total_timesteps (int): Total training timesteps
        save_dir (str): Directory to save models
        log_dir (str): Directory for tensorboard logs
        load_model_path (str, optional): Path to pre-trained model
        episode_length (int): Maximum steps per episode
        town (str): CARLA town to use
        learning_rate (float): PPO learning rate
        n_steps (int): Steps per rollout
        batch_size (int): Minibatch size
        
    Returns:
        str: Path to the best model from this phase
    """
    print("\n" + "="*70)
    print(f"STARTING CURRICULUM PHASE: {phase_name}")
    print("="*70)
    print(f"  Traffic Density: {num_vehicles} vehicles")
    print(f"  Training Timesteps: {total_timesteps:,}")
    print(f"  Episode Length: {episode_length}")
    print(f"  Town: {town}")
    if load_model_path:
        print(f"  Loading from: {load_model_path}")
    print("="*70 + "\n")

    env = None
    eval_env = None
    model = None
    
    try:
        # Create training environment
        print("Creating training environment...")
        env = PettingZooVecEnv(
            num_vehicles=num_vehicles,
            episode_length=episode_length,
            town=town
        )
        
        # Create evaluation environment
        print("Creating evaluation environment...")
        eval_env = PettingZooVecEnv(
            num_vehicles=num_vehicles,
            episode_length=episode_length,
            town=town
        )
        
        # Load or create model
        if load_model_path and os.path.exists(load_model_path):
            print(f"\nLoading pre-trained model from: {load_model_path}")
            model = PPO.load(
                load_model_path, 
                env=env, 
                tensorboard_log=log_dir,
                device='cpu'
            )
            print("✓ Model loaded successfully")
        else:
            print("\nCreating new PPO model...")
            model = PPO(
                policy='MlpPolicy',
                env=env,
                learning_rate=learning_rate,
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                verbose=1,
                tensorboard_log=log_dir,
                device='cpu'
            )
            print("✓ New model created")
        
        # Setup callbacks
        phase_log_dir = os.path.join(log_dir, phase_name)
        phase_save_dir = os.path.join(save_dir, phase_name)
        
        os.makedirs(phase_log_dir, exist_ok=True)
        os.makedirs(phase_save_dir, exist_ok=True)
        
        eval_freq = max(15_000 // env.num_envs, 1)
        
        eval_callback = EvalCallback(
            eval_env=eval_env,
            best_model_save_path=phase_save_dir,
            log_path=phase_log_dir,
            eval_freq=eval_freq,
            deterministic=True,
            n_eval_episodes=5,
            verbose=1
        )
        
        progress_callback = ProgressCallback(verbose=1)
        
        # Train model
        print(f"\n{'='*70}")
        print(f"STARTING TRAINING - {phase_name}")
        print(f"{'='*70}\n")
        
        start_time = time.time()
        
        model.learn(
            total_timesteps=total_timesteps,
            callback=[eval_callback, progress_callback],
            progress_bar=True,
            tb_log_name=phase_name
        )
        
        elapsed_time = time.time() - start_time
        
        # Save final model
        final_model_path = os.path.join(save_dir, f"ppo_marl_{phase_name}_final.zip")
        model.save(final_model_path)
        
        print(f"\n{'='*70}")
        print(f"PHASE '{phase_name}' COMPLETE")
        print(f"{'='*70}")
        print(f"  Training Time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
        print(f"  Final Model: {final_model_path}")
        print(f"  Best Model: {os.path.join(phase_save_dir, 'best_model.zip')}")
        print(f"{'='*70}\n")
        
        return os.path.join(phase_save_dir, "best_model.zip")
        
    except Exception as e:
        print(f"\n{'='*70}")
        print(f"✗ ERROR IN PHASE '{phase_name}'")
        print(f"{'='*70}")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        print(f"{'='*70}\n")
        raise
        
    finally:
        # Clean up environments
        print("\nCleaning up environments...")
        if env is not None:
            try:
                env.close()
                print("✓ Training environment closed")
            except Exception as e:
                print(f"✗ Error closing training environment: {e}")
        
        if eval_env is not None:
            try:
                eval_env.close()
                print("✓ Evaluation environment closed")
            except Exception as e:
                print(f"✗ Error closing evaluation environment: {e}")
        
        # Give CARLA time to clean up
        print("Waiting for CARLA cleanup...")
        time.sleep(2)
        print("✓ Cleanup complete\n")


def main():
    """
    Main function to run the complete curriculum learning pipeline.
    """
    print("\n" + "="*70)
    print("CARLA TRAFFIC LIGHT MARL - CURRICULUM TRAINING")
    print("="*70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70 + "\n")
    
    # Configuration
    SAVE_DIR = './trained_models_curriculum'
    LOG_DIR = './logs_curriculum'
    CARLA_HOST = 'localhost'
    CARLA_PORT = 2000
    
    # Create directories
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # Curriculum configuration
    curriculum = [
        {
            "name": "phase_1_easy",
            "vehicles": 40,
            "steps": 200_000,        # Reduced from 500k (~40% fewer steps)
            "episode_length": 500,
            "description": "Low traffic - Learning basic phase switching"
        },
        {
            "name": "phase_2_medium",
            "vehicles": 80,
            "steps": 500_000,        # Reduced from 750k (~33% fewer steps)
            "episode_length": 750,
            "description": "Medium traffic - Learning to balance queues"
        },
        {
            "name": "phase_3_hard",
            "vehicles": 120,
            "steps": 700_000,        # Reduced from 1M (~40% fewer steps)
            "episode_length": 1000,
            "description": "High traffic - Optimizing for throughput"
        },
    ]
    
    print("CURRICULUM PLAN:")
    print("-" * 70)
    for i, phase in enumerate(curriculum, 1):
        print(f"{i}. {phase['name']}")
        print(f"   {phase['description']}")
        print(f"   Vehicles: {phase['vehicles']}, Steps: {phase['steps']:,}, "
              f"Episode Length: {phase['episode_length']}")
    print("-" * 70 + "\n")
    
    # Verify CARLA connection
    try:
        verify_carla_connection(host=CARLA_HOST, port=CARLA_PORT)
    except ConnectionError as e:
        print(f"\n✗ Cannot proceed without CARLA connection")
        return 1
    
    # Run curriculum phases
    last_best_model = None
    successful_phases = []
    
    start_time = time.time()
    
    for i, phase in enumerate(curriculum, 1):
        try:
            print(f"\n{'#'*70}")
            print(f"# CURRICULUM PHASE {i}/{len(curriculum)}")
            print(f"{'#'*70}\n")
            
            last_best_model = run_training_phase(
                phase_name=phase["name"],
                num_vehicles=phase["vehicles"],
                total_timesteps=phase["steps"],
                episode_length=phase["episode_length"],
                save_dir=SAVE_DIR,
                log_dir=LOG_DIR,
                load_model_path=last_best_model
            )
            
            successful_phases.append(phase["name"])
            
        except KeyboardInterrupt:
            print("\n" + "="*70)
            print("TRAINING INTERRUPTED BY USER")
            print("="*70)
            break
            
        except Exception as e:
            print(f"\n✗ Phase {phase['name']} failed: {e}")
            print("Continuing to next phase...\n")
            continue
    
    # Training complete
    total_time = time.time() - start_time
    
    print("\n" + "="*70)
    print("CURRICULUM TRAINING COMPLETE!")
    print("="*70)
    print(f"Total Training Time: {total_time:.2f} seconds ({total_time/3600:.2f} hours)")
    print(f"Successful Phases: {len(successful_phases)}/{len(curriculum)}")
    
    if successful_phases:
        print(f"\nCompleted Phases:")
        for phase_name in successful_phases:
            print(f"  ✓ {phase_name}")
    
    if last_best_model and os.path.exists(last_best_model):
        print(f"\nFinal Best Model: {last_best_model}")
    else:
        print(f"\n⚠ Could not determine final best model path")
    
    print(f"\nModels saved in: {SAVE_DIR}")
    print(f"Logs saved in: {LOG_DIR}")
    print(f"\nTo view training logs:")
    print(f"  tensorboard --logdir={LOG_DIR}")
    
    print("="*70)
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70 + "\n")
    
    return 0


if __name__ == "__main__":
    # Set multiprocessing start method
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    
    print("\n" + "="*70)
    print("IMPORTANT: Ensure CARLA server is running!")
    print("="*70)
    print("Start CARLA server with:")
    print("  Windows: CarlaUE4.exe")
    print("  Linux: ./CarlaUE4.sh")
    print(f"\nWaiting 5 seconds before starting...")
    print("="*70 + "\n")
    time.sleep(5)
    
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n✗ Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n✗ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)