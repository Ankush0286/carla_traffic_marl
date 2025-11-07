# visualize_agent.py (High-Speed Version - TYPO FIXED)
import os
import time
import argparse
import multiprocessing as mp
import numpy as np
from stable_baselines3 import PPO

# Import the same robust environment wrapper used for training and benchmarking
from train_rl_curriculum import PettingZooVecEnv

def visualize(model_path, episode_length=3000, num_vehicles=120):
    """
    Runs a single, long episode at maximum speed for fast, qualitative assessment.
    """
    print("\n" + "="*70)
    print("STARTING AGENT VISUALIZATION (HIGH-SPEED)")
    print("="*70)
    print(f"  Model: {model_path}")
    print(f"  Episode Length: {episode_length} steps")
    print(f"  Traffic Density: {num_vehicles} vehicles")
    print("\n[INFO] The CARLA simulator window should be open.")
    print("[INFO] Simulation will run at maximum speed (no real-time delay).")
    print("[INFO] Press Ctrl+C in this terminal to stop the simulation early.")
    print("="*70)

    env = None
    try:
        env = PettingZooVecEnv(num_vehicles=num_vehicles, episode_length=episode_length)
        
        print(f"\nLoading model from: {model_path}...")
        model = PPO.load(model_path)
        print("✓ Model loaded successfully.")
        
        print("\nStarting simulation...")
        obs = env.reset()
        
        terminated = False
        episode_reward_sum = 0
        step_count = 0
        
        while not terminated:
            action, _ = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = env.step(action)
            
            step_reward_sum = np.sum(rewards)
            episode_reward_sum += step_reward_sum
            step_count += 1
            
            if step_count % 100 == 0:
                avg_reward_per_agent = np.mean(rewards)
                print(f"Step {step_count:5d} | Step Reward (Avg/Agent): {avg_reward_per_agent:7.2f} | Total Reward (Sum): {episode_reward_sum:9.2f}")
            
            if np.any(dones):
                terminated = True

    except KeyboardInterrupt:
        print("\n\n[INFO] Visualization stopped by user.")
    except Exception as e:
        print(f"\n[ERROR] An error occurred during visualization: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if env:
            env.close()
        print("\n[INFO] Simulation cleanup complete.")


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
        
    parser = argparse.ArgumentParser(description="Visualize a trained MARL traffic agent in CARLA.")
    parser.add_argument(
        "--model-path",
        type=str,
        default='./trained_models_curriculum/phase_3_hard/best_model.zip',
        help="Path to the saved .zip model file."
    )
    parser.add_argument(
        "--len",
        type=int,
        default=3000,
        help="Length of the visualization episode in steps."
    )
    parser.add_argument(
        "--vehicles",
        type=int,
        default=120,
        help="Number of traffic vehicles to spawn."
    )
    
    # --- THIS IS THE FIX ---
    args = parser.parse_args()
    # -----------------------

    if not os.path.exists(args.model_path):
        print(f"\n[ERROR] Model file not found at: {args.model_path}")
        print("Please ensure the path is correct.")
    else:
        print("\n[INFO] Preparing to launch visualization...")
        print("[INFO] Please ensure the CARLA server window is open and visible.")
        time.sleep(4)
        
        visualize(model_path=args.model_path, episode_length=args.len, num_vehicles=args.vehicles)