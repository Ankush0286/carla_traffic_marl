# benchmark_all.py (FINAL VERSION - With Advanced Metrics)
import os
import time
import argparse
import multiprocessing as mp
import numpy as np
import carla
from stable_baselines3 import PPO
from collections import defaultdict

# Import necessary components from other files
from carla_manager import get_carla_manager, CarlaManager
from train_rl_curriculum import PettingZooVecEnv

# --- Utility Functions ---

def get_vehicle_states(world):
    """Gets the location and stopped/moving state of all vehicles."""
    vehicle_states = {}
    all_vehicles = world.get_actors().filter('vehicle.*')
    for vehicle in all_vehicles:
        try:
            vehicle_states[vehicle.id] = {
                'location': vehicle.get_location(),
                'is_stopped': vehicle.get_velocity().length() < 1.0
            }
        except:
            continue
    return vehicle_states

def get_intersections(world):
    """Finds intersection centroids in the world."""
    intersections = {'centroids': []}
    traffic_lights = world.get_actors().filter('traffic.traffic_light')
    if not traffic_lights: return intersections

    unvisited = set(tl.id for tl in traffic_lights)
    id_to_tl = {tl.id: tl for tl in traffic_lights}
    clusters = []
    while unvisited:
        start_id = unvisited.pop()
        start_tl = id_to_tl[start_id]
        cluster, queue = [start_tl], [start_tl]
        while queue:
            cur = queue.pop(0)
            for other in traffic_lights:
                if other.id in unvisited and cur.get_location().distance(other.get_location()) <= 30.0:
                    unvisited.remove(other.id); cluster.append(other); queue.append(other)
        clusters.append(cluster)
    
    valid_clusters = [c for c in clusters if len(c) >= 2]
    for cluster in valid_clusters:
        sum_loc = carla.Location(0,0,0)
        for tl in cluster:
            loc = tl.get_location()
            sum_loc.x += loc.x; sum_loc.y += loc.y; sum_loc.z += loc.z
        intersections['centroids'].append(carla.Location(x=sum_loc.x/len(cluster), y=sum_loc.y/len(cluster), z=sum_loc.z/len(cluster)))
    
    return intersections

def cleanup_all_vehicles(world):
    """Robustly cleans up all vehicles in the world."""
    print("  - Cleaning up all vehicles in world...")
    try:
        all_vehicles = world.get_actors().filter('vehicle.*')
        for vehicle in all_vehicles:
            try:
                if vehicle.is_alive: vehicle.destroy()
            except: pass
        # Tick world to ensure server processes destruction
        for _ in range(5): world.tick()
    except Exception as e:
        print(f"  - Error during vehicle cleanup: {e}")

# --- Benchmark Episode Runners ---

def run_default_episode(client, world, episode_length, num_vehicles):
    """Runs a single episode using CARLA's default traffic light controller."""
    spawned_vehicles = []
    # --- New Metrics Tracking ---
    total_stopped_duration = 0
    vehicle_entry_steps = {}
    completed_traversal_times = []
    vehicle_continuous_stopped_time = defaultdict(int)
    
    try:
        tm_port = 8000
        traffic_manager = client.get_trafficmanager(tm_port)
        traffic_manager.set_synchronous_mode(True)

        blueprint_library = world.get_blueprint_library()
        spawn_points = world.get_map().get_spawn_points()
        vehicle_bps = blueprint_library.filter('vehicle.*')
        
        for _ in range(num_vehicles):
            try:
                bp = np.random.choice(vehicle_bps)
                spawn_point = np.random.choice(spawn_points)
                vehicle = world.try_spawn_actor(bp, spawn_point)
                if vehicle:
                    vehicle.set_autopilot(True, tm_port)
                    traffic_manager.ignore_lights_percentage(vehicle, 0)
                    spawned_vehicles.append(vehicle)
            except: pass
        print(f"  - Spawned {len(spawned_vehicles)} vehicles.")

        intersections = get_intersections(world)
        if not intersections['centroids']: return 0, {}

        total_reward = 0
        for step in range(episode_length):
            world.tick()
            
            # --- Update Metrics ---
            vehicle_states = get_vehicle_states(world)
            
            # Reward calculation (based on waiting near intersections)
            waiting_at_intersections = 0
            for centroid in intersections['centroids']:
                for v_id, state in vehicle_states.items():
                    if state['location'].distance(centroid) < 50.0 and state['is_stopped']:
                        waiting_at_intersections += 1
            total_reward -= float(waiting_at_intersections)

            # Update advanced metrics for all vehicles
            for v_id, state in vehicle_states.items():
                # Total Stopped Duration
                if state['is_stopped']:
                    total_stopped_duration += 1
                    vehicle_continuous_stopped_time[v_id] += 1
                else:
                    vehicle_continuous_stopped_time[v_id] = 0 # Reset continuous counter

                # Traversal Time & Throughput
                is_near_any_intersection = any(state['location'].distance(c) < 50.0 for c in intersections['centroids'])
                if is_near_any_intersection and v_id not in vehicle_entry_steps:
                    vehicle_entry_steps[v_id] = step
                elif not is_near_any_intersection and v_id in vehicle_entry_steps:
                    traversal_time = step - vehicle_entry_steps.pop(v_id)
                    completed_traversal_times.append(traversal_time)

        # --- Finalize Metrics ---
        metrics = {
            'reward': total_reward / len(intersections['centroids']),
            'stopped_duration': total_stopped_duration,
            'avg_traversal_time': np.mean(completed_traversal_times) if completed_traversal_times else 0,
            'throughput': len(completed_traversal_times),
            'max_wait_time': max(vehicle_continuous_stopped_time.values()) if vehicle_continuous_stopped_time else 0
        }
        return metrics

    finally:
        for vehicle in spawned_vehicles:
            try:
                if vehicle.is_alive: vehicle.destroy()
            except: pass

def run_agent_episode(model_path, episode_length, num_vehicles):
    """Runs a single episode using the trained RL agent."""
    env = None
    try:
        env = PettingZooVecEnv(num_vehicles=num_vehicles, episode_length=episode_length)
        model = PPO.load(model_path)
        
        world = env.pz_env.world
        intersections = {'centroids': env.pz_env.centroids}
        obs = env.reset()
        
        # --- New Metrics Tracking ---
        total_stopped_duration = 0
        vehicle_entry_steps = {}
        completed_traversal_times = []
        vehicle_continuous_stopped_time = defaultdict(int)
        total_episode_reward = 0
        
        for step in range(episode_length):
            action, _ = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = env.step(action)
            
            total_episode_reward += np.sum(rewards)
            
            # --- Update Metrics ---
            vehicle_states = get_vehicle_states(world)
            for v_id, state in vehicle_states.items():
                if state['is_stopped']:
                    total_stopped_duration += 1
                    vehicle_continuous_stopped_time[v_id] += 1
                else:
                    vehicle_continuous_stopped_time[v_id] = 0

                is_near_any_intersection = any(state['location'].distance(c) < 50.0 for c in intersections['centroids'])
                if is_near_any_intersection and v_id not in vehicle_entry_steps:
                    vehicle_entry_steps[v_id] = step
                elif not is_near_any_intersection and v_id in vehicle_entry_steps:
                    traversal_time = step - vehicle_entry_steps.pop(v_id)
                    completed_traversal_times.append(traversal_time)
            
            if np.any(dones):
                break
        
        # --- Finalize Metrics ---
        metrics = {
            'reward': total_episode_reward / env.num_agents if env.num_agents > 0 else 0,
            'stopped_duration': total_stopped_duration,
            'avg_traversal_time': np.mean(completed_traversal_times) if completed_traversal_times else 0,
            'throughput': len(completed_traversal_times),
            'max_wait_time': max(vehicle_continuous_stopped_time.values()) if vehicle_continuous_stopped_time else 0
        }
        return metrics

    finally:
        if env: env.close()

# --- Main Benchmark Orchestrator ---

def main(args):
    print("\n" + "="*70)
    print("COMPREHENSIVE TRAFFIC SYSTEM BENCHMARK")
    print("="*70)
    print(f"  RL Model Path: {args.model_path}")
    print(f"  Episodes per System: {args.episodes}")
    print(f"  Episode Length: {args.len} steps")
    print(f"  Traffic Density: {args.vehicles} vehicles")
    print("="*70)

    manager = None
    original_settings = None
    
    try:
        # --- 1. BENCHMARK CARLA'S DEFAULT SYSTEM ---
        print("\n" + "#"*70 + "\n# 1. BENCHMARKING CARLA'S DEFAULT SYSTEM\n" + "#"*70)
        
        manager = get_carla_manager()
        client = manager.get_client()
        world = manager.get_world()
        original_settings = world.get_settings()
        
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)
        
        default_results = []
        for i in range(args.episodes):
            print(f"\n--- Running Default Episode {i + 1}/{args.episodes} ---")
            ep_metrics = run_default_episode(client, world, args.len, args.vehicles)
            default_results.append(ep_metrics)
            print(f"  Episode Complete. Reward: {ep_metrics['reward']:.2f}, Throughput: {ep_metrics['throughput']}")

        # --- INTER-BENCHMARK CLEANUP ---
        print("\n" + "="*70 + "\nPREPARING FOR RL AGENT BENCHMARK\n" + "="*70)
        cleanup_all_vehicles(world)
        print("  - Restoring original world settings (going async)...")
        if original_settings: world.apply_settings(original_settings)
        print("  - Waiting for CARLA to stabilize..."); time.sleep(3)
        print("  - Resetting CARLA Manager singleton for a fresh connection...")
        CarlaManager.reset_singleton(); manager = None
        print("  - Waiting for clean state..."); time.sleep(3)

        # --- 2. BENCHMARK THE TRAINED RL AGENT ---
        print("\n" + "#"*70 + "\n# 2. BENCHMARKING THE TRAINED RL AGENT\n" + "#"*70)

        agent_results = []
        if not os.path.exists(args.model_path):
            print(f"\n[ERROR] Model file not found at: {args.model_path}")
        else:
            for i in range(args.episodes):
                print(f"\n--- Running Agent Episode {i + 1}/{args.episodes} ---")
                try:
                    ep_metrics = run_agent_episode(args.model_path, args.len, args.vehicles)
                    agent_results.append(ep_metrics)
                    print(f"  Episode Complete. Reward: {ep_metrics['reward']:.2f}, Throughput: {ep_metrics['throughput']}")
                except Exception as e:
                    print(f"  [ERROR] Episode {i + 1} failed: {e}")

        # --- 3. FINAL SUMMARY ---
        print("\n" + "="*70 + "\nBENCHMARK SUMMARY\n" + "="*70)
        print(f"Conditions: {args.episodes} episodes, {args.len} steps/ep, {args.vehicles} vehicles")
        
        # Process results
        def process_results(results):
            if not results: return {k: (0,0) for k in ['reward', 'stopped_duration', 'avg_traversal_time', 'throughput', 'max_wait_time']}
            return {key: (np.mean([r[key] for r in results]), np.std([r[key] for r in results])) for key in results[0]}

        default_stats = process_results(default_results)
        agent_stats = process_results(agent_results)

        print("-" * 70)
        print(f"{'Metric':<25} | {'CARLA Default':^22} | {'Trained RL Agent':^22}")
        print("-" * 70)
        for key in default_stats:
            d_mean, d_std = default_stats[key]
            a_mean, a_std = agent_stats[key]
            print(f"{key.replace('_', ' ').title():<25} | {d_mean:8.2f} +/- {d_std:<6.2f} | {a_mean:8.2f} +/- {a_std:<6.2f}")
        print("-" * 70)

        # Calculate and print improvements
        if agent_results and default_results:
            d_reward, a_reward = default_stats['reward'][0], agent_stats['reward'][0]
            if d_reward != 0:
                print(f"  Reward Improvement: {((a_reward - d_reward) / abs(d_reward)) * 100:.2f}% (Higher is better)")
            
            d_stopped, a_stopped = default_stats['stopped_duration'][0], agent_stats['stopped_duration'][0]
            if d_stopped > 0:
                print(f"  Stopped Duration Reduction: {((d_stopped - a_stopped) / d_stopped) * 100:.2f}% (Higher % is better)")

            d_traversal, a_traversal = default_stats['avg_traversal_time'][0], agent_stats['avg_traversal_time'][0]
            if d_traversal > 0:
                print(f"  Traversal Time Reduction: {((d_traversal - a_traversal) / d_traversal) * 100:.2f}% (Lower % is better)")

            d_throughput, a_throughput = default_stats['throughput'][0], agent_stats['throughput'][0]
            if d_throughput > 0:
                print(f"  Throughput Increase: {((a_throughput - d_throughput) / d_throughput) * 100:.2f}% (Higher is better)")
        print("="*70)

    except Exception as e:
        print(f"\n[FATAL ERROR] Benchmark failed: {e}"); import traceback; traceback.print_exc()
    finally:
        print("\n[INFO] Final cleanup...")
        try:
            if manager is None: manager = get_carla_manager()
            world = manager.get_world()
            cleanup_all_vehicles(world)
            if original_settings:
                print("[INFO] Restoring original CARLA world settings...")
                world.apply_settings(original_settings)
            else:
                print("[INFO] Disabling synchronous mode as a fallback...")
                settings = world.get_settings(); settings.synchronous_mode = False; world.apply_settings(settings)
        except Exception as e:
            print(f"[WARNING] Error during final cleanup: {e}")
        print("[INFO] Benchmark script finished.")

if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError: pass
        
    parser = argparse.ArgumentParser(description="Benchmark and compare CARLA's default traffic system with a trained RL agent.")
    parser.add_argument("--model-path", type=str, default='./trained_models_curriculum/phase_3_hard/best_model.zip', help="Path to the saved .zip model file.")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to run for each system.")
    parser.add_argument("--len", type=int, default=1500, help="Length of each episode in steps.")
    parser.add_argument("--vehicles", type=int, default=120, help="Number of traffic vehicles.")
    args = parser.parse_args()

    print("\n[INFO] Make sure you have a CARLA server running on port 2000."); time.sleep(3)
    main(args)