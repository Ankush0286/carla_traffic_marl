# carla_traffic_rl_env.py (COMPLETE & ROBUST - Final Version)
import carla
import numpy as np
import functools
from collections import defaultdict
import time
import warnings

import pettingzoo
from pettingzoo import ParallelEnv
from gymnasium import spaces

# Import the singleton manager
from carla_manager import get_carla_manager

# Define phase constants for clarity
NS_GREEN = 0  # North-South Green
EW_GREEN = 1  # East-West Green
YELLOW_TRANSITION_TO_EW = 2 # NS is Yellow, preparing for EW Green
YELLOW_TRANSITION_TO_NS = 3 # EW is Yellow, preparing for NS Green
ALL_RED = 4 # All directions are red, intermediate state


class CarlaTrafficEnv(ParallelEnv):
    """
    Multi-Agent Reinforcement Learning environment for traffic light control in CARLA.
    Each intersection is controlled by an independent agent using phase-based actions.
    """
    metadata = {
        'render_modes': ['human'], 
        "name": "carla_traffic_v2", # Version for enhanced rewards
        'is_parallelizable': True
    }
    
    def __init__(self, 
                 host='localhost', 
                 port=2000, 
                 town='Town05',
                 num_traffic_vehicles=120, 
                 episode_length=1000,
                 yellow_duration=60,      # 3 seconds (3s * 20 steps/s)
                 all_red_duration=20,     # 1 second (1s * 20 steps/s)
                 min_green_time=60,       # 3 seconds (3s * 20 steps/s)
                 max_red_time=1200,       # 60 seconds (60s * 20 steps/s)
                 reward_shaping_alpha=0.3,
                 red_time_penalty_factor=0.005,
                 flow_reward_factor=0.1,
                 inefficiency_penalty_factor=0.2,
                 observation_radius=50.0,
                 spawn_attempts=5):
        """
        Initialize the CARLA Traffic Environment.
        
        Args:
            host (str): CARLA server host
            port (int): CARLA server port
            town (str): CARLA town/map to load
            num_traffic_vehicles (int): Number of traffic vehicles to spawn
            episode_length (int): Maximum steps per episode
            yellow_duration (int): Duration of yellow light phase in steps.
            all_red_duration (int): Duration of all-red phase in steps.
            min_green_time (int): Minimum time a phase must stay green in steps.
            max_red_time (int): Time in steps after which red-light penalty applies.
            reward_shaping_alpha (float): Weight for delta reward vs absolute reward.
            red_time_penalty_factor (float): Penalty multiplier for exceeding max_red_time.
            flow_reward_factor (float): Reward multiplier for average vehicle speed (throughput).
            inefficiency_penalty_factor (float): Penalty for keeping green light on empty lane.
            observation_radius (float): Radius for detecting vehicles near intersection.
            spawn_attempts (int): Maximum attempts to spawn each vehicle.
        """
        super().__init__()
        
        print("\n" + "="*70)
        print("INITIALIZING CARLA TRAFFIC RL ENVIRONMENT (ENHANCED REWARDS & UPDATED TIMINGS)")
        print("="*70)
        
        self.render_mode = 'human'
        self.host = host
        self.port = port
        self.town = town
        
        # Environment parameters
        self.num_traffic_vehicles = num_traffic_vehicles
        self.episode_length = episode_length
        self.yellow_duration = yellow_duration
        self.all_red_duration = all_red_duration
        self.min_green_time = min_green_time
        self.max_red_time = max_red_time
        self.reward_shaping_alpha = reward_shaping_alpha
        self.red_time_penalty_factor = red_time_penalty_factor
        self.flow_reward_factor = flow_reward_factor
        self.inefficiency_penalty_factor = inefficiency_penalty_factor
        self.observation_radius = observation_radius
        self.spawn_attempts = spawn_attempts
        
        # State tracking
        self.current_step = 0
        self.episode_count = 0
        self._is_closed = False
        
        # Initialize CARLA connection
        try:
            self.manager = get_carla_manager(host=host, port=port)
            self.client = self.manager.get_client()
            print("✓ CARLA connection established")
        except Exception as e:
            print(f"✗ Failed to connect to CARLA: {e}")
            raise
        
        # Load world
        try:
            print(f"Loading world: {town}...")
            self.world = self.client.load_world(town)
            print(f"✓ World '{town}' loaded")
        except Exception as e:
            print(f"✗ Failed to load world '{town}': {e}")
            raise
        
        # Configure synchronous mode
        try:
            settings = self.world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = 0.05
            self.world.apply_settings(settings)
            print("✓ Synchronous mode enabled (dt=0.05s)")
        except Exception as e:
            print(f"✗ Failed to configure world settings: {e}")
            raise
        
        # Get CARLA resources
        self.blueprint_library = self.world.get_blueprint_library()
        self.spawn_points = self.world.get_map().get_spawn_points()
        
        # Configure traffic manager
        try:
            self.traffic_manager = self.client.get_trafficmanager(8000)
            self.traffic_manager.set_synchronous_mode(True)
            print("✓ Traffic Manager configured (port 8000)")
        except Exception as e:
            print(f"✗ Failed to configure traffic manager: {e}")
            raise
        
        # Initialize traffic lights and intersections
        print("Initializing traffic lights...")
        self._initialize_traffic_lights()
        print(f"✓ Found {len(self.intersection_clusters)} intersection clusters")
        
        # Map lights to directions
        self.intersection_light_map = self._map_lights_to_directions()
        
        # Setup agents
        self.num_intersections = len(self.intersection_groups)
        self.possible_agents = [f"intersection_{i}" for i in range(self.num_intersections)]
        self.agents = []  # Will be populated in reset()
        self.agent_name_mapping = dict(zip(self.possible_agents, range(len(self.possible_agents))))
        
        print(f"✓ Created {self.num_intersections} intersection agents")
        
        # Traffic vehicle tracking
        self.traffic_vehicles = []
        self.vehicle_history = defaultdict(lambda: {'wait_time': 0, 'last_speed': 0.0})
        
        # Traffic light phase tracking
        self.intersection_phases = np.full(self.num_intersections, NS_GREEN, dtype=np.int32)
        self.phase_timers = np.zeros(self.num_intersections, dtype=np.int32)
        # Track red time for each phase [NS, EW]
        self.red_phase_timers = np.zeros((self.num_intersections, 2), dtype=np.int32)
        self.target_phases = np.full(self.num_intersections, NS_GREEN, dtype=np.int32)
        
        # Reward tracking
        self.last_waiting_vehicles = {agent_id: 0 for agent_id in self.possible_agents}
        self.cumulative_rewards = {agent_id: 0.0 for agent_id in self.possible_agents}
        
        # Statistics tracking
        self.episode_stats = {
            'total_wait_time': 0,
            'total_vehicles_stopped': 0,
            'phase_changes': 0,
            'avg_speed': 0.0
        }
        
        print("="*70)
        print("ENVIRONMENT INITIALIZATION COMPLETE")
        print(f"  Agents: {self.num_intersections}")
        print(f"  Target Traffic Vehicles: {self.num_traffic_vehicles}")
        print(f"  Episode Length: {self.episode_length} steps")
        print("="*70 + "\n")

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        """
        Observation space for each agent (intersection).
        
        Observation vector (10 dimensions):
        - [0]: Vehicle count for NS direction
        - [1]: Vehicle count for EW direction
        - [2]: Average speed for NS direction
        - [3]: Average speed for EW direction
        - [4]: Average wait time for NS direction
        - [5]: Average wait time for EW direction
        - [6]: Current phase (0=NS_GREEN, 1=EW_GREEN, 2-4=Transition)
        - [7]: Time elapsed in current phase
        - [8]: Time NS direction has been red
        - [9]: Time EW direction has been red
        """
        return spaces.Box(low=0, high=np.inf, shape=(10,), dtype=np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        """
        Action space for each agent.
        
        Actions: Discrete(3)
        - 0: Keep current phase
        - 1: Request switch to NS green phase
        - 2: Request switch to EW green phase
        """
        return spaces.Discrete(3)

    def _initialize_traffic_lights(self):
        """
        Initialize traffic lights by clustering them into intersections.
        Uses spatial proximity to group lights that belong to the same intersection.
        """
        traffic_lights = self.world.get_actors().filter('traffic.traffic_light')
        
        if len(traffic_lights) == 0:
            warnings.warn(f"No traffic lights found in {self.town}. Using empty intersection list.")
            self.intersection_clusters = []
            self.intersection_groups = []
            self.centroids = []
            return
        
        # Cluster traffic lights by proximity
        unvisited = set(tl.id for tl in traffic_lights)
        id_to_tl = {tl.id: tl for tl in traffic_lights}
        clusters = []
        
        while unvisited:
            start_id = unvisited.pop()
            start_tl = id_to_tl[start_id]
            cluster = [start_tl]
            queue = [start_tl]
            
            while queue:
                current = queue.pop(0)
                for other in traffic_lights:
                    if other.id in unvisited:
                        distance = current.get_location().distance(other.get_location())
                        if distance <= 30.0:  # Proximity threshold
                            unvisited.remove(other.id)
                            cluster.append(other)
                            queue.append(other)
            
            clusters.append(cluster)
        
        # Filter clusters (at least 2 lights per intersection)
        self.intersection_clusters = [c for c in clusters if len(c) >= 2]
        
        # Fallback: if no valid clusters, use first 4 lights
        if not self.intersection_clusters and len(traffic_lights) >= 4:
            self.intersection_clusters = [[tl] for tl in list(traffic_lights)[:4]]
        elif not self.intersection_clusters:
            raise RuntimeError(f"Insufficient traffic lights in {self.town} for environment setup")
        
        # Group lights and calculate centroids
        self.intersection_groups = []
        self.centroids = []
        
        for cluster in self.intersection_clusters:
            # Get unique grouped lights
            group_set = {}
            sum_loc = carla.Location(0, 0, 0)
            
            for tl in cluster:
                try:
                    gr = tl.get_group_traffic_lights()
                except:
                    gr = [tl]
                
                for g in gr:
                    group_set[g.id] = g
                
                loc = tl.get_location()
                sum_loc.x += loc.x
                sum_loc.y += loc.y
                sum_loc.z += loc.z
            
            self.intersection_groups.append(list(group_set.values()))
            
            # Calculate centroid
            n = len(cluster)
            centroid = carla.Location(
                x=sum_loc.x / n,
                y=sum_loc.y / n,
                z=sum_loc.z / n
            )
            self.centroids.append(centroid)

    def _map_lights_to_directions(self):
        """
        Map traffic lights to compass directions (N, S, E, W) based on their
        position relative to the intersection centroid.
        """
        light_map = []
        
        for i, cluster in enumerate(self.intersection_clusters):
            intersection_map = {'N': [], 'S': [], 'E': [], 'W': []}
            centroid = self.centroids[i]
            
            for tl in cluster:
                loc = tl.get_location()
                dx = loc.x - centroid.x
                dy = loc.y - centroid.y
                
                # Assign to direction based on dominant axis
                if abs(dx) > abs(dy):
                    direction = 'E' if dx > 0 else 'W'
                else:
                    direction = 'N' if dy > 0 else 'S'
                
                intersection_map[direction].append(tl)
            
            light_map.append(intersection_map)
        
        return light_map

    def _spawn_traffic(self):
        """Spawn traffic vehicles with error handling and retry logic."""
        print(f"\nSpawning {self.num_traffic_vehicles} traffic vehicles...")
        self.traffic_vehicles = []
        vehicle_bps = self.blueprint_library.filter('vehicle.*')
        
        # Filter out problematic vehicle types
        vehicle_bps = [bp for bp in vehicle_bps if 'firetruck' not in bp.id.lower() 
                       and 'ambulance' not in bp.id.lower()]
        
        spawned_count = 0
        failed_attempts = 0
        max_total_attempts = self.num_traffic_vehicles * self.spawn_attempts
        
        while spawned_count < self.num_traffic_vehicles and failed_attempts < max_total_attempts:
            try:
                bp = np.random.choice(vehicle_bps)
                
                # Disable driver for some vehicles (more realistic)
                if bp.has_attribute('driver_id'):
                    driver_id = np.random.choice(bp.get_attribute('driver_id').recommended_values)
                    bp.set_attribute('driver_id', driver_id)
                
                # Randomize color
                if bp.has_attribute('color'):
                    color = np.random.choice(bp.get_attribute('color').recommended_values)
                    bp.set_attribute('color', color)
                
                # Select random spawn point
                spawn_point = np.random.choice(self.spawn_points)
                
                # Try to spawn vehicle
                vehicle = self.world.try_spawn_actor(bp, spawn_point)
                
                if vehicle is not None:
                    vehicle.set_autopilot(True, 8000)
                    self.traffic_vehicles.append(vehicle)
                    spawned_count += 1
                    
                    # Print progress every 20 vehicles
                    if spawned_count % 20 == 0:
                        print(f"  Spawned: {spawned_count}/{self.num_traffic_vehicles}")
                else:
                    failed_attempts += 1
                    
            except Exception as e:
                failed_attempts += 1
                if failed_attempts % 50 == 0:
                    print(f"  Warning: {failed_attempts} failed spawn attempts")
        
        print(f"✓ Successfully spawned {len(self.traffic_vehicles)} vehicles")
        
        if len(self.traffic_vehicles) < self.num_traffic_vehicles * 0.8:
            warnings.warn(f"Only spawned {len(self.traffic_vehicles)}/{self.num_traffic_vehicles} "
                         f"vehicles. Consider reducing num_traffic_vehicles or using a different town.")

    def _get_vehicles_near_intersection(self, centroid, radius=None):
        """
        Get all vehicles within a certain radius of an intersection centroid.
        
        Args:
            centroid (carla.Location): Center point of intersection
            radius (float): Search radius (uses self.observation_radius if None)
            
        Returns:
            list: List of vehicle actors near the intersection
        """
        if radius is None:
            radius = self.observation_radius
        
        vehicles = []
        try:
            all_vehicles = self.world.get_actors().filter('vehicle.*')
            for vehicle in all_vehicles:
                try:
                    distance = vehicle.get_location().distance(centroid)
                    if distance < radius:
                        vehicles.append(vehicle)
                except:
                    # Vehicle may have been destroyed
                    continue
        except Exception as e:
            warnings.warn(f"Error getting vehicles near intersection: {e}")
        
        return vehicles

    def _classify_vehicle_approach(self, vehicle_loc, centroid):
        """
        Classify which direction a vehicle is approaching from.
        
        Args:
            vehicle_loc (carla.Location): Vehicle location
            centroid (carla.Location): Intersection centroid
            
        Returns:
            int: Direction index (0=N, 1=S, 2=E, 3=W)
        """
        dx = vehicle_loc.x - centroid.x
        dy = vehicle_loc.y - centroid.y
        
        if abs(dx) > abs(dy):
            return 2 if dx > 0 else 3  # East or West
        else:
            return 0 if dy > 0 else 1  # North or South

    def _compute_observations(self):
        """
        Compute observations for all agents, aggregated by NS/EW phases.
        
        Returns:
            dict: Dictionary mapping agent_id to observation array
        """
        observations = {}
        
        try:
            all_vehicles = self.world.get_actors().filter('vehicle.*')
            
            # Update vehicle wait times
            for vehicle in all_vehicles:
                try:
                    v_vel = vehicle.get_velocity()
                    speed = np.sqrt(v_vel.x**2 + v_vel.y**2 + v_vel.z**2)
                    
                    if speed < 1.0:  # Vehicle is stopped
                        self.vehicle_history[vehicle.id]['wait_time'] += 1
                    else:
                        self.vehicle_history[vehicle.id]['wait_time'] = 0
                    
                    self.vehicle_history[vehicle.id]['last_speed'] = speed
                except:
                    continue
        except Exception as e:
            warnings.warn(f"Error updating vehicle history: {e}")
        
        # Compute observation for each agent
        for agent_id in self.agents:
            try:
                idx = self.agent_name_mapping[agent_id]
                centroid = self.centroids[idx]
                
                nearby_vehicles = self._get_vehicles_near_intersection(centroid)
                
                # Initialize counters for each direction
                counts = [0, 0, 0, 0]
                speeds = [[], [], [], []]
                wait_times = [[], [], [], []]
                
                # Classify and aggregate vehicle data
                for vehicle in nearby_vehicles:
                    try:
                        v_loc = vehicle.get_location()
                        approach = self._classify_vehicle_approach(v_loc, centroid)
                        
                        counts[approach] += 1
                        speeds[approach].append(self.vehicle_history[vehicle.id]['last_speed'])
                        wait_times[approach].append(self.vehicle_history[vehicle.id]['wait_time'])
                    except:
                        continue
                
                # Aggregate N/S and E/W data
                ns_count = counts[0] + counts[1]
                ew_count = counts[2] + counts[3]
                
                ns_speeds = speeds[0] + speeds[1]
                ew_speeds = speeds[2] + speeds[3]
                ns_avg_speed = np.mean(ns_speeds) if ns_speeds else 0.0
                ew_avg_speed = np.mean(ew_speeds) if ew_speeds else 0.0
                
                ns_waits = wait_times[0] + wait_times[1]
                ew_waits = wait_times[2] + wait_times[3]
                ns_avg_wait = np.mean(ns_waits) if ns_waits else 0.0
                ew_avg_wait = np.mean(ew_waits) if ew_waits else 0.0
                
                # Construct observation vector
                observation = np.array([
                    ns_count,
                    ew_count,
                    ns_avg_speed,
                    ew_avg_speed,
                    ns_avg_wait,
                    ew_avg_wait,
                    self.intersection_phases[idx],
                    self.phase_timers[idx],
                    self.red_phase_timers[idx, 0], # NS red timer
                    self.red_phase_timers[idx, 1]  # EW red timer
                ], dtype=np.float32)
                
                observations[agent_id] = observation
                
            except Exception as e:
                warnings.warn(f"Error computing observation for {agent_id}: {e}")
                # Return zero observation on error
                observations[agent_id] = np.zeros(10, dtype=np.float32)
        
        return observations

    def _update_and_apply_phases(self, actions):
        """
        Update traffic light phases based on agent actions and state machine logic.
        
        Args:
            actions (dict): Dictionary mapping agent_id to action
            
        Returns:
            int: Number of phase changes initiated this step
        """
        phase_changes_initiated = 0
        
        for agent_id, action in actions.items():
            idx = self.agent_name_mapping[agent_id]
            current_phase = self.intersection_phases[idx]
            timer = self.phase_timers[idx]
            
            # Agent requests a phase change
            if action == 1 and current_phase == EW_GREEN and timer >= self.min_green_time:
                self.intersection_phases[idx] = YELLOW_TRANSITION_TO_NS
                self.phase_timers[idx] = 0
                self.target_phases[idx] = NS_GREEN
                phase_changes_initiated += 1
            elif action == 2 and current_phase == NS_GREEN and timer >= self.min_green_time:
                self.intersection_phases[idx] = YELLOW_TRANSITION_TO_EW
                self.phase_timers[idx] = 0
                self.target_phases[idx] = EW_GREEN
                phase_changes_initiated += 1
            
            # State machine transitions
            current_phase = self.intersection_phases[idx] # Re-check after action
            timer = self.phase_timers[idx]

            if current_phase == YELLOW_TRANSITION_TO_NS and timer >= self.yellow_duration:
                self.intersection_phases[idx] = ALL_RED
                self.phase_timers[idx] = 0
            elif current_phase == YELLOW_TRANSITION_TO_EW and timer >= self.yellow_duration:
                self.intersection_phases[idx] = ALL_RED
                self.phase_timers[idx] = 0
            elif current_phase == ALL_RED and timer >= self.all_red_duration:
                self.intersection_phases[idx] = self.target_phases[idx]
                self.phase_timers[idx] = 0

        # Increment timers
        self.phase_timers += 1
        
        # Update red phase timers
        for i in range(self.num_intersections):
            phase = self.intersection_phases[i]
            if phase == NS_GREEN:
                self.red_phase_timers[i, 0] = 0 # NS is green, reset its red timer
                self.red_phase_timers[i, 1] += 1 # EW is red
            elif phase == EW_GREEN:
                self.red_phase_timers[i, 0] += 1 # NS is red
                self.red_phase_timers[i, 1] = 0 # EW is green, reset its red timer
            else: # Both are effectively red during transitions
                self.red_phase_timers[i, 0] += 1
                self.red_phase_timers[i, 1] += 1

        # Apply light states to actual CARLA traffic lights
        try:
            for i in range(self.num_intersections):
                lights = self.intersection_light_map[i]
                phase = self.intersection_phases[i]
                
                ns_state, ew_state = carla.TrafficLightState.Red, carla.TrafficLightState.Red
                
                if phase == NS_GREEN:
                    ns_state = carla.TrafficLightState.Green
                elif phase == EW_GREEN:
                    ew_state = carla.TrafficLightState.Green
                elif phase == YELLOW_TRANSITION_TO_EW: # NS is yellow
                    ns_state = carla.TrafficLightState.Yellow
                elif phase == YELLOW_TRANSITION_TO_NS: # EW is yellow
                    ew_state = carla.TrafficLightState.Yellow
                
                # Apply state to each direction
                for tl in lights['N'] + lights['S']:
                    tl.set_state(ns_state)
                for tl in lights['E'] + lights['W']:
                    tl.set_state(ew_state)
        except Exception as e:
            warnings.warn(f"Error applying light states to CARLA: {e}")
        
        return phase_changes_initiated

    def _compute_rewards(self, phase_changes):
        """
        Compute rewards for all agents based on traffic conditions.
        
        Reward components:
        1. Congestion Penalty: negative for waiting vehicles.
        2. Delta Reward (Queue Clearance): positive for reducing waiting vehicles.
        3. Flow Reward: positive for high average vehicle speed.
        4. Inefficiency Penalty: negative for green light on an empty lane.
        5. Long Red Light Penalty: negative for starving one direction.
        
        Args:
            phase_changes (int): Number of phase changes initiated this step
            
        Returns:
            dict: Dictionary mapping agent_id to reward value
        """
        rewards = {}
        # We need the latest observations to calculate rewards
        current_observations = self._compute_observations()

        for agent_id in self.agents:
            try:
                idx = self.agent_name_mapping[agent_id]
                obs = current_observations[agent_id]
                
                # Extract data from observation for clarity
                ns_count, ew_count = obs[0], obs[1]
                ns_avg_speed, ew_avg_speed = obs[2], obs[3]
                current_phase = self.intersection_phases[idx]

                # 1. Congestion Penalty
                current_waiting_vehicles = 0
                if ns_avg_speed < 1.0: current_waiting_vehicles += ns_count
                if ew_avg_speed < 1.0: current_waiting_vehicles += ew_count
                reward_congestion = -float(current_waiting_vehicles)
                
                # 2. Delta Reward (Queue Clearance)
                previous_waiting_vehicles = self.last_waiting_vehicles[agent_id]
                reward_delta = previous_waiting_vehicles - current_waiting_vehicles
                
                # Combine base rewards with shaping parameter
                reward = ((1 - self.reward_shaping_alpha) * reward_congestion + 
                         self.reward_shaping_alpha * reward_delta)
                
                # 3. Flow Reward (Throughput)
                total_avg_speed = ns_avg_speed * ns_count + ew_avg_speed * ew_count
                total_vehicles = ns_count + ew_count
                avg_speed = total_avg_speed / total_vehicles if total_vehicles > 0 else 0
                reward_flow = avg_speed * self.flow_reward_factor
                reward += reward_flow

                # 4. Inefficiency Penalty
                inefficiency_penalty = 0
                if current_phase == NS_GREEN and ns_count == 0 and ew_count > 0:
                    # Green light for NS is wasted, while EW has waiting cars
                    inefficiency_penalty = ew_count * self.inefficiency_penalty_factor
                elif current_phase == EW_GREEN and ew_count == 0 and ns_count > 0:
                    # Green light for EW is wasted, while NS has waiting cars
                    inefficiency_penalty = ns_count * self.inefficiency_penalty_factor
                reward -= inefficiency_penalty

                # 5. Penalty for keeping a phase red for too long
                ns_red_time, ew_red_time = self.red_phase_timers[idx]
                red_penalty = 0
                if ns_red_time > self.max_red_time:
                    red_penalty += (ns_red_time - self.max_red_time) * self.red_time_penalty_factor
                if ew_red_time > self.max_red_time:
                    red_penalty += (ew_red_time - self.max_red_time) * self.red_time_penalty_factor
                reward -= red_penalty

                # Update tracking
                self.last_waiting_vehicles[agent_id] = current_waiting_vehicles
                
                rewards[agent_id] = float(reward)
                
                # Track cumulative rewards
                self.cumulative_rewards[agent_id] += reward
                
            except Exception as e:
                warnings.warn(f"Error computing reward for {agent_id}: {e}")
                rewards[agent_id] = 0.0
        
        # Update episode statistics
        try:
            self.episode_stats['phase_changes'] += phase_changes
            self.episode_stats['total_vehicles_stopped'] += sum(self.last_waiting_vehicles.values())
        except:
            pass
        
        return rewards

    def reset(self, seed=None, options=None):
        """
        Reset the environment to initial state.
        
        Args:
            seed (int, optional): Random seed for reproducibility
            options (dict, optional): Additional reset options
            
        Returns:
            tuple: (observations, infos) for all agents
        """
        if seed is not None:
            np.random.seed(seed)
        
        print(f"\n{'='*70}")
        print(f"EPISODE {self.episode_count + 1} - RESET")
        print(f"{'='*70}")
        
        # Reset agent list
        self.agents = self.possible_agents[:]
        
        # Reset rewards and flags
        self.rewards = {agent: 0.0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0.0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        
        # Reset tracking
        self.last_waiting_vehicles = {agent_id: 0 for agent_id in self.possible_agents}
        self.cumulative_rewards = {agent_id: 0.0 for agent_id in self.possible_agents}
        
        # Clean up existing traffic
        print("Cleaning up previous traffic vehicles...")
        destroyed_count = 0
        for vehicle in self.traffic_vehicles[:]:
            try:
                if vehicle.is_alive:
                    vehicle.destroy()
                    destroyed_count += 1
            except:
                pass
        print(f"✓ Destroyed {destroyed_count} vehicles")
        
        self.traffic_vehicles.clear()
        self.vehicle_history.clear()
        
        # Spawn new traffic
        self._spawn_traffic()
        
        # Reset simulation state
        self.current_step = 0
        self.intersection_phases.fill(NS_GREEN)
        self.phase_timers.fill(0)
        self.red_phase_timers.fill(0)
        self.target_phases.fill(NS_GREEN)
        
        # Reset episode statistics
        self.episode_stats = {
            'total_wait_time': 0,
            'total_vehicles_stopped': 0,
            'phase_changes': 0,
            'avg_speed': 0.0
        }
        
        # Warm up simulation
        print("Warming up simulation...")
        for _ in range(5):
            self.world.tick()
        print("✓ Simulation warmed up")
        
        # Compute initial observations
        observations = self._compute_observations()
        
        # Initialize last_waiting_vehicles from observations
        for agent_id in self.agents:
            obs = observations[agent_id]
            # Count vehicles from observation (indices 0-1 are vehicle counts)
            vehicle_count = int(np.sum(obs[0:2]))
            self.last_waiting_vehicles[agent_id] = vehicle_count
        
        self.episode_count += 1
        
        print(f"✓ Reset complete - Episode {self.episode_count}")
        print(f"{'='*70}\n")
        
        return observations, self.infos

    def step(self, actions):
        """
        Execute one step of the environment.
        
        Args:
            actions (dict): Dictionary mapping agent_id to action array
            
        Returns:
            tuple: (observations, rewards, terminations, truncations, infos)
        """
        # Handle empty action dict (all agents done)
        if not actions:
            self.agents = []
            return {}, {}, {}, {}, {}
        
        # Validate actions
        for agent_id, action in actions.items():
            if agent_id not in self.agents:
                raise ValueError(f"Invalid agent_id: {agent_id}")
            if not np.issubdtype(type(action), np.integer):
                raise ValueError(f"Invalid action format for {agent_id}: {action}")
        
        # Apply actions and get phase changes
        phase_changes = self._update_and_apply_phases(actions)
        
        # Step simulation
        try:
            self.world.tick()
        except Exception as e:
            warnings.warn(f"Error ticking world: {e}")
        
        self.current_step += 1
        
        # Compute new observations and rewards
        # NOTE: _compute_rewards now calls _compute_observations internally
        rewards = self._compute_rewards(phase_changes)
        observations = self._compute_observations() # Re-compute for return
        
        # Check if episode is done
        env_done = self.current_step >= self.episode_length
        
        # Set termination and truncation flags
        terminations = {agent_id: False for agent_id in self.agents}
        truncations = {agent_id: env_done for agent_id in self.agents}
        infos = {agent_id: {} for agent_id in self.agents}
        
        # Add episode statistics to info on completion
        if env_done:
            for agent_id in self.agents:
                infos[agent_id]['episode'] = {
                    'r': self.cumulative_rewards[agent_id],
                    'l': self.current_step,
                    'phase_changes': self.episode_stats['phase_changes'],
                    'avg_waiting': self.episode_stats['total_vehicles_stopped'] / max(self.current_step, 1)
                }
            
            # Print episode summary
            print(f"\n{'='*70}")
            print(f"EPISODE {self.episode_count} COMPLETE")
            print(f"{'='*70}")
            print(f"Steps: {self.current_step}")
            print(f"Total Phase Changes: {self.episode_stats['phase_changes']}")
            print(f"Avg Vehicles Stopped: {self.episode_stats['total_vehicles_stopped'] / max(self.current_step, 1):.2f}")
            
            total_reward = sum(self.cumulative_rewards.values())
            print(f"Total Reward (All Agents): {total_reward:.2f}")
            print(f"Avg Reward Per Agent: {total_reward / max(len(self.agents), 1):.2f}")
            print(f"{'='*70}\n")
            
            # Clear agents list to signal episode end
            self.agents = []
        
        return observations, rewards, terminations, truncations, infos

    def render(self):
        """
        Render the environment (CARLA handles visualization).
        Since CARLA is already rendering in the simulator, this is a no-op.
        """
        pass

    def close(self):
        """
        Clean up environment resources.
        Note: The singleton manager handles the main client connection.
        """
        if self._is_closed:
            return
        
        print("\n" + "="*70)
        print("CLOSING CARLA TRAFFIC ENVIRONMENT")
        print("="*70)
        
        # Clean up traffic vehicles
        vehicle_count = 0
        print("Destroying traffic vehicles...")
        try:
            for vehicle in self.traffic_vehicles[:]:
                try:
                    if vehicle.is_alive:
                        vehicle.destroy()
                        vehicle_count += 1
                except Exception as e:
                    pass
            print(f"✓ Destroyed {vehicle_count} vehicles")
        except Exception as e:
            print(f"✗ Vehicle cleanup error: {e}")
        
        self.traffic_vehicles.clear()
        self.vehicle_history.clear()
        
        # Reset traffic lights to default state
        print("Resetting traffic lights...")
        try:
            all_lights = self.world.get_actors().filter('traffic.traffic_light')
            for tl in all_lights:
                try:
                    tl.set_state(carla.TrafficLightState.Red)
                except:
                    pass
            print("✓ Traffic lights reset to Red")
        except Exception as e:
            print(f"✗ Traffic light reset error: {e}")
        
        self._is_closed = True
        
        print("="*70)
        print("ENVIRONMENT CLOSED")
        print("="*70 + "\n")

    def state(self):
        """
        Return the current state of the environment.
        Required by PettingZoo API.
        
        Returns:
            dict: Current observations for all agents
        """
        return self._compute_observations()

    def observation_spaces(self):
        """Return observation spaces for all agents."""
        return {agent: self.observation_space(agent) for agent in self.possible_agents}

    def action_spaces(self):
        """Return action spaces for all agents."""
        return {agent: self.action_space(agent) for agent in self.possible_agents}

    def get_episode_stats(self):
        """
        Get current episode statistics.
        
        Returns:
            dict: Episode statistics including rewards, wait times, etc.
        """
        stats = self.episode_stats.copy()
        stats['cumulative_rewards'] = self.cumulative_rewards.copy()
        stats['current_step'] = self.current_step
        stats['episode_count'] = self.episode_count
        stats['num_vehicles'] = len(self.traffic_vehicles)
        return stats

    def get_intersection_info(self, intersection_id):
        """
        Get detailed information about a specific intersection.
        
        Args:
            intersection_id (int): Intersection index
            
        Returns:
            dict: Information about the intersection
        """
        if intersection_id >= self.num_intersections:
            raise ValueError(f"Invalid intersection_id: {intersection_id}")
        
        idx = intersection_id
        agent_id = self.possible_agents[idx]
        centroid = self.centroids[idx]
        
        # Get nearby vehicles
        nearby_vehicles = self._get_vehicles_near_intersection(centroid)
        
        # Get phase info
        phase_names = {
            NS_GREEN: "NS_GREEN", EW_GREEN: "EW_GREEN",
            YELLOW_TRANSITION_TO_EW: "YELLOW_TO_EW",
            YELLOW_TRANSITION_TO_NS: "YELLOW_TO_NS",
            ALL_RED: "ALL_RED"
        }
        current_phase = self.intersection_phases[idx]
        phase_timer = self.phase_timers[idx]
        
        return {
            'agent_id': agent_id,
            'intersection_id': intersection_id,
            'centroid': {'x': centroid.x, 'y': centroid.y, 'z': centroid.z},
            'nearby_vehicles': len(nearby_vehicles),
            'current_phase': phase_names.get(current_phase, "UNKNOWN"),
            'phase_timer': int(phase_timer),
            'red_timers': {
                'NS': int(self.red_phase_timers[idx, 0]),
                'EW': int(self.red_phase_timers[idx, 1])
            },
            'cumulative_reward': self.cumulative_rewards.get(agent_id, 0.0),
            'waiting_vehicles': self.last_waiting_vehicles.get(agent_id, 0)
        }

    def __repr__(self):
        """String representation of the environment."""
        return (f"<CarlaTrafficEnv(town={self.town}, agents={self.num_intersections}, "
                f"vehicles={self.num_traffic_vehicles}, episode={self.episode_count})>")


# Utility function for testing
def test_environment(num_steps=100, num_vehicles=40):
    """
    Test the environment with random actions.
    
    Args:
        num_steps (int): Number of steps to run
        num_vehicles (int): Number of traffic vehicles
    """
    print("\n" + "="*70)
    print("TESTING CARLA TRAFFIC ENVIRONMENT (FINAL VERSION)")
    print("="*70 + "\n")
    
    try:
        # Create environment
        env = CarlaTrafficEnv(num_traffic_vehicles=num_vehicles, episode_length=num_steps)
        
        # Reset environment
        observations, infos = env.reset()
        
        print(f"Environment created successfully!")
        print(f"Number of agents: {len(env.agents)}")
        print(f"Observation space: {env.observation_space(env.agents[0])}")
        print(f"Action space: {env.action_space(env.agents[0])}")
        
        # Run random actions
        print(f"\nRunning {num_steps} steps with random actions...")
        
        for step in range(num_steps):
            # Sample random actions
            actions = {
                agent: env.action_space(agent).sample() 
                for agent in env.agents
            }
            
            # Step environment
            observations, rewards, terminations, truncations, infos = env.step(actions)
            
            # Print progress
            if (step + 1) % 20 == 0:
                total_reward = sum(rewards.values()) if rewards else 0
                info = env.get_intersection_info(0)
                print(f"  Step {step + 1}/{num_steps} - Total Reward: {total_reward:.2f} "
                      f"- Int 0 Phase: {info['current_phase']} ({info['phase_timer']} steps)")
            
            # Check if episode is done
            if not env.agents:
                print(f"  Episode completed at step {step + 1}")
                break
        
        # Print final statistics
        stats = env.get_episode_stats()
        print(f"\nFinal Statistics:")
        print(f"  Total Steps: {stats['current_step']}")
        print(f"  Phase Changes: {stats['phase_changes']}")
        print(f"  Active Vehicles: {stats['num_vehicles']}")
        
        # Print intersection info
        print(f"\nIntersection States:")
        for i in range(min(3, env.num_intersections)):  # Print first 3 intersections
            info = env.get_intersection_info(i)
            print(f"  Intersection {i}:")
            print(f"    Nearby Vehicles: {info['nearby_vehicles']}")
            print(f"    Waiting Vehicles: {info['waiting_vehicles']}")
            print(f"    Cumulative Reward: {info['cumulative_reward']:.2f}")
        
        # Close environment
        env.close()
        
        print("\n" + "="*70)
        print("TEST COMPLETED SUCCESSFULLY")
        print("="*70 + "\n")
        
        return True
        
    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    """Run environment test when executed directly."""
    import sys
    
    print("\n[INFO] Make sure CARLA server is running on localhost:2000")
    print("[INFO] Starting test in 3 seconds...")
    time.sleep(3)
    
    # Run test
    success = test_environment(num_steps=200, num_vehicles=50)
    
    sys.exit(0 if success else 1)