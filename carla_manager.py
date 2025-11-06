# carla_manager.py (ROBUST & FIXED)
import carla
import atexit
import threading
import time

class CarlaManager:
    """
    A thread-safe singleton class to manage a single, persistent connection to the CARLA server.
    This avoids errors caused by repeatedly creating and destroying carla.Client instances.
    """
    _instance = None
    _lock = threading.Lock()
    _initialized = False

    def __new__(cls, host='localhost', port=2000):
        """Thread-safe singleton instantiation."""
        if cls._instance is None:
            with cls._lock:
                # Double-checked locking pattern
                if cls._instance is None:
                    cls._instance = super(CarlaManager, cls).__new__(cls)
        return cls._instance

    def __init__(self, host='localhost', port=2000):
        """
        Initialize the CARLA connection only once.
        Subsequent calls with different parameters will be ignored with a warning.
        """
        # Prevent re-initialization
        if CarlaManager._initialized:
            if hasattr(self, '_host') and hasattr(self, '_port'):
                if self._host != host or self._port != port:
                    print(f"WARNING: CarlaManager already initialized with {self._host}:{self._port}. "
                          f"Ignoring new parameters {host}:{port}.")
            return
        
        with CarlaManager._lock:
            # Double-check initialization status
            if CarlaManager._initialized:
                return
                
            print("=" * 70)
            print("INITIALIZING SINGLETON CARLA MANAGER")
            print("=" * 70)
            
            self._host = host
            self._port = port
            self.client = None
            self._connection_attempts = 0
            self._max_attempts = 3
            
            # Attempt to connect to CARLA server
            self._connect_to_server()
            
            # Register cleanup function
            atexit.register(self.cleanup)
            
            CarlaManager._initialized = True
            print("✓ CARLA Manager initialization complete\n")

    def _connect_to_server(self):
        """Attempt to connect to CARLA server with retries."""
        while self._connection_attempts < self._max_attempts:
            try:
                self._connection_attempts += 1
                print(f"Attempt {self._connection_attempts}/{self._max_attempts}: "
                      f"Connecting to CARLA server at {self._host}:{self._port}...")
                
                self.client = carla.Client(self._host, self._port)
                self.client.set_timeout(30.0)
                
                # Validate connection by getting server version
                server_version = self.client.get_server_version()
                client_version = self.client.get_client_version()
                
                print(f"✓ Successfully connected to CARLA server")
                print(f"  - Server version: {server_version}")
                print(f"  - Client version: {client_version}")
                print(f"  - Host: {self._host}")
                print(f"  - Port: {self._port}")
                
                return
                
            except RuntimeError as e:
                error_msg = str(e)
                if self._connection_attempts < self._max_attempts:
                    print(f"✗ Connection failed: {error_msg}")
                    print(f"  Retrying in 2 seconds...")
                    time.sleep(2)
                else:
                    print("\n" + "=" * 70)
                    print("FATAL ERROR: Could not connect to CARLA server")
                    print("=" * 70)
                    print(f"Error: {error_msg}\n")
                    print("Please ensure:")
                    print("  1. CARLA server is running (CarlaUE4.exe or ./CarlaUE4.sh)")
                    print(f"  2. Server is listening on {self._host}:{self._port}")
                    print("  3. No firewall is blocking the connection")
                    print("  4. Port is not already in use by another process")
                    print("=" * 70)
                    
                    # Clean up the singleton state on failure
                    CarlaManager._instance = None
                    CarlaManager._initialized = False
                    raise ConnectionError(f"Failed to connect to CARLA server at {self._host}:{self._port} "
                                        f"after {self._max_attempts} attempts") from e
            
            except Exception as e:
                print("\n" + "=" * 70)
                print("UNEXPECTED ERROR during CARLA connection")
                print("=" * 70)
                print(f"Error type: {type(e).__name__}")
                print(f"Error message: {e}")
                print("=" * 70)
                
                # Clean up the singleton state on failure
                CarlaManager._instance = None
                CarlaManager._initialized = False
                raise

    def get_client(self):
        """
        Get the CARLA client instance.
        
        Returns:
            carla.Client: The CARLA client instance
            
        Raises:
            RuntimeError: If manager not properly initialized
        """
        if not hasattr(self, 'client') or self.client is None:
            raise RuntimeError(
                "CarlaManager not properly initialized. "
                "Client connection was not established."
            )
        return self.client

    def get_world(self):
        """
        Get the current CARLA world.
        
        Returns:
            carla.World: The current CARLA world instance
        """
        return self.get_client().get_world()
    
    def is_connected(self):
        """
        Check if the manager is connected to CARLA server.
        
        Returns:
            bool: True if connected, False otherwise
        """
        try:
            if self.client is not None:
                # Try to get server version as a connection test
                self.client.get_server_version()
                return True
        except:
            pass
        return False

    def reload_world(self, town=None):
        """
        Reload the current world or load a specific town.
        
        Args:
            town (str, optional): Town name to load (e.g., 'Town05')
            
        Returns:
            carla.World: The reloaded world instance
        """
        try:
            client = self.get_client()
            if town:
                print(f"Loading world: {town}...")
                world = client.load_world(town)
            else:
                print("Reloading current world...")
                world = client.reload_world()
            print("✓ World loaded successfully")
            return world
        except Exception as e:
            print(f"✗ Error loading world: {e}")
            raise

    def cleanup(self):
        """
        Clean up CARLA resources and reset synchronous mode.
        Called automatically on script exit via atexit.
        """
        print("\n" + "=" * 70)
        print("CARLA MANAGER CLEANUP")
        print("=" * 70)
        
        try:
            if not hasattr(self, 'client') or self.client is None:
                print("  - No active client connection to clean up")
                return
                
            # Try to get world and disable synchronous mode
            try:
                world = self.get_world()
                settings = world.get_settings()
                
                if settings.synchronous_mode:
                    print("  - Disabling synchronous mode...")
                    settings.synchronous_mode = False
                    world.apply_settings(settings)
                    print("  ✓ Synchronous mode disabled")
                else:
                    print("  - Synchronous mode already disabled")
                    
            except Exception as e:
                print(f"  ✗ Could not disable synchronous mode: {e}")
            
            # Destroy all actors spawned by this client (optional)
            try:
                world = self.get_world()
                actors = world.get_actors()
                vehicle_count = len(actors.filter('vehicle.*'))
                if vehicle_count > 0:
                    print(f"  - Note: {vehicle_count} vehicles still in world")
                    print("    (These will be cleaned up by environment.close())")
            except Exception as e:
                print(f"  ✗ Could not query actors: {e}")
                
        except Exception as e:
            print(f"  ✗ Error during cleanup: {e}")
            
        finally:
            print("=" * 70)
            print("CLEANUP COMPLETE")
            print("=" * 70)

    @classmethod
    def reset_singleton(cls):
        """
        Reset the singleton instance. USE WITH CAUTION!
        This should only be called in testing scenarios or when you need to
        completely reinitialize the connection with different parameters.
        """
        with cls._lock:
            if cls._instance is not None:
                try:
                    cls._instance.cleanup()
                except:
                    pass
            cls._instance = None
            cls._initialized = False
            print("CarlaManager singleton has been reset")

    def __repr__(self):
        """String representation of the manager."""
        status = "connected" if self.is_connected() else "disconnected"
        return f"<CarlaManager({self._host}:{self._port}) - {status}>"


def get_carla_manager(host='localhost', port=2000):
    """
    Get or create the singleton CARLA manager instance.
    
    Args:
        host (str): CARLA server host address
        port (int): CARLA server port number
        
    Returns:
        CarlaManager: The singleton manager instance
        
    Raises:
        ConnectionError: If connection to CARLA server fails
    """
    return CarlaManager(host=host, port=port)


# Module-level test function
def test_connection(host='localhost', port=2000):
    """
    Test the CARLA connection without creating the singleton.
    
    Args:
        host (str): CARLA server host
        port (int): CARLA server port
        
    Returns:
        bool: True if connection successful, False otherwise
    """
    try:
        print(f"Testing CARLA connection to {host}:{port}...")
        test_client = carla.Client(host, port)
        test_client.set_timeout(10.0)
        version = test_client.get_server_version()
        print(f"✓ Connection successful! Server version: {version}")
        return True
    except Exception as e:
        print(f"✗ Connection failed: {e}")
        return False


if __name__ == "__main__":
    """Test the CarlaManager singleton."""
    print("Testing CarlaManager...\n")
    
    try:
        # Test connection first
        if not test_connection():
            print("\nPlease start the CARLA server before running this test.")
            exit(1)
        
        print("\nCreating CarlaManager instance...")
        manager = get_carla_manager()
        
        print("\nGetting client...")
        client = manager.get_client()
        print(f"Client: {client}")
        
        print("\nGetting world...")
        world = manager.get_world()
        print(f"World: {world}")
        
        print("\nManager status:")
        print(f"  {manager}")
        print(f"  Connected: {manager.is_connected()}")
        
        print("\nTrying to create another instance (should return same instance)...")
        manager2 = get_carla_manager()
        print(f"Same instance: {manager is manager2}")
        
        print("\n✓ All tests passed!")
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        raise