
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

print("Connecting to CoppeliaSim...")

try:
    # Connect to the simulator
    client = RemoteAPIClient()

    # Access the simulator API
    sim = client.require('sim')

    print("================================")
    print("CERBERUS CONNECTION SUCCESSFUL")
    print("================================")

    # Read simulation time
    simulation_time = sim.getSimulationTime()

    print("Simulation Time:", simulation_time)
    print("CoppeliaSim is communicating with Python!")

except Exception as error:
    print("CONNECTION FAILED")
    print("Error:", error)
