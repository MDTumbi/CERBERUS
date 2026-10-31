
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

print("Connecting to CoppeliaSim...")

client = RemoteAPIClient('localhost', 23000)
sim = client.require('sim')

print("\n========== CERBERUS SCENE INSPECTOR ==========")

# Get all objects in the current scene
objects = sim.getObjectsInTree(
    sim.handle_scene,
    sim.handle_all,
    0
)

print("Total objects found:", len(objects))

for obj in objects:
    try:
        name = sim.getObjectAlias(obj, 1)
        obj_type = sim.getObjectType(obj)

        print(f"Object: {name} | Type: {obj_type}")

    except Exception as error:
        print("Could not inspect object:", error)

print("\n========== INSPECTION COMPLETE ==========")
