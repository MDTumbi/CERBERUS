
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

client = RemoteAPIClient('localhost', 23000)
sim = client.require('sim')

objects = sim.getObjectsInTree(
    sim.handle_scene,
    sim.handle_all,
    0
)

print("\n========== CERBERUS SENSOR SCAN ==========")

for obj in objects:
    obj_type = sim.getObjectType(obj)
    name = sim.getObjectAlias(obj, 1)

    if obj_type == 9:
        print("[VISION SENSOR]", name)

    elif obj_type == 5:
        print("[PROXIMITY SENSOR]", name)

    elif obj_type == 1:
        print("[JOINT]", name)

print("\n========== SCAN COMPLETE ==========")
