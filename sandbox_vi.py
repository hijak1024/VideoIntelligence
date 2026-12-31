"""Run only via factory-startup Blender. No external input, scripts or assets."""
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add()
cube=bpy.context.object
assert len(cube.data.vertices)==8
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.subdivide(number_cuts=1)
bpy.ops.object.mode_set(mode="OBJECT")
assert len(cube.data.vertices)==26 and len(cube.data.polygons)==24
print("VI_PROOF_8_26_24",bpy.app.version_string)
