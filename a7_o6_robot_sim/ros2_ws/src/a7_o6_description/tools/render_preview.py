"""Render the delivered URDF itself at zero pose; no dynamics or hardware I/O."""
from pathlib import Path
import ctypes
import ctypes.util
import tempfile
import xml.etree.ElementTree as ET

import mujoco
from PIL import Image

package = Path(__file__).resolve().parents[1]
robot = ET.parse(package / "urdf/a7_o6_full.urdf").getroot()
temporary = tempfile.TemporaryDirectory(prefix="a7_o6_preview_")
assimp = ctypes.CDLL(ctypes.util.find_library("assimp"))
assimp.aiImportFile.argtypes = [ctypes.c_char_p, ctypes.c_uint]
assimp.aiImportFile.restype = ctypes.c_void_p
assimp.aiExportScene.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
assimp.aiExportScene.restype = ctypes.c_int
assimp.aiReleaseImport.argtypes = [ctypes.c_void_p]
converted = {}
for mesh in robot.findall(".//mesh"):
    path = package / mesh.get("filename").removeprefix("package://a7_o6_description/")
    if path.suffix == ".glb":
        # MuJoCo's URDF importer lacks GLB support; use the same Assimp library
        # as RViz to flatten the visual mesh to a temporary geometry-only OBJ.
        if path not in converted:
            scene = assimp.aiImportFile(str(path).encode(), 0x8 | 0x100)
            assert scene, f"Assimp cannot read {path}"
            target = Path(temporary.name) / (path.stem + ".obj")
            try:
                assert assimp.aiExportScene(scene, b"objnomtl", str(target).encode(), 0) == 0
            finally:
                assimp.aiReleaseImport(scene)
            converted[path] = target
        path = converted[path]
    mesh.set("filename", str(path))
extension = ET.SubElement(robot, "mujoco")
ET.SubElement(extension, "compiler", discardvisual="false", fusestatic="false")
model = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
assert model.nq == 36, "URDF importer removed a movable joint"
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
model.vis.global_.offwidth, model.vis.global_.offheight = 1200, 900
model.vis.headlight.ambient[:] = .45
model.vis.headlight.diffuse[:] = .65
camera = mujoco.MjvCamera()
mujoco.mjv_defaultCamera(camera)
camera.lookat[:] = [0., 0., .76]
camera.distance, camera.azimuth, camera.elevation = 2.5, 155, -8
options = mujoco.MjvOption()
options.geomgroup[0] = False  # URDF collision geometry is group 0; show visual group 1.
with mujoco.Renderer(model, width=1200, height=900) as renderer:
    renderer.update_scene(data, camera, scene_option=options)
    target = package / "validation/full_robot.png"
    Image.fromarray(renderer.render()).save(target)
    print(target)
temporary.cleanup()
