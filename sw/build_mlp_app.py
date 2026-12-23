# Step 8 of the roadmap: build the bare-metal platform and MLP app with Vitis.
#
# Run from the repo root (Windows):
#   vitis.bat -s sw/build_mlp_app.py
#
# Creates (or reuses) the workspace sw/ws with:
#   mlp_platform  standalone platform from vivado/out/mlp_zybo.xsa, ARM core ps7_cortexa9_0
#   mlp_app       app from sw/mlp_app_src/main.cpp + model/ref/mlp_ref.cpp
# and builds both. The ELF ends up at sw/ws/mlp_app/build/mlp_app.elf.
#
# Sources are copied into the app on every run, so edit them in sw/mlp_app_src
# and model/ref, not inside sw/ws.
#
# On Windows the Vitis server (a java.exe running com.xilinx.rigel.app.RigelApp)
# can keep running after this script ends and keep sw/ws locked. If the next
# run fails with "The workspace ... is already in use", end that java.exe
# process (Task Manager) and run again.

import glob
import os

import vitis

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
WS = f"{ROOT}/sw/ws"
XSA = f"{ROOT}/vivado/out/mlp_zybo.xsa"
PLAT, APP = "mlp_platform", "mlp_app"
CPU, DOMAIN = "ps7_cortexa9_0", "standalone_ps7_cortexa9_0"

os.makedirs(WS, exist_ok=True)
client = vitis.create_client()
client.set_workspace(WS)
names = [c["name"] for c in client.list_components()]

# ---- Platform -----------------------------------------------------------------
if PLAT not in names:
    platform = client.create_platform_component(
        name=PLAT, hw_design=XSA, os="standalone", cpu=CPU, domain_name=DOMAIN)
else:
    platform = client.get_component(name=PLAT)
rc = platform.build()
status = f"{WS}/{PLAT}/export/.buildstatus"
ok = rc == 0 and os.path.isfile(status) and "export=SUCCESS" in open(status).read()
print("PLATFORM_BUILD_RC", rc, "SUCCESS", ok)
if not ok:
    vitis.dispose()
    raise SystemExit("platform build failed")

# ---- Application ----------------------------------------------------------------
xpfm = f"{WS}/{PLAT}/export/{PLAT}/{PLAT}.xpfm"
if APP not in names:
    app = client.create_app_component(
        name=APP, platform=xpfm, domain=DOMAIN, template="empty_application")
else:
    app = client.get_component(name=APP)

app.import_files(from_loc=f"{ROOT}/sw/mlp_app_src", files=["main.cpp"], dest_dir_in_cmp="src")
app.import_files(from_loc=f"{ROOT}/model/ref", files=["mlp_ref.cpp"], dest_dir_in_cmp="src")
app.set_app_config(key="USER_INCLUDE_DIRECTORIES",
                   values=[f"{ROOT}/model/headers", f"{ROOT}/model/ref"])
# -O2 so the ARM baseline is a fair comparison (the default is -O0).
app.set_app_config(key="USER_COMPILE_OPTIMIZATION_LEVEL", values=["-O2"])

rc = app.build()
elfs = glob.glob(f"{WS}/{APP}/build/**/*.elf", recursive=True)
elf = max(elfs, key=os.path.getsize) if elfs else None
print("APP_BUILD_RC", rc, "ELF", elf)

vitis.dispose()
