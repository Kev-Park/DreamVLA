# Hardware deployment

This directory contains G1 robot resources, MuJoCo playback, and hardware
controllers. Train and export a task-compatible policy before using deployment
scripts. Policy weights are not bundled.

## Prepare the policy and environment

Place your exported policy under `deploy/policies`, or set an external
`policy_path` in the deployment YAML. Match articulation, joint order, observation
layout, action scale, control rate, gains, and initial pose. Upper-body (`UB`)
and full-body policies use different controllers and configuration files.

Install the robot SDK and dependencies imported by the selected deployment
script on the deployment host. Simulation training uses the root
[managed environments](../docs/ENVIRONMENTS.md); hardware communication and
camera/perception services are configured separately.

## MuJoCo playback

From the repository root:

```bash
cd Sim2Real/deploy/deploy_mujoco
python deploy_mujoco_Pick.py g1_full_body.yaml
```

Select the task-specific script and matching configuration. Use `g1.yaml` for
upper-body controllers and `g1_full_body.yaml` for full-body controllers where
provided. Inspect the configured model/policy paths before starting playback.

## Hardware preparation

Test the matching policy in MuJoCo first. Use a support gantry, an accessible
stop control, and a clear operating area. Confirm the controller mode and network
interface before enabling policy actions.

1. Connect the deployment host to the G1 over Ethernet and configure the network
   according to Unitree's instructions. Record the interface name, such as `enp3s0`.
2. Install and start [Unitree's Inspire hand service](https://github.com/unitreerobotics/dfx_inspire_service)
   on the robot when using the Inspire hands:

   ```bash
   sudo ./inspire_g1
   ```

3. Configure the neck camera and target localization. The controller's camera
   offsets (`LOC_X`, `LOC_Y`, `LOC_Z`) must match the mounting geometry.
   [RealSense Python setup](https://dev.realsenseai.com/docs/python2) applies to
   the D435i configuration. Changing camera orientation requires updating the
   coordinate transform, not only translation offsets.

The scripts can use a manually specified `TARGET_LOC` with `obj="none"`, or
object localization through GRID Cortex. For the latter, obtain your own
[GRID account/key](https://grid.generalrobotics.dev/) and configure the client:

```bash
pip install grid-cortex-client
export CORTEX_API_KEY='YOUR_GRID_CORTEX_API_KEY'
```

Keep credentials out of source files. Set the selected task script's object
prompt and target settings for the scene.

## Upper-body controllers

Upper-body policies use Unitree's lower-body controller to stabilize the pelvis.
With the robot supported and startup complete, the controller sequence is:

| Input | Mode/action |
| --- | --- |
| `L2 + Y`, then `L2 + B` | Standing preparation |
| `L2 + up` | Locked standing; establish foot support |
| `R1 + X` | Walking mode for positioning |

From `Sim2Real/deploy/deploy_real`, start the selected controller:

```bash
python deploy_real_Pick_UB.py enp3s0 g1.yaml
```

The deployment script enters zero-torque mode. Press `start` to move to the
default pose. When using object localization, verify its selected object before
closing the preview with `q`. Press `A` to start the policy. Press `select` to
exit the policy and return to its default state.

Other upper-body scripts cover button press, punching, drawer opening, and
top-down pick. Select the script corresponding to the trained policy.

## Full-body controllers

Enter Unitree debug mode with `L2 + R2` after startup; the joints enter damping.
With the robot supported, run the selected full-body controller:

```bash
python deploy_real_Pick.py enp3s0 g1_full_body.yaml
```

Press `start` to reach the default pose, establish foot support, then press `A`
for standing. Confirm balance and target localization before pressing `B` to
execute the policy. `select` exits to damping. Full-body scripts also cover
bimanual pick, squat, and squat/drawer interactions. Configure policy duration
and target settings for the selected task.
