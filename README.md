# Crucible

**A ground-up, ultra-compact 3D multi-physics engineering simulator written in [Blood](https://github.com/anomalyco/blood).**

Crucible simulates real-world mechanical, structural, thermal, electrical, aerodynamic, and energetic physics in SI units — spanning from mortared medieval stone keeps and wind-loaded steel truss bridges down to custom multi-layer 2D/3D PCBs powering flyable quadcopter drones armed with electrically detonated explosives — while supporting arbitrary **Binary & ASCII STL import** with full material selection and internal 3D thermal/electrical/stress cell simulation.

---

## Download & Run (No Build Required)

Download the latest portable release from **[GitHub Releases](https://github.com/zncraig108-star/crucible/releases/latest)** (~4–5 MB compressed, 0 KB disk textures):

- **Windows x86-64 (`.zip`):**
  1. Download `crucible-v0.1.0-windows-x86_64.zip` and extract the entire folder (keep `crucible.exe` and `wgpu_native.dll` together).
  2. Double-click `crucible.exe` or `Run Crucible.bat` (also includes `Run Blast Range (Drone + C4).bat` and `Run Circuit Foundry (PCB Lab).bat`).
  3. *If Windows SmartScreen warns about an unsigned open-source build, click **More info → Run anyway**.*
- **Linux x86-64 (`.tar.gz`):**
  ```sh
  tar -xzf crucible-v0.1.0-linux-x86_64.tar.gz
  cd crucible-v0.1.0-linux-x86_64
  ./run.sh
  ```

---

## Highlights

- **100% Mathematical Procedural HD PBR Graphics (0 KB of Disk Textures):** Analytical triplanar WGSL shaders (`wgpu-native` v29) generate infinite-resolution surfaces — brushed steel/copper anisotropy, running-bond brick & lime mortar, granite veining, concrete aggregate, concentric wood grain, 2×2 carbon-fiber twill, FR-4 woven fiberglass & copper traces — with finite-difference micro-normal bump mapping, PCF soft shadows, sky dome + IBL, contact AO, blackbody thermal incandescence, HDR ACES bloom, and 7 scientific diagnostic overlays.
- **Zero-Restart Live Settings:** Adjust Render Scale (50%–200%), Procedural HD Detail (1–4 octaves), Shadow Map Resolution (512–4096), MSAA (1x/4x), Contact SSAO, HDR Bloom, Exposure, Overlay Mode & Blend, Gravity Preset (Earth/Moon/Mars/Zero-G), Wind Speed, Time Scale (`0.0001x`–`2.0x`), Debris Budget, Camera FOV, and SI/Imperial units live on the very next frame with zero application restart.
- **64+ Real-World Physical Materials + Custom JSON Registry:** Metals, masonry/stone/ceramics, composites/PCB substrates/polymers, woods/organics, fuels/LiPo pouch cells, and energetics (Black Powder, Smokeless, TNT, C4/RDX, PETN, ANFO, Thermite) with temperature-dependent resistivity $\rho(T)$, thermal structural softening, melting, ignition, and detonation kinetics.
- **Multi-Physics STL Ingestion:** Parses Binary & ASCII `.stl` files, computes exact closed-mesh volume, center of mass, and 3×3 inertia tensor via the signed-tetrahedron divergence theorem, extracts convex hull support vertices, and voxelizes an internal 3D thermal/electrical/stress cell grid.
- **2D/3D PCB Designer, Real-Time MNA Circuit Solver & Sandboxed Lua 5.1 MCU:** Route multi-layer copper traces (with exact temperature-dependent resistance, IPC-2221 ampacity, and real trace fusing/burnout), simulate resistors, capacitors, inductors, LEDs, MOSFETs, fuses, LiPo packs, brushless ESCs/motors, and Nichrome electric blasting caps, and run either built-in cascaded PID or sandboxed `pkg/lua` flight-controller firmware.

---

## The 7 Branded Proving Ground Modes

1. **Open Crucible** — Unrestricted omni proving ground: all 64+ materials, STL importer, circuits, flight & energetics.
2. **Circuit Foundry** — EE & multi-layer 2D/3D PCB lab with live MNA oscilloscope, thermal IR hotspots, fuse & copper trace burnout.
3. **Span Works** — Bridge & civil structural engineering: steel S355 Warren trusses, tension/compression/shear stress heatmaps, crosswind gusts & rolling load tests.
4. **Citadel & Siege** — Medieval masonry & siegecraft: dry-stone & mortared granite/limestone keeps, working counterweight trebuchets & black-powder kegs.
5. **Aero Lab** — Drones, propulsion & robotics: carbon-fiber airframes, 6S LiPo + PCB + 4 BLHeli ESCs + BEM propellers + PID/Lua flight stabilization.
6. **Blast Range** — Energetics & demolition range featuring the **capstone flyable quadcopter armed with a custom PCB, wired 6S LiPo, N-MOSFET firing channel, Nichrome electric blasting cap, and C4 payload** facing a mortared brick & concrete target bunker.
7. **Materials Bench** — Metallurgy, thermal conductivity, fracture toughness & multi-material STL comparison rig.

---

## Building & Running

### Prerequisites
- **Blood `0.0.29`** (`curl -fsSL https://blood-lang.org/install.sh | sh`)
- **Linux:** Clang 19+, Vulkan driver (hardware or Mesa Lavapipe), `wgpu-native` v29, and dev packages for Wayland, XCB, `xkbcommon`, FreeType, HarfBuzz, and Fontconfig.
- **macOS:** Apple Silicon with Xcode Command Line Tools 16.3+ and `wgpu-native` v29.

### Build, Test & Launch
```sh
. ./scripts/env.sh
blood check
blood test --all-reaching
blood build crucible.main -o ./crucible

# Launch interactive native desktop window
./crucible

# Launch directly into a mode (e.g. Blast Range)
./crucible --mode blast_range

# Headless GPU PNG capture (works with Mesa Lavapipe or hardware Vulkan/Metal)
./crucible --headless-render out.png --frames 2 --mode citadel_siege --steps 20
./crucible --headless-render blast.png --frames 2 --mode blast_range --overlay thermal --steps 60 --detonate

# Headless physics simulation benchmark
./crucible --sim-bench --mode blast_range --steps 80 --detonate
```

---

## Workspace Layout

| Package | Caps | Responsibility |
|---|---|---|
| `pkg/crucible_materials` | `[]` | 64+ SI physical materials, temperature/softening/blackbody laws, JSON custom materials |
| `pkg/crucible_stl` | `[]` | Binary/ASCII STL parser, exact divergence-theorem inertia tensor, 3D multi-physics cell voxelizer |
| `pkg/crucible_physics` | `[]` | 6-DOF rigid bodies, XPBD breakable tension/compression/shear joints, dynamic fracture & debris cap |
| `pkg/crucible_thermo` | `[]` | 3D Fourier conduction (bodies + STL cells), wind convection, radiation, bulk electrical short-circuits |
| `pkg/crucible_electronics` | `[]` | Multi-layer 2D/3D PCB, MNA circuit solver, trace/fuse burnout, electric igniters, PID & `pkg/lua` MCU |
| `pkg/crucible_aero_blast` | `[]` | 3D wind/gust field, BEM rotor thrust/torque/ground-effect, Friedlander blast waves & particles |
| `pkg/crucible_render` | FFI | `wgpu-native` v29 C23/WGSL mathematical HD procedural PBR 3D renderer + zero-restart live settings |
| `pkg/crucible_modes` | `[]` | 7 branded Proving Ground modes, challenges, playable showcases, portable JSON blueprints |
| `app/crucible` | Host | Native Blood `pkg/ui` desktop app, 2D PCB editor canvas, live settings drawer & CLI |
