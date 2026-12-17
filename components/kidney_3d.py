import streamlit.components.v1 as components


def render_3d_kidney_lab(height: int = 585):
    html_code = """
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <style>
        body {
          margin: 0;
          background: transparent;
          font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
          color: #F5E9E4;
          overflow: hidden;
        }
        .stage {
          position: relative;
          width: 100%;
          height: 570px;
          border-radius: 22px;
          background: radial-gradient(circle at 50% 44%, #6D2136 0%, #3D101D 48%, #1C060D 100%);
          border: 1px solid rgba(233, 160, 169, 0.45);
          box-shadow: 0 18px 42px rgba(87, 27, 43, 0.34), inset 0 0 65px rgba(168, 62, 85, 0.28);
          overflow: hidden;
        }
        .stage.diseased-mode {
          background: radial-gradient(circle at 50% 44%, #4A1822 0%, #2B0D14 52%, #130508 100%);
          border-color: rgba(245, 158, 11, 0.55);
        }
        #canvas-wrap { width: 100%; height: 100%; cursor: grab; }
        #canvas-wrap:active { cursor: grabbing; }
        .hud-top {
          position: absolute; top: 14px; left: 16px; right: 16px;
          display: flex; justify-content: space-between; align-items: center;
          pointer-events: none;
        }
        .hud-pill {
          background: rgba(24, 60, 70, 0.88);
          color: #F5E9E4;
          border: 1px solid rgba(233, 160, 169, 0.45);
          padding: 5px 12px; border-radius: 999px; font-size: 11px;
          letter-spacing: 0.04em; font-weight: 600;
        }
        .hud-pill.warn {
          background: rgba(146, 64, 14, 0.9);
          border-color: rgba(251, 191, 36, 0.65);
        }
        .controls-bar {
          position: absolute; top: 50px; right: 16px;
          display: flex; flex-wrap: wrap; gap: 6px; justify-content: flex-end;
        }
        .mini-btn {
          background: rgba(43, 12, 21, 0.86);
          color: #F5E9E4;
          border: 1px solid rgba(233, 160, 169, 0.38);
          border-radius: 999px;
          padding: 5px 11px;
          font-size: 11px;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.2s ease;
        }
        .mini-btn:hover { background: #A83E55; }
        .mini-btn.active-state {
          background: #183C46;
          border-color: #67E8F9;
          color: #E0F2FE;
        }
        .mini-btn.ckd-active {
          background: #B45309;
          border-color: #FCD34D;
          color: #FFFBEB;
        }
        .anatomy-bar {
          position: absolute; bottom: 14px; left: 14px; right: 14px;
          display: flex; flex-direction: column; gap: 8px;
        }
        .chip-row { display: flex; flex-wrap: wrap; gap: 6px; }
        .anat-btn {
          background: rgba(61, 16, 29, 0.9);
          color: #F5E9E4;
          border: 1px solid rgba(233, 160, 169, 0.38);
          border-radius: 999px;
          padding: 5px 11px;
          font-size: 11.5px;
          font-weight: 500;
          cursor: pointer;
          transition: all 0.2s ease;
        }
        .anat-btn:hover, .anat-btn.active {
          background: #A83E55;
          border-color: #F5E9E4;
          box-shadow: 0 0 14px rgba(233, 160, 169, 0.6);
        }
        .info-box {
          background: rgba(24, 7, 13, 0.90);
          backdrop-filter: blur(12px);
          border: 1px solid rgba(233, 160, 169, 0.35);
          border-radius: 14px;
          padding: 10px 14px;
          font-size: 12.2px;
          line-height: 1.45;
        }
        .info-title { color: #E9A0A9; font-weight: 700; margin-right: 6px; }
        .compare-tag {
          display: inline-block;
          margin-left: 8px;
          padding: 1px 8px;
          border-radius: 999px;
          font-size: 10.5px;
          font-weight: 700;
          background: rgba(24, 60, 70, 0.9);
          color: #67E8F9;
        }
        .compare-tag.ckd {
          background: rgba(180, 83, 9, 0.9);
          color: #FEF3C7;
        }
      </style>
    </head>
    <body>
      <div class="stage" id="stage-box">
        <div id="canvas-wrap"></div>
        <div class="hud-top">
          <span class="hud-pill">3D ANATOMICAL KIDNEY LAB • DRAG TO ROTATE • SCROLL TO ZOOM</span>
          <span class="hud-pill" id="perfusion-pill">HEALTHY PERFUSION: ~1,200 mL/min</span>
        </div>
        <div class="controls-bar">
          <button class="mini-btn active-state" id="btn-healthy">Healthy Kidney</button>
          <button class="mini-btn" id="btn-diseased">Diseased (CKD Stage 4)</button>
          <button class="mini-btn" id="toggle-cutaway">Cross-Section</button>
          <button class="mini-btn" id="zoom-in">Zoom +</button>
          <button class="mini-btn" id="zoom-out">Zoom -</button>
          <button class="mini-btn" id="reset-cam">Reset</button>
        </div>
        <div class="anatomy-bar">
          <div class="chip-row" id="chips"></div>
          <div class="info-box" id="info-box"></div>
        </div>
      </div>

      <script type="importmap">
      {
        "imports": {
          "three": "https://unpkg.com/three@0.160.0/build/three.module.js"
        }
      }
      </script>
      <script type="module">
        import * as THREE from 'three';

        const anatomyData = {
          "Renal Cortex": {
            healthy: "Outer maroon-crimson parenchyma (~1.0 cm thick) rich in renal corpuscles, glomeruli, and convoluted tubules driving high-rate plasma ultrafiltration.",
            diseased: "Marked cortical thinning and interstitial fibrosis with scarred tissue, reducing functional filtration surface area and elevating serum creatinine.",
            focus: new THREE.Vector3(0.78, 0.62, 0.2)
          },
          "Renal Medulla": {
            healthy: "Inner striated zone containing 7 distinct vascular renal pyramids that establish osmotic gradients to concentrate urine and balance electrolytes.",
            diseased: "Blunted, fibrotic renal pyramids with impaired tubular concentration capacity, leading to nocturia, sodium retention, and hyperkalemia.",
            focus: new THREE.Vector3(0.35, 0.0, 0.15)
          },
          "Renal Pelvis": {
            healthy: "Smooth funnel-shaped collecting basin uniting minor and major calyces to channel urine cleanly into the ureter.",
            diseased: "Mild calyceal blunting and reduced urine output volume as nephron filtration declines.",
            focus: new THREE.Vector3(-0.35, -0.05, 0.05)
          },
          "Nephron": {
            healthy: "~1.0 million intact nephrons per kidney selectively filtering metabolic waste (urea, creatinine) while retaining albumin and red blood cells.",
            diseased: "Progressive nephron dropout (>60% loss in advanced CKD) forces hyperfiltration in surviving nephrons and triggers proteinuria (albuminuria).",
            focus: new THREE.Vector3(0.65, -0.45, 0.25)
          },
          "Glomerulus": {
            healthy: "High-pressure capillary tuft with intact glomerular basement membrane blocking large plasma proteins like albumin.",
            diseased: "Glomerulosclerosis & thickened basement membrane allow albumin leakage into urine (al >= 2+) and lower eGFR.",
            focus: new THREE.Vector3(0.84, 0.35, 0.2)
          },
          "Renal Artery": {
            healthy: "Wide, compliant renal artery delivering ~20% of cardiac output directly into segmental and interlobar branches.",
            diseased: "Arteriolar narrowing and hypertensive nephrosclerosis restrict cortical blood flow and slow perfusion velocity.",
            focus: new THREE.Vector3(-1.45, 0.24, 0.10)
          },
          "Renal Vein": {
            healthy: "Low-resistance venous outflow returning cleansed, electrolyte-balanced blood to the inferior vena cava.",
            diseased: "Reduced renal venous outflow and decreased erythropoietin signaling contribute to renal anemia (low hemoglobin).",
            focus: new THREE.Vector3(-1.45, -0.18, -0.10)
          }
        };

        let selectedPart = "Renal Cortex";
        let isDiseased = false;
        let cutaway = true;

        const container = document.getElementById('canvas-wrap');
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(40, container.clientWidth / container.clientHeight, 0.1, 100);
        camera.position.set(0.15, 0.15, 6.1);

        const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
        renderer.setSize(container.clientWidth, container.clientHeight);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        container.appendChild(renderer.domElement);

        scene.add(new THREE.AmbientLight(0xf5e9e4, 0.7));
        const keyLight = new THREE.DirectionalLight(0xffe4e8, 2.1);
        keyLight.position.set(4.5, 5.5, 6.0);
        scene.add(keyLight);

        const fillLight = new THREE.DirectionalLight(0xe9a0a9, 1.05);
        fillLight.position.set(-4.0, 2.0, 3.5);
        scene.add(fillLight);

        const rimLight = new THREE.DirectionalLight(0x4fc3d7, 1.4);
        rimLight.position.set(-3.5, -3.5, -4.0);
        scene.add(rimLight);

        const kidneyGroup = new THREE.Group();
        scene.add(kidneyGroup);

        const cortexGeo = new THREE.SphereGeometry(1.52, 84, 84);
        const pos = cortexGeo.attributes.position;
        for (let i = 0; i < pos.count; i++) {
          let x = pos.getX(i);
          let y = pos.getY(i) * 1.42;
          let z = pos.getZ(i) * 0.76;
          const hilumMask = Math.exp(-((y * y) / 1.15 + (z * z) / 0.85));
          if (x < 0.25) x += hilumMask * 0.68;
          const lobe = 1.0 + 0.018 * Math.sin(y * 4.5) * Math.cos(z * 3.0);
          pos.setXYZ(i, x * lobe, y, z * lobe);
        }
        cortexGeo.computeVertexNormals();

        const cortexMat = new THREE.MeshPhysicalMaterial({
          color: 0x7b1e34,
          emissive: 0x2c0711,
          roughness: 0.28,
          metalness: 0.04,
          clearcoat: 0.55,
          transparent: true,
          opacity: 0.42,
          depthWrite: false
        });
        const cortexMesh = new THREE.Mesh(cortexGeo, cortexMat);
        kidneyGroup.add(cortexMesh);

        const pyramidMeshes = [];
        const pyramidCount = 7;
        for (let i = 0; i < pyramidCount; i++) {
          const angle = -1.05 + (i / (pyramidCount - 1)) * 2.1;
          const pyrMat = new THREE.MeshStandardMaterial({ color: 0xa83e55, emissive: 0x3b0d19, roughness: 0.42 });
          const pyr = new THREE.Mesh(new THREE.ConeGeometry(0.28, 0.72, 28), pyrMat);
          const radius = 0.68;
          pyr.position.set(Math.cos(angle) * radius + 0.12, Math.sin(angle) * radius * 1.25, 0.0);
          pyr.rotation.z = angle + Math.PI / 2;
          kidneyGroup.add(pyr);
          pyramidMeshes.push(pyr);

          const calyx = new THREE.Mesh(
            new THREE.CylinderGeometry(0.08, 0.15, 0.26, 16),
            new THREE.MeshStandardMaterial({ color: 0xf5e9e4, roughness: 0.45 })
          );
          calyx.position.set(Math.cos(angle) * 0.34 + 0.02, Math.sin(angle) * 0.42, 0.0);
          calyx.rotation.z = angle + Math.PI / 2;
          kidneyGroup.add(calyx);
        }

        const pelvisMat = new THREE.MeshPhysicalMaterial({
          color: 0xf5e9e4, emissive: 0x4a1826, roughness: 0.35, clearcoat: 0.3
        });
        const pelvisMesh = new THREE.Mesh(new THREE.SphereGeometry(0.34, 28, 28), pelvisMat);
        pelvisMesh.scale.set(1.1, 1.35, 0.75);
        pelvisMesh.position.set(-0.34, -0.04, 0.0);
        kidneyGroup.add(pelvisMesh);

        const ureterCurve = new THREE.CatmullRomCurve3([
          new THREE.Vector3(-0.42, -0.18, 0.0),
          new THREE.Vector3(-0.78, -0.95, 0.04),
          new THREE.Vector3(-0.92, -2.15, 0.06)
        ]);
        kidneyGroup.add(new THREE.Mesh(new THREE.TubeGeometry(ureterCurve, 32, 0.09, 16, false), pelvisMat));

        const arteryBranches = [
          [new THREE.Vector3(-2.65, 0.28, 0.14), new THREE.Vector3(-1.2, 0.24, 0.08), new THREE.Vector3(-0.3, 0.22, 0.05), new THREE.Vector3(0.55, 0.95, 0.12)],
          [new THREE.Vector3(-0.75, 0.22, 0.06), new THREE.Vector3(0.15, 0.18, 0.12), new THREE.Vector3(0.88, 0.22, 0.14)],
          [new THREE.Vector3(-0.75, 0.20, 0.05), new THREE.Vector3(0.05, -0.45, 0.10), new THREE.Vector3(0.65, -0.95, 0.12)]
        ];
        const arteryMat = new THREE.MeshPhysicalMaterial({ color: 0xd94b67, emissive: 0x4a0e1c, roughness: 0.28, clearcoat: 0.4 });
        arteryBranches.forEach((pts, idx) => {
          kidneyGroup.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 28, idx === 0 ? 0.13 : 0.075, 16, false), arteryMat));
        });

        const veinBranches = [
          [new THREE.Vector3(-2.65, -0.18, -0.14), new THREE.Vector3(-1.2, -0.15, -0.10), new THREE.Vector3(-0.3, -0.12, -0.06), new THREE.Vector3(0.5, 0.75, -0.12)],
          [new THREE.Vector3(-0.75, -0.14, -0.08), new THREE.Vector3(0.12, -0.10, -0.12), new THREE.Vector3(0.84, -0.15, -0.12)],
          [new THREE.Vector3(-0.75, -0.15, -0.08), new THREE.Vector3(0.02, -0.62, -0.10), new THREE.Vector3(0.58, -1.05, -0.10)]
        ];
        const veinMat = new THREE.MeshPhysicalMaterial({ color: 0x1e5666, emissive: 0x0b262e, roughness: 0.3, clearcoat: 0.4 });
        veinBranches.forEach((pts, idx) => {
          kidneyGroup.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 28, idx === 0 ? 0.14 : 0.08, 16, false), veinMat));
        });

        const glomNodes = [];
        const glomMat = new THREE.MeshBasicMaterial({ color: 0xffccd5 });
        for (let i = 0; i < 24; i++) {
          const a = -1.2 + (i / 23) * 2.4;
          const r = 1.05 + (i % 3) * 0.11;
          const zOff = ((i % 5) - 2) * 0.16;
          const node = new THREE.Mesh(new THREE.SphereGeometry(0.035, 10, 10), glomMat);
          node.position.set(Math.cos(a) * r + 0.08, Math.sin(a) * r * 1.32, zOff);
          kidneyGroup.add(node);
          glomNodes.push(node);
        }

        const outerHud = new THREE.Mesh(
          new THREE.RingGeometry(2.38, 2.43, 96),
          new THREE.MeshBasicMaterial({ color: 0xe9a0a9, side: THREE.DoubleSide, transparent: true, opacity: 0.42 })
        );
        const innerHud = new THREE.Mesh(
          new THREE.RingGeometry(2.18, 2.20, 96),
          new THREE.MeshBasicMaterial({ color: 0x5cc8d7, side: THREE.DoubleSide, transparent: true, opacity: 0.28 })
        );
        scene.add(outerHud, innerHud);

        const flowCount = 95;
        const flowGeo = new THREE.BufferGeometry();
        const flowPositions = new Float32Array(flowCount * 3);
        const flowOffsets = new Float32Array(flowCount);
        for (let i = 0; i < flowCount; i++) flowOffsets[i] = Math.random();
        flowGeo.setAttribute('position', new THREE.BufferAttribute(flowPositions, 3));
        const flowMat = new THREE.PointsMaterial({ color: 0xffe5ea, size: 0.068, transparent: true, opacity: 0.94 });
        const flowParticles = new THREE.Points(flowGeo, flowMat);
        kidneyGroup.add(flowParticles);

        const beacon = new THREE.Mesh(
          new THREE.SphereGeometry(0.12, 18, 18),
          new THREE.MeshBasicMaterial({ color: 0x67e8f9, transparent: true, opacity: 0.9 })
        );
        beacon.position.copy(anatomyData[selectedPart].focus);
        kidneyGroup.add(beacon);

        function updateInfoBox() {
          const infoEl = document.getElementById('info-box');
          const modeLabel = isDiseased
            ? '<span class="compare-tag ckd">CKD PATHOLOGY VIEW</span>'
            : '<span class="compare-tag">HEALTHY ANATOMY VIEW</span>';
          const text = isDiseased ? anatomyData[selectedPart].diseased : anatomyData[selectedPart].healthy;
          infoEl.innerHTML = `<span class="info-title">${selectedPart}:</span>${modeLabel}<div style="margin-top:4px;">${text}</div>`;
        }

        function setPathologyMode(diseased) {
          isDiseased = diseased;
          const stage = document.getElementById('stage-box');
          const pill = document.getElementById('perfusion-pill');
          const btnH = document.getElementById('btn-healthy');
          const btnD = document.getElementById('btn-diseased');

          if (isDiseased) {
            stage.classList.add('diseased-mode');
            pill.classList.add('warn');
            pill.textContent = "CKD STAGE 4 PERFUSION: ~310 mL/min (REDUCED)";
            btnD.classList.add('ckd-active');
            btnH.classList.remove('active-state');
            cortexMat.color.setHex(0x6b3a2e);
            cortexMat.roughness = 0.68;
            cortexMesh.scale.set(0.91, 0.90, 0.91);
            pyramidMeshes.forEach((p) => {
              p.material.color.setHex(0x8a5244);
              p.scale.set(0.84, 0.80, 0.84);
            });
            glomNodes.forEach((n, idx) => {
              n.visible = idx % 2 === 0;
            });
            flowMat.color.setHex(0xfbbf24);
          } else {
            stage.classList.remove('diseased-mode');
            pill.classList.remove('warn');
            pill.textContent = "HEALTHY PERFUSION: ~1,200 mL/min";
            btnH.classList.add('active-state');
            btnD.classList.remove('ckd-active');
            cortexMat.color.setHex(0x7b1e34);
            cortexMat.roughness = 0.28;
            cortexMesh.scale.set(1.0, 1.0, 1.0);
            pyramidMeshes.forEach((p) => {
              p.material.color.setHex(0xa83e55);
              p.scale.set(1.0, 1.0, 1.0);
            });
            glomNodes.forEach((n) => {
              n.visible = true;
            });
            flowMat.color.setHex(0xffe5ea);
          }
          updateInfoBox();
        }

        let dragging = false, prevX = 0, prevY = 0;
        container.addEventListener('pointerdown', e => { dragging = true; prevX = e.clientX; prevY = e.clientY; });
        window.addEventListener('pointerup', () => dragging = false);
        container.addEventListener('pointermove', e => {
          if (!dragging) return;
          kidneyGroup.rotation.y += (e.clientX - prevX) * 0.008;
          kidneyGroup.rotation.x += (e.clientY - prevY) * 0.008;
          prevX = e.clientX; prevY = e.clientY;
        });
        container.addEventListener('wheel', e => {
          e.preventDefault();
          camera.position.z = Math.min(9.2, Math.max(3.4, camera.position.z + e.deltaY * 0.003));
        }, { passive: false });

        document.getElementById('btn-healthy').onclick = () => setPathologyMode(false);
        document.getElementById('btn-diseased').onclick = () => setPathologyMode(true);
        document.getElementById('toggle-cutaway').onclick = () => {
          cutaway = !cutaway;
          cortexMat.opacity = cutaway ? 0.42 : 0.94;
        };
        document.getElementById('zoom-in').onclick = () => {
          camera.position.z = Math.max(3.4, camera.position.z - 0.55);
        };
        document.getElementById('zoom-out').onclick = () => {
          camera.position.z = Math.min(9.2, camera.position.z + 0.55);
        };
        document.getElementById('reset-cam').onclick = () => {
          camera.position.set(0.15, 0.15, 6.1);
          kidneyGroup.rotation.set(0, 0, 0);
        };

        const chipsEl = document.getElementById('chips');
        Object.keys(anatomyData).forEach((name, idx) => {
          const btn = document.createElement('button');
          btn.className = 'anat-btn' + (idx === 0 ? ' active' : '');
          btn.textContent = name;
          btn.onclick = () => {
            document.querySelectorAll('.anat-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            selectedPart = name;
            beacon.position.copy(anatomyData[name].focus);
            updateInfoBox();
          };
          chipsEl.appendChild(btn);
        });
        updateInfoBox();

        const mainStream = new THREE.CatmullRomCurve3(arteryBranches[0]);
        const clock = new THREE.Clock();

        function animate() {
          requestAnimationFrame(animate);
          const t = clock.getElapsedTime();
          if (!dragging) kidneyGroup.rotation.y = Math.sin(t * 0.35) * 0.32 - 0.15;
          outerHud.rotation.z = t * 0.22;
          innerHud.rotation.z = -t * 0.34;
          beacon.scale.setScalar(1 + 0.30 * Math.sin(t * 5.2));

          const speed = isDiseased ? 0.11 : 0.30;
          const arr = flowGeo.attributes.position.array;
          for (let i = 0; i < flowCount; i++) {
            const u = (flowOffsets[i] + t * speed) % 1.0;
            const pt = mainStream.getPointAt(u);
            arr[i * 3] = pt.x + Math.sin(t * 3 + i) * 0.03;
            arr[i * 3 + 1] = pt.y + Math.cos(t * 3 + i) * 0.03;
            arr[i * 3 + 2] = pt.z;
          }
          flowGeo.attributes.position.needsUpdate = true;

          renderer.render(scene, camera);
        }
        animate();
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=height)


def render_3d_kidney_explorer(height: int = 585):
    render_3d_kidney_lab(height=height)
