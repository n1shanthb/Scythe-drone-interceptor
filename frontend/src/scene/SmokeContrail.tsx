import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { getSmokePuffTexture } from "../lib/proceduralTextures";

type Puff = {
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  life: number;
  max: number;
  scale: number;
  rot: number;
  spin: number;
};

type Props = {
  trail: THREE.Vector3[];
  active: boolean;
  launching?: boolean;
};

const MAX_PUFFS = 120;
const RIBBON_SEGS = 64;

export function SmokeContrail({ trail, active, launching }: Props) {
  const puffMesh = useRef<THREE.InstancedMesh>(null);
  const ribbon = useRef<THREE.Mesh>(null);
  const puffs = useRef<Puff[]>([]);
  const lastSpawn = useRef(new THREE.Vector3(9999, 9999, 9999));
  const dummy = useMemo(() => new THREE.Object3D(), []);
  const smokeTex = useMemo(() => getSmokePuffTexture(), []);
  const ribbonGeo = useMemo(() => {
    const g = new THREE.PlaneGeometry(1, 1, RIBBON_SEGS, 1);
    g.rotateY(Math.PI / 2);
    return g;
  }, []);

  useFrame((state, dt) => {
    // --- ribbon: continuous tapered strip along trail ---
    if (ribbon.current && trail.length > 1) {
      const pos = ribbon.current.geometry.attributes.position as THREE.BufferAttribute;
      const n = RIBBON_SEGS + 1;
      const cam = state.camera.position;
      for (let i = 0; i < n; i++) {
        const t = i / (n - 1);
        const idx = Math.min(
          trail.length - 1,
          Math.floor(t * (trail.length - 1)),
        );
        const p = trail[idx];
        const p1 = trail[Math.min(trail.length - 1, idx + 1)];
        const tangent = new THREE.Vector3().subVectors(p1, p);
        if (tangent.lengthSq() < 1e-8) tangent.set(0, 0, 1);
        else tangent.normalize();
        const toCam = new THREE.Vector3().subVectors(cam, p).normalize();
        const side = new THREE.Vector3().crossVectors(tangent, toCam).normalize();
        const width = THREE.MathUtils.lerp(0.15, launching ? 2.8 : 1.6, 1 - t);
        // two verts per segment (top/bottom of plane strip after rotate)
        const i0 = i;
        const i1 = i + n;
        pos.setXYZ(i0, p.x + side.x * width, p.y + side.y * width, p.z + side.z * width);
        pos.setXYZ(i1, p.x - side.x * width, p.y - side.y * width, p.z - side.z * width);
      }
      pos.needsUpdate = true;
      ribbon.current.geometry.computeVertexNormals();
      const mat = ribbon.current.material as THREE.MeshBasicMaterial;
      mat.opacity = launching ? 0.42 : 0.28;
      ribbon.current.visible = true;
    } else if (ribbon.current) {
      ribbon.current.visible = false;
    }

    if (!puffMesh.current) return;

    if (active && trail.length > 0) {
      const tip = trail[trail.length - 1];
      const thresh = launching ? 2.5 : 9;
      if (tip.distanceToSquared(lastSpawn.current) > thresh) {
        lastSpawn.current.copy(tip);
        const count = launching ? 3 : 1;
        for (let k = 0; k < count; k++) {
          puffs.current.push({
            pos: tip
              .clone()
              .add(
                new THREE.Vector3(
                  (Math.random() - 0.5) * 0.6,
                  (Math.random() - 0.5) * 0.4,
                  (Math.random() - 0.5) * 0.6,
                ),
              ),
            vel: new THREE.Vector3(
              (Math.random() - 0.5) * 2.2,
              1.2 + Math.random() * 2.4,
              (Math.random() - 0.5) * 2.2,
            ),
            life: 0,
            max: launching ? 2.8 : 1.8 + Math.random() * 1.1,
            scale: launching ? 2.2 + Math.random() : 0.9 + Math.random() * 0.7,
            rot: Math.random() * Math.PI * 2,
            spin: (Math.random() - 0.5) * 1.2,
          });
        }
        while (puffs.current.length > MAX_PUFFS) puffs.current.shift();
      }
    }

    let i = 0;
    for (const p of puffs.current) {
      p.life += dt;
      p.pos.addScaledVector(p.vel, dt);
      p.vel.y += 0.9 * dt;
      p.vel.multiplyScalar(0.988);
      p.rot += p.spin * dt;
      const u = p.life / p.max;
      const s = p.scale * (0.55 + u * 2.8) * (1 - u * 0.85);
      dummy.position.copy(p.pos);
      dummy.scale.setScalar(Math.max(0.01, s));
      dummy.rotation.set(0, p.rot, 0);
      dummy.lookAt(state.camera.position);
      dummy.updateMatrix();
      puffMesh.current.setMatrixAt(i, dummy.matrix);
      i++;
    }
    for (; i < MAX_PUFFS; i++) {
      dummy.scale.setScalar(0);
      dummy.position.set(0, -999, 0);
      dummy.updateMatrix();
      puffMesh.current.setMatrixAt(i, dummy.matrix);
    }
    puffMesh.current.instanceMatrix.needsUpdate = true;
    puffs.current = puffs.current.filter((p) => p.life < p.max);
  });

  return (
    <group>
      <mesh ref={ribbon} geometry={ribbonGeo} frustumCulled={false}>
        <meshBasicMaterial
          color="#e5e7eb"
          transparent
          opacity={0.3}
          depthWrite={false}
          side={THREE.DoubleSide}
          toneMapped={false}
        />
      </mesh>
      <instancedMesh ref={puffMesh} args={[undefined, undefined, MAX_PUFFS]} frustumCulled={false}>
        <planeGeometry args={[1, 1]} />
        <meshBasicMaterial
          map={smokeTex}
          transparent
          opacity={0.55}
          depthWrite={false}
          toneMapped={false}
          side={THREE.DoubleSide}
        />
      </instancedMesh>
    </group>
  );
}
