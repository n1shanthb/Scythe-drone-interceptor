import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";

type Puff = {
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  life: number;
  max: number;
  scale: number;
};

type Props = {
  trail: THREE.Vector3[];
  active: boolean;
  launching?: boolean;
};

const MAX = 90;

export function SmokeContrail({ trail, active, launching }: Props) {
  const mesh = useRef<THREE.InstancedMesh>(null);
  const puffs = useRef<Puff[]>([]);
  const acc = useRef(0);
  const lastSpawn = useRef(new THREE.Vector3(9999, 9999, 9999));
  const dummy = useMemo(() => new THREE.Object3D(), []);

  useFrame((_, dt) => {
    if (!mesh.current) return;
    acc.current += dt;

    if (active && trail.length > 0) {
      const tip = trail[trail.length - 1];
      if (tip.distanceToSquared(lastSpawn.current) > (launching ? 4 : 16)) {
        lastSpawn.current.copy(tip);
        puffs.current.push({
          pos: tip.clone(),
          vel: new THREE.Vector3(
            (Math.random() - 0.5) * 2,
            1.5 + Math.random() * 2,
            (Math.random() - 0.5) * 2,
          ),
          life: 0,
          max: launching ? 2.2 : 1.4 + Math.random() * 0.8,
          scale: launching ? 2.5 : 1.1 + Math.random() * 0.6,
        });
        if (puffs.current.length > MAX) puffs.current.shift();
      }
    }

    let i = 0;
    for (const p of puffs.current) {
      p.life += dt;
      p.pos.addScaledVector(p.vel, dt);
      p.vel.y += 1.2 * dt;
      p.vel.multiplyScalar(0.985);
      const u = p.life / p.max;
      const s = p.scale * (0.6 + u * 2.4) * (1 - u);
      dummy.position.copy(p.pos);
      dummy.scale.setScalar(Math.max(0.01, s));
      dummy.updateMatrix();
      mesh.current.setMatrixAt(i, dummy.matrix);
      i++;
    }
    for (; i < MAX; i++) {
      dummy.scale.setScalar(0);
      dummy.position.set(0, -999, 0);
      dummy.updateMatrix();
      mesh.current.setMatrixAt(i, dummy.matrix);
    }
    mesh.current.instanceMatrix.needsUpdate = true;
    puffs.current = puffs.current.filter((p) => p.life < p.max);
  });

  return (
    <instancedMesh ref={mesh} args={[undefined, undefined, MAX]} frustumCulled={false}>
      <sphereGeometry args={[1, 10, 10]} />
      <meshStandardMaterial
        transparent
        opacity={0.28}
        depthWrite={false}
        roughness={1}
        metalness={0}
        color="#d1d5db"
      />
    </instancedMesh>
  );
}
