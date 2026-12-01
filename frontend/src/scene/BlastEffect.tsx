import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { playImpactBoom } from "../lib/audio";
import { useSimStore } from "../store";

type Spark = {
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  life: number;
  max: number;
};

type Debris = {
  mesh: THREE.Mesh;
  vel: THREE.Vector3;
  spin: THREE.Vector3;
};

type Cluster = {
  mesh: THREE.Mesh;
  offset: THREE.Vector3;
  rise: number;
  phase: number;
};

type Props = {
  origin: THREE.Vector3;
  hit: boolean;
};

export function BlastEffect({ origin, hit }: Props) {
  const group = useRef<THREE.Group>(null);
  const shockRing = useRef<THREE.Mesh>(null);
  const shockDome = useRef<THREE.Mesh>(null);
  const flash = useRef<THREE.PointLight>(null);
  const muted = useSimStore((s) => s.muted);
  const blastAge = useSimStore((s) => s.blastAge);
  const blastActive = useSimStore((s) => s.blastActive);
  const groundY = useRef(0);

  // Local-space particles (group positioned at origin) — fixes double-offset bug
  const sparks = useMemo<Spark[]>(() => {
    const n = hit ? 260 : 55;
    return Array.from({ length: n }, () => {
      const dir = new THREE.Vector3(
        Math.random() - 0.5,
        Math.random() * 0.95 + 0.05,
        Math.random() - 0.5,
      ).normalize();
      const speed = (hit ? 85 : 28) * (0.35 + Math.random());
      return {
        pos: new THREE.Vector3(0, 0, 0),
        vel: dir.multiplyScalar(speed),
        life: 0,
        max: 0.7 + Math.random() * 1.1,
      };
    });
  }, [hit]);

  const sparkMesh = useMemo(() => {
    const geo = new THREE.SphereGeometry(0.18, 6, 6);
    const mat = new THREE.MeshBasicMaterial({ color: "#ffe566", toneMapped: false });
    return new THREE.InstancedMesh(geo, mat, sparks.length);
  }, [sparks.length]);

  const fireClusters = useMemo<Cluster[]>(() => {
    const n = hit ? 12 : 5;
    return Array.from({ length: n }, (_, i) => {
      const mesh = new THREE.Mesh(
        new THREE.SphereGeometry(1 + Math.random() * 0.6, 16, 16),
        new THREE.MeshStandardMaterial({
          color: i % 2 === 0 ? "#f97316" : "#ef4444",
          emissive: i % 3 === 0 ? "#fbbf24" : "#ea580c",
          emissiveIntensity: 3.5,
          transparent: true,
          opacity: 0.85,
          depthWrite: false,
          toneMapped: false,
        }),
      );
      return {
        mesh,
        offset: new THREE.Vector3(
          (Math.random() - 0.5) * 6,
          Math.random() * 3,
          (Math.random() - 0.5) * 6,
        ),
        rise: 8 + Math.random() * 14,
        phase: Math.random() * Math.PI * 2,
      };
    });
  }, [hit]);

  const smokeClusters = useMemo<Cluster[]>(() => {
    const n = hit ? 10 : 4;
    return Array.from({ length: n }, () => {
      const mesh = new THREE.Mesh(
        new THREE.SphereGeometry(1.4 + Math.random() * 0.8, 14, 14),
        new THREE.MeshStandardMaterial({
          color: "#1f2937",
          transparent: true,
          opacity: 0.45,
          depthWrite: false,
          roughness: 1,
        }),
      );
      return {
        mesh,
        offset: new THREE.Vector3(
          (Math.random() - 0.5) * 8,
          Math.random() * 2,
          (Math.random() - 0.5) * 8,
        ),
        rise: 10 + Math.random() * 16,
        phase: Math.random() * Math.PI * 2,
      };
    });
  }, [hit]);

  const debris = useMemo<Debris[]>(() => {
    if (!hit) return [];
    const items: Debris[] = [];
    for (let i = 0; i < 12; i++) {
      let geo: THREE.BufferGeometry;
      if (i < 4) geo = new THREE.BoxGeometry(1.2, 0.1, 0.14); // arms
      else if (i < 8) geo = new THREE.CylinderGeometry(0.12, 0.14, 0.25, 10); // motors
      else geo = new THREE.BoxGeometry(0.55, 0.18, 0.7); // body shards
      const mesh = new THREE.Mesh(
        geo,
        new THREE.MeshStandardMaterial({
          color: i < 4 ? "#1f2937" : i < 8 ? "#111827" : "#0f172a",
          metalness: 0.55,
          roughness: 0.35,
        }),
      );
      mesh.position.set(0, 0, 0);
      items.push({
        mesh,
        vel: new THREE.Vector3(
          (Math.random() - 0.5) * 70,
          18 + Math.random() * 40,
          (Math.random() - 0.5) * 70,
        ),
        spin: new THREE.Vector3(
          (Math.random() - 0.5) * 14,
          (Math.random() - 0.5) * 14,
          (Math.random() - 0.5) * 14,
        ),
      });
    }
    return items;
  }, [hit]);

  useEffect(() => {
    groundY.current = -origin.y;
    // reset local particle state on remount (blastKey)
    sparks.forEach((sp) => {
      sp.pos.set(0, 0, 0);
      sp.life = 0;
    });
    debris.forEach((d) => {
      d.mesh.position.set(0, 0, 0);
    });
  }, [origin.x, origin.y, origin.z, sparks, debris]);

  useEffect(() => {
    if (blastActive && blastAge < 0.05 && !muted) playImpactBoom(hit);
  }, [blastActive, hit, muted, blastAge]);

  useFrame((_, dt) => {
    if (!blastActive || !group.current) return;
    group.current.position.copy(origin);
    const t = blastAge;
    const gY = groundY.current;

    fireClusters.forEach((c, i) => {
      const grow = hit ? 4 + t * 28 : 1.5 + t * 10;
      const cool = Math.max(0, (hit ? 0.9 : 0.4) - t * 0.38);
      const wobble = Math.sin(t * 8 + c.phase) * (1.2 + i * 0.05);
      c.mesh.position.set(
        c.offset.x + wobble,
        c.offset.y + t * c.rise * 0.55,
        c.offset.z + Math.cos(t * 7 + c.phase) * 1.1,
      );
      c.mesh.scale.setScalar(Math.max(0.01, grow * (1 - t * 0.12)));
      const mat = c.mesh.material as THREE.MeshStandardMaterial;
      mat.opacity = cool;
      mat.emissiveIntensity = Math.max(0.2, 3.5 * (1 - t * 0.7));
      // cool toward charcoal
      if (t > 0.45) mat.color.set("#374151");
    });

    smokeClusters.forEach((c) => {
      const grow = 3 + t * 32;
      c.mesh.position.set(
        c.offset.x * (1 + t * 0.8),
        c.offset.y + t * c.rise,
        c.offset.z * (1 + t * 0.8),
      );
      c.mesh.scale.setScalar(grow);
      (c.mesh.material as THREE.MeshStandardMaterial).opacity = Math.max(0, 0.48 - t * 0.12);
    });

    if (shockRing.current) {
      const s = 1 + t * (hit ? 140 : 50);
      shockRing.current.scale.setScalar(s);
      (shockRing.current.material as THREE.MeshBasicMaterial).opacity = Math.max(
        0,
        0.7 - t * 1.15,
      );
    }
    if (shockDome.current) {
      const s = 1 + t * (hit ? 95 : 35);
      shockDome.current.scale.setScalar(s);
      (shockDome.current.material as THREE.MeshBasicMaterial).opacity = Math.max(
        0,
        0.35 - t * 0.85,
      );
    }
    if (flash.current) {
      flash.current.intensity = Math.max(0, (hit ? 160 : 40) * Math.exp(-t * 3.5));
    }

    const dummy = new THREE.Object3D();
    sparks.forEach((sp, i) => {
      if (sp.life === 0 && t < 0.02) {
        // already at 0
      }
      sp.life += dt;
      sp.vel.y -= 22 * dt;
      sp.pos.addScaledVector(sp.vel, dt);
      if (sp.pos.y < gY + 0.15) {
        sp.pos.y = gY + 0.15;
        sp.vel.y *= -0.28;
        sp.vel.x *= 0.65;
        sp.vel.z *= 0.65;
      }
      const alive = sp.life < sp.max ? 1 : 0;
      dummy.position.copy(sp.pos);
      dummy.scale.setScalar(alive * (1 - sp.life / sp.max) * (hit ? 1.4 : 0.9));
      dummy.updateMatrix();
      sparkMesh.setMatrixAt(i, dummy.matrix);
    });
    sparkMesh.instanceMatrix.needsUpdate = true;

    debris.forEach((d) => {
      d.vel.y -= 26 * dt;
      d.mesh.position.addScaledVector(d.vel, dt);
      d.mesh.rotation.x += d.spin.x * dt;
      d.mesh.rotation.y += d.spin.y * dt;
      d.mesh.rotation.z += d.spin.z * dt;
      if (d.mesh.position.y < gY + 0.2) {
        d.mesh.position.y = gY + 0.2;
        d.vel.y *= -0.32;
        d.vel.x *= 0.55;
        d.vel.z *= 0.55;
      }
    });
  });

  if (!blastActive) return null;

  return (
    <group ref={group}>
      {fireClusters.map((c, i) => (
        <primitive key={`f${i}`} object={c.mesh} />
      ))}
      {smokeClusters.map((c, i) => (
        <primitive key={`s${i}`} object={c.mesh} />
      ))}
      <mesh ref={shockRing} rotation={[Math.PI / 2, 0, 0]}>
        <ringGeometry args={[0.85, 1.15, 64]} />
        <meshBasicMaterial
          color={hit ? "#fdba74" : "#93c5fd"}
          transparent
          opacity={0.65}
          side={THREE.DoubleSide}
          depthWrite={false}
          toneMapped={false}
        />
      </mesh>
      <mesh ref={shockDome}>
        <sphereGeometry args={[1, 28, 20]} />
        <meshBasicMaterial
          color={hit ? "#fed7aa" : "#bfdbfe"}
          transparent
          opacity={0.3}
          side={THREE.DoubleSide}
          depthWrite={false}
          toneMapped={false}
        />
      </mesh>
      <mesh>
        <sphereGeometry args={[2.2, 20, 20]} />
        <meshBasicMaterial color="#fff7ed" transparent opacity={0.85} toneMapped={false} />
      </mesh>
      <pointLight
        ref={flash}
        color={hit ? "#ff7a18" : "#60a5fa"}
        intensity={40}
        distance={180}
      />
      <primitive object={sparkMesh} />
      {debris.map((d, i) => (
        <primitive key={`d${i}`} object={d.mesh} />
      ))}
    </group>
  );
}
