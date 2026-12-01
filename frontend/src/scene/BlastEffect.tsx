import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { playImpactBoom } from "../lib/audio";
import { getFireCoreTexture, getSmokePuffTexture } from "../lib/proceduralTextures";
import { useSimStore } from "../store";

type Spark = {
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  life: number;
  max: number;
};

type SpritePuff = {
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  life: number;
  max: number;
  scale: number;
  rot: number;
  spin: number;
  fire: boolean;
};

type Debris = {
  mesh: THREE.Mesh;
  vel: THREE.Vector3;
  spin: THREE.Vector3;
};

type Props = {
  origin: THREE.Vector3;
  hit: boolean;
  targetVel?: THREE.Vector3;
};

export function BlastEffect({ origin, hit, targetVel }: Props) {
  const group = useRef<THREE.Group>(null);
  const shockRing = useRef<THREE.Mesh>(null);
  const flash = useRef<THREE.PointLight>(null);
  const crater = useRef<THREE.Mesh>(null);
  const muted = useSimStore((s) => s.muted);
  const blastAge = useSimStore((s) => s.blastAge);
  const blastActive = useSimStore((s) => s.blastActive);
  const groundY = useRef(0);
  const groundHit = useRef(false);
  const smokeTex = useMemo(() => getSmokePuffTexture(), []);
  const fireTex = useMemo(() => getFireCoreTexture(), []);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  const sparks = useMemo<Spark[]>(() => {
    const n = hit ? 180 : 40;
    return Array.from({ length: n }, () => {
      const dir = new THREE.Vector3(
        Math.random() - 0.5,
        Math.random() * 0.7 + 0.05,
        Math.random() - 0.5,
      ).normalize();
      const speed = (hit ? 95 : 30) * (0.4 + Math.random());
      return {
        pos: new THREE.Vector3(0, 0, 0),
        vel: dir.multiplyScalar(speed),
        life: 0,
        max: 0.55 + Math.random() * 0.9,
      };
    });
  }, [hit]);

  const fragMesh = useMemo(() => {
    const geo = new THREE.CylinderGeometry(0.03, 0.012, 0.55, 4);
    geo.rotateZ(Math.PI / 2);
    const mat = new THREE.MeshBasicMaterial({
      color: "#fde68a",
      toneMapped: false,
      transparent: true,
      opacity: 0.85,
    });
    return new THREE.InstancedMesh(geo, mat, sparks.length);
  }, [sparks.length]);

  const sprites = useMemo<SpritePuff[]>(() => {
    const n = hit ? 48 : 16;
    return Array.from({ length: n }, (_, i) => {
      const dir = new THREE.Vector3(
        Math.random() - 0.5,
        Math.random() * 0.8,
        Math.random() - 0.5,
      ).normalize();
      return {
        pos: dir.clone().multiplyScalar(Math.random() * 2),
        vel: dir.multiplyScalar((hit ? 18 : 8) * (0.4 + Math.random())),
        life: 0,
        max: 1.2 + Math.random() * 1.8,
        scale: (hit ? 3.5 : 1.6) * (0.6 + Math.random()),
        rot: Math.random() * Math.PI * 2,
        spin: (Math.random() - 0.5) * 2,
        fire: i < n * 0.45,
      };
    });
  }, [hit]);

  const spriteMesh = useMemo(() => {
    const geo = new THREE.PlaneGeometry(1, 1);
    const mat = new THREE.MeshBasicMaterial({
      map: smokeTex,
      transparent: true,
      depthWrite: false,
      toneMapped: false,
      side: THREE.DoubleSide,
    });
    return new THREE.InstancedMesh(geo, mat, sprites.length);
  }, [sprites.length, smokeTex]);

  const fireMesh = useMemo(() => {
    const geo = new THREE.PlaneGeometry(1, 1);
    const mat = new THREE.MeshBasicMaterial({
      map: fireTex,
      transparent: true,
      depthWrite: false,
      toneMapped: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
    });
    return new THREE.InstancedMesh(geo, mat, sprites.length);
  }, [sprites.length, fireTex]);

  const debris = useMemo<Debris[]>(() => {
    if (!hit) return [];
    const items: Debris[] = [];
    const base = targetVel?.clone() ?? new THREE.Vector3(0, 0, -8);
    for (let i = 0; i < 14; i++) {
      let geo: THREE.BufferGeometry;
      if (i < 5) geo = new THREE.BoxGeometry(0.55, 0.06, 0.08); // arms / spars
      else if (i < 9) geo = new THREE.CylinderGeometry(0.05, 0.06, 0.18, 8);
      else geo = new THREE.BoxGeometry(0.28, 0.1, 0.35);
      const mesh = new THREE.Mesh(
        geo,
        new THREE.MeshStandardMaterial({
          color: i < 5 ? "#1f2937" : i < 9 ? "#111827" : "#0f172a",
          metalness: 0.55,
          roughness: 0.35,
          emissive: i % 3 === 0 ? "#ea580c" : "#000000",
          emissiveIntensity: i % 3 === 0 ? 1.2 : 0,
        }),
      );
      items.push({
        mesh,
        vel: base
          .clone()
          .multiplyScalar(0.35)
          .add(
            new THREE.Vector3(
              (Math.random() - 0.5) * 28,
              8 + Math.random() * 22,
              (Math.random() - 0.5) * 28,
            ),
          ),
        spin: new THREE.Vector3(
          (Math.random() - 0.5) * 12,
          (Math.random() - 0.5) * 12,
          (Math.random() - 0.5) * 12,
        ),
      });
    }
    return items;
  }, [hit, targetVel]);

  useEffect(() => {
    groundY.current = -origin.y;
    groundHit.current = false;
    sparks.forEach((sp) => {
      sp.pos.set(0, 0, 0);
      sp.life = 0;
    });
    sprites.forEach((s) => {
      s.life = 0;
    });
    debris.forEach((d) => d.mesh.position.set(0, 0, 0));
  }, [origin.x, origin.y, origin.z, sparks, sprites, debris]);

  useEffect(() => {
    if (blastActive && blastAge < 0.05 && !muted) playImpactBoom(hit);
  }, [blastActive, hit, muted, blastAge]);

  useFrame((state, dt) => {
    if (!blastActive || !group.current) return;
    group.current.position.copy(origin);
    const t = blastAge;
    const gY = groundY.current;

    if (shockRing.current) {
      const s = 1 + t * (hit ? 160 : 55);
      shockRing.current.scale.set(s, s, 1);
      (shockRing.current.material as THREE.MeshBasicMaterial).opacity = Math.max(
        0,
        0.75 - t * 1.2,
      );
    }
    if (flash.current) {
      flash.current.intensity = Math.max(0, (hit ? 180 : 45) * Math.exp(-t * 4.2));
    }

    // fragmentation streaks
    sparks.forEach((sp, i) => {
      sp.life += dt;
      sp.vel.y -= 24 * dt;
      sp.pos.addScaledVector(sp.vel, dt);
      if (sp.pos.y < gY + 0.1) {
        sp.pos.y = gY + 0.1;
        sp.vel.y *= -0.2;
        sp.vel.x *= 0.5;
        sp.vel.z *= 0.5;
      }
      const alive = sp.life < sp.max ? 1 : 0;
      const len = alive * (1 - sp.life / sp.max);
      dummy.position.copy(sp.pos);
      dummy.scale.set(len * (hit ? 1.1 : 0.7), 0.25, 0.25);
      const dir = sp.vel.clone();
      if (dir.lengthSq() > 1e-6) {
        dummy.lookAt(sp.pos.clone().add(dir));
      }
      dummy.updateMatrix();
      fragMesh.setMatrixAt(i, dummy.matrix);
    });
    fragMesh.instanceMatrix.needsUpdate = true;

    // fire / smoke billboards
    let fi = 0;
    let si = 0;
    sprites.forEach((p) => {
      p.life += dt;
      p.pos.addScaledVector(p.vel, dt);
      p.vel.y += 2.5 * dt;
      p.vel.multiplyScalar(0.985);
      p.rot += p.spin * dt;
      const u = Math.min(1, p.life / p.max);
      const s = p.scale * (0.4 + u * 2.2) * (1 - u * 0.7);
      dummy.position.copy(p.pos);
      dummy.scale.setScalar(Math.max(0.01, s));
      dummy.quaternion.copy(state.camera.quaternion);
      dummy.rotateZ(p.rot);
      dummy.updateMatrix();
      if (p.fire && u < 0.55) {
        fireMesh.setMatrixAt(fi++, dummy.matrix);
      } else {
        spriteMesh.setMatrixAt(si++, dummy.matrix);
      }
    });
    for (let i = fi; i < sprites.length; i++) {
      dummy.scale.setScalar(0);
      dummy.position.set(0, -999, 0);
      dummy.updateMatrix();
      fireMesh.setMatrixAt(i, dummy.matrix);
    }
    for (let i = si; i < sprites.length; i++) {
      dummy.scale.setScalar(0);
      dummy.position.set(0, -999, 0);
      dummy.updateMatrix();
      spriteMesh.setMatrixAt(i, dummy.matrix);
    }
    fireMesh.instanceMatrix.needsUpdate = true;
    spriteMesh.instanceMatrix.needsUpdate = true;

    // flaming wreckage
    let anyGround = false;
    debris.forEach((d) => {
      d.vel.y -= 9.81 * dt;
      d.mesh.position.addScaledVector(d.vel, dt);
      d.mesh.rotation.x += d.spin.x * dt;
      d.mesh.rotation.y += d.spin.y * dt;
      d.mesh.rotation.z += d.spin.z * dt;
      if (d.mesh.position.y < gY + 0.15) {
        d.mesh.position.y = gY + 0.15;
        d.vel.y *= -0.25;
        d.vel.x *= 0.45;
        d.vel.z *= 0.45;
        anyGround = true;
      }
    });
    if (anyGround && !groundHit.current && crater.current) {
      groundHit.current = true;
      crater.current.visible = true;
    }
    if (crater.current && groundHit.current) {
      const grow = Math.min(1, (t - 0.8) * 1.5);
      crater.current.scale.setScalar(Math.max(0.01, grow * 4));
      (crater.current.material as THREE.MeshBasicMaterial).opacity = 0.55 * grow;
    }
  });

  if (!blastActive) return null;

  return (
    <group ref={group}>
      <mesh ref={shockRing} rotation={[Math.PI / 2, 0, 0]}>
        <ringGeometry args={[0.9, 1.2, 64]} />
        <meshBasicMaterial
          color={hit ? "#fdba74" : "#93c5fd"}
          transparent
          opacity={0.7}
          side={THREE.DoubleSide}
          depthWrite={false}
          toneMapped={false}
        />
      </mesh>
      <mesh>
        <sphereGeometry args={[1.4, 16, 12]} />
        <meshBasicMaterial
          color="#fff7ed"
          transparent
          opacity={0.55}
          depthWrite={false}
          toneMapped={false}
        />
      </mesh>
      <pointLight
        ref={flash}
        color={hit ? "#ff7a18" : "#60a5fa"}
        intensity={50}
        distance={200}
      />
      <primitive object={fragMesh} />
      <primitive object={fireMesh} />
      <primitive object={spriteMesh} />
      {debris.map((d, i) => (
        <primitive key={`d${i}`} object={d.mesh} />
      ))}
      <mesh ref={crater} rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.05, 0]} visible={false}>
        <circleGeometry args={[1, 32]} />
        <meshBasicMaterial color="#1c1917" transparent opacity={0.5} depthWrite={false} />
      </mesh>
    </group>
  );
}
