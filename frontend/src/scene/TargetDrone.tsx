import { Suspense, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { useGLTF } from "@react-three/drei";
import * as THREE from "three";
import { forwardWithAoA, quatFromForward } from "../lib/orient";

type Props = {
  position: THREE.Vector3;
  velocity: THREE.Vector3;
  accel?: THREE.Vector3;
  visible?: boolean;
  regime?: string;
};

function isFixedWing(regime?: string) {
  const k = (regime ?? "").toLowerCase();
  return k.includes("fixed") || k.includes("glide") || k.includes("dive") || k.includes("terminal");
}

function fitModel(scene: THREE.Object3D, targetSize: number, yawOffset = 0): THREE.Group {
  const root = new THREE.Group();
  const clone = scene.clone(true);
  clone.traverse((o) => {
    const m = o as THREE.Mesh;
    if (m.isMesh) {
      m.castShadow = true;
      m.receiveShadow = true;
    }
  });
  root.add(clone);
  const box = new THREE.Box3().setFromObject(root);
  const size = new THREE.Vector3();
  box.getSize(size);
  const maxDim = Math.max(size.x, size.y, size.z) || 1;
  root.scale.setScalar(targetSize / maxDim);
  const box2 = new THREE.Box3().setFromObject(root);
  const center = new THREE.Vector3();
  box2.getCenter(center);
  root.position.sub(center);
  if (yawOffset) root.rotation.y = yawOffset;
  return root;
}

function SpinningRotor({ spinSign }: { spinSign: number }) {
  const blade = useRef<THREE.Group>(null);
  useFrame((_, dt) => {
    if (blade.current) blade.current.rotation.y += dt * 70 * spinSign;
  });
  return (
    <group ref={blade} position={[0, 0.08, 0]}>
      <mesh castShadow>
        <boxGeometry args={[0.62, 0.015, 0.06]} />
        <meshStandardMaterial color="#0f172a" metalness={0.4} roughness={0.45} />
      </mesh>
      <mesh castShadow rotation={[0, Math.PI / 2, 0]}>
        <boxGeometry args={[0.62, 0.015, 0.06]} />
        <meshStandardMaterial color="#0f172a" metalness={0.4} roughness={0.45} />
      </mesh>
      <mesh rotation={[Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.32, 24]} />
        <meshStandardMaterial
          color="#67e8f9"
          transparent
          opacity={0.18}
          emissive="#22d3ee"
          emissiveIntensity={0.3}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
    </group>
  );
}

function ProceduralQuad() {
  const arms: { pos: [number, number, number]; rot: number; spin: number }[] = [
    { pos: [0.42, 0.02, 0.42], rot: Math.PI / 4, spin: 1 },
    { pos: [-0.42, 0.02, 0.42], rot: -Math.PI / 4, spin: -1 },
    { pos: [0.42, 0.02, -0.42], rot: -Math.PI / 4, spin: -1 },
    { pos: [-0.42, 0.02, -0.42], rot: Math.PI / 4, spin: 1 },
  ];
  return (
    <group>
      <mesh castShadow>
        <boxGeometry args={[0.38, 0.1, 0.48]} />
        <meshStandardMaterial color="#0b1220" metalness={0.55} roughness={0.32} />
      </mesh>
      {arms.map((a, i) => (
        <group key={i} position={a.pos}>
          <mesh rotation={[0, a.rot, 0]} castShadow>
            <boxGeometry args={[0.7, 0.04, 0.06]} />
            <meshStandardMaterial color="#1f2937" metalness={0.65} roughness={0.28} />
          </mesh>
          <SpinningRotor spinSign={a.spin} />
        </group>
      ))}
      <mesh position={[0, -0.14, 0.08]}>
        <sphereGeometry args={[0.07, 14, 14]} />
        <meshStandardMaterial color="#111827" metalness={0.85} roughness={0.18} />
      </mesh>
    </group>
  );
}

function GlbModel({
  url,
  size,
  yawOffset = 0,
}: {
  url: string;
  size: number;
  yawOffset?: number;
}) {
  const { scene } = useGLTF(url);
  const fitted = useMemo(() => fitModel(scene, size, yawOffset), [scene, size, yawOffset]);
  return <primitive object={fitted} />;
}

export function TargetDrone({
  position,
  velocity,
  accel,
  visible = true,
  regime,
}: Props) {
  const group = useRef<THREE.Group>(null);
  const tmpQuat = useMemo(() => new THREE.Quaternion(), []);
  const tmpFwd = useMemo(() => new THREE.Vector3(), []);
  const fixed = isFixedWing(regime);
  const prevVel = useRef(new THREE.Vector3());

  useFrame(() => {
    if (!group.current) return;
    group.current.position.copy(position);
    forwardWithAoA(tmpFwd, velocity, accel, fixed ? 0.04 : 0.02);
    quatFromForward(tmpQuat, tmpFwd);
    const dVx = velocity.x - prevVel.current.x;
    prevVel.current.copy(velocity);
    const bank = THREE.MathUtils.clamp(-dVx * 0.12, -0.55, 0.55);
    tmpQuat.multiply(new THREE.Quaternion().setFromAxisAngle(tmpFwd, bank));
    group.current.quaternion.slerp(tmpQuat, 0.18);
  });

  return (
    <group ref={group} visible={visible}>
      <Suspense fallback={<ProceduralQuad />}>
        {fixed ? (
          <GlbModel url="/models/fixedwing_threat.glb" size={2.8} yawOffset={Math.PI} />
        ) : (
          <GlbModel url="/models/quadcopter_drone.glb" size={1.65} />
        )}
      </Suspense>
    </group>
  );
}

useGLTF.preload("/models/quadcopter_drone.glb");
useGLTF.preload("/models/fixedwing_threat.glb");
