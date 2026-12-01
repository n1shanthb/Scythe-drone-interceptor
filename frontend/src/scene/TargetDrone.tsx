import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";

type Props = {
  position: THREE.Vector3;
  velocity: THREE.Vector3;
  visible?: boolean;
};

function RotorAssembly({
  position,
  spinSign,
}: {
  position: [number, number, number];
  spinSign: number;
}) {
  const blade = useRef<THREE.Group>(null);
  useFrame((_, dt) => {
    if (blade.current) blade.current.rotation.y += dt * 62 * spinSign;
  });
  return (
    <group position={position}>
      {/* motor bell */}
      <mesh castShadow>
        <cylinderGeometry args={[0.14, 0.16, 0.22, 16]} />
        <meshStandardMaterial color="#111827" metalness={0.85} roughness={0.22} />
      </mesh>
      <mesh position={[0, 0.14, 0]}>
        <cylinderGeometry args={[0.05, 0.05, 0.08, 10]} />
        <meshStandardMaterial color="#374151" metalness={0.7} roughness={0.3} />
      </mesh>
      {/* twin blades */}
      <group ref={blade} position={[0, 0.2, 0]}>
        <mesh castShadow>
          <boxGeometry args={[1.35, 0.025, 0.12]} />
          <meshStandardMaterial color="#0f172a" metalness={0.4} roughness={0.45} />
        </mesh>
        <mesh castShadow rotation={[0, Math.PI / 2, 0]}>
          <boxGeometry args={[1.35, 0.025, 0.12]} />
          <meshStandardMaterial color="#0f172a" metalness={0.4} roughness={0.45} />
        </mesh>
        {/* motion blur disc */}
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <circleGeometry args={[0.7, 28]} />
          <meshStandardMaterial
            color="#67e8f9"
            transparent
            opacity={0.22}
            emissive="#22d3ee"
            emissiveIntensity={0.35}
            side={THREE.DoubleSide}
            depthWrite={false}
          />
        </mesh>
      </group>
    </group>
  );
}

export function TargetDrone({ position, velocity, visible = true }: Props) {
  const group = useRef<THREE.Group>(null);
  const tmpUp = useMemo(() => new THREE.Vector3(0, 1, 0), []);
  const tmpFwd = useMemo(() => new THREE.Vector3(), []);
  const tmpRight = useMemo(() => new THREE.Vector3(), []);
  const tmpLook = useMemo(() => new THREE.Matrix4(), []);
  const tmpQuat = useMemo(() => new THREE.Quaternion(), []);
  const prevVel = useRef(new THREE.Vector3());
  const redLed = useRef<THREE.Mesh>(null);
  const greenLed = useRef<THREE.Mesh>(null);

  useFrame(({ clock }) => {
    if (!group.current) return;
    group.current.position.copy(position);
    tmpFwd.copy(velocity);
    if (tmpFwd.lengthSq() < 1e-6) tmpFwd.set(0, 0, -1);
    else tmpFwd.normalize();

    const accelLat = velocity.x - prevVel.current.x;
    prevVel.current.copy(velocity);
    tmpRight.crossVectors(tmpUp, tmpFwd).normalize();
    const bank = THREE.MathUtils.clamp(-accelLat * 0.08 - velocity.x * 0.012, -0.6, 0.6);
    const pitch = THREE.MathUtils.clamp(velocity.y * 0.012, -0.45, 0.45);
    tmpLook.lookAt(new THREE.Vector3(0, 0, 0), tmpFwd, tmpUp);
    tmpQuat.setFromRotationMatrix(tmpLook);
    tmpQuat.multiply(new THREE.Quaternion().setFromAxisAngle(tmpFwd, bank));
    tmpQuat.multiply(new THREE.Quaternion().setFromAxisAngle(tmpRight, pitch));
    group.current.quaternion.slerp(tmpQuat, 0.16);

    const pulse = 0.35 + Math.sin(clock.elapsedTime * 9) * 0.55;
    if (redLed.current) {
      (redLed.current.material as THREE.MeshStandardMaterial).emissiveIntensity = pulse;
    }
    if (greenLed.current) {
      (greenLed.current.material as THREE.MeshStandardMaterial).emissiveIntensity =
        0.5 + Math.sin(clock.elapsedTime * 7 + 1) * 0.4;
    }
  });

  const arms: { pos: [number, number, number]; rot: number; spin: number }[] = [
    { pos: [0.95, 0.05, 0.95], rot: Math.PI / 4, spin: 1 },
    { pos: [-0.95, 0.05, 0.95], rot: -Math.PI / 4, spin: -1 },
    { pos: [0.95, 0.05, -0.95], rot: -Math.PI / 4, spin: -1 },
    { pos: [-0.95, 0.05, -0.95], rot: Math.PI / 4, spin: 1 },
  ];

  return (
    <group ref={group} visible={visible} scale={9}>
      {/* carbon body */}
      <mesh castShadow>
        <boxGeometry args={[0.75, 0.2, 0.95]} />
        <meshStandardMaterial color="#0b1220" metalness={0.55} roughness={0.32} />
      </mesh>
      {/* battery pack */}
      <mesh position={[0, -0.14, 0]} castShadow>
        <boxGeometry args={[0.45, 0.14, 0.55]} />
        <meshStandardMaterial color="#1e293b" metalness={0.35} roughness={0.45} />
      </mesh>
      {/* top avionics */}
      <mesh position={[0, 0.16, -0.05]} castShadow>
        <boxGeometry args={[0.38, 0.12, 0.42]} />
        <meshStandardMaterial color="#334155" metalness={0.45} roughness={0.4} />
      </mesh>
      {/* X-frame arms */}
      {arms.map((a, i) => (
        <mesh key={i} position={a.pos} rotation={[0, a.rot, 0]} castShadow>
          <boxGeometry args={[1.55, 0.07, 0.11]} />
          <meshStandardMaterial color="#1f2937" metalness={0.65} roughness={0.28} />
        </mesh>
      ))}
      {arms.map((a, i) => (
        <RotorAssembly key={`r${i}`} position={a.pos} spinSign={a.spin} />
      ))}
      {/* EO/IR gimbal */}
      <group position={[0, -0.28, 0.2]}>
        <mesh>
          <sphereGeometry args={[0.14, 16, 16]} />
          <meshStandardMaterial color="#111827" metalness={0.85} roughness={0.18} />
        </mesh>
        <mesh position={[0, -0.06, 0.1]} rotation={[0.4, 0, 0]}>
          <cylinderGeometry args={[0.06, 0.07, 0.12, 12]} />
          <meshStandardMaterial color="#0ea5e9" metalness={0.4} roughness={0.25} emissive="#0284c7" emissiveIntensity={0.3} />
        </mesh>
      </group>
      {/* nav lights */}
      <mesh ref={redLed} position={[0.42, 0.08, 0.52]}>
        <sphereGeometry args={[0.055, 10, 10]} />
        <meshStandardMaterial color="#ef4444" emissive="#ef4444" emissiveIntensity={0.9} />
      </mesh>
      <mesh ref={greenLed} position={[-0.42, 0.08, 0.52]}>
        <sphereGeometry args={[0.055, 10, 10]} />
        <meshStandardMaterial color="#22c55e" emissive="#22c55e" emissiveIntensity={0.8} />
      </mesh>
      <pointLight position={[0, 0.5, 0]} color="#67e8f9" intensity={2.2} distance={35} />
    </group>
  );
}
