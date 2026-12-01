import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { SmokeContrail } from "./SmokeContrail";

type Props = {
  position: THREE.Vector3;
  velocity: THREE.Vector3;
  trail: THREE.Vector3[];
  launching?: boolean;
};

export function InterceptorCraft({ position, velocity, trail, launching }: Props) {
  const group = useRef<THREE.Group>(null);
  const core = useRef<THREE.Mesh>(null);
  const outer = useRef<THREE.Mesh>(null);
  const glow = useRef<THREE.PointLight>(null);
  const tmpQuat = useMemo(() => new THREE.Quaternion(), []);
  const tmpMat = useMemo(() => new THREE.Matrix4(), []);
  const up = useMemo(() => new THREE.Vector3(0, 1, 0), []);

  useFrame(({ clock }) => {
    if (!group.current) return;
    group.current.position.copy(position);
    const dir = velocity.clone();
    if (dir.lengthSq() < 1e-6) dir.set(0, 0.15, -1);
    dir.normalize();
    tmpMat.lookAt(new THREE.Vector3(), dir, up);
    tmpQuat.setFromRotationMatrix(tmpMat);
    group.current.quaternion.slerp(tmpQuat, 0.22);

    const flicker = 0.75 + Math.sin(clock.elapsedTime * 48) * 0.25 + Math.random() * 0.08;
    if (core.current) {
      core.current.scale.set(flicker, flicker, launching ? 2.4 * flicker : 1.5 * flicker);
      (core.current.material as THREE.MeshStandardMaterial).emissiveIntensity =
        launching ? 5 : 3.2;
    }
    if (outer.current) {
      outer.current.scale.set(flicker * 1.1, flicker * 1.1, launching ? 2.0 : 1.35);
    }
    if (glow.current) {
      glow.current.intensity = launching ? 28 * flicker : 14 * flicker;
    }
  });

  return (
    <>
      <group ref={group} scale={7.5}>
        {/* titanium fuselage along +Z */}
        <mesh castShadow rotation={[Math.PI / 2, 0, 0]}>
          <capsuleGeometry args={[0.24, 1.7, 8, 16]} />
          <meshStandardMaterial color="#be123c" metalness={0.72} roughness={0.22} />
        </mesh>
        {/* ogive nose — cone default +Y, rotate to +Z */}
        <mesh position={[0, 0, 1.2]} rotation={[Math.PI / 2, 0, 0]} castShadow>
          <coneGeometry args={[0.24, 0.7, 16]} />
          <meshStandardMaterial color="#fecdd3" metalness={0.45} roughness={0.28} />
        </mesh>
        {/* radome tip */}
        <mesh position={[0, 0, 1.55]}>
          <sphereGeometry args={[0.12, 12, 12]} />
          <meshStandardMaterial color="#e2e8f0" metalness={0.3} roughness={0.35} />
        </mesh>
        {/* canards */}
        {[-1, 1].map((s) => (
          <mesh key={`c${s}`} position={[s * 0.28, 0, 0.55]} rotation={[0, 0, s * 0.15]} castShadow>
            <boxGeometry args={[0.55, 0.04, 0.28]} />
            <meshStandardMaterial color="#9f1239" metalness={0.55} roughness={0.3} />
          </mesh>
        ))}
        {/* cruciform fins */}
        {[0, 1, 2, 3].map((i) => {
          const a = (i / 4) * Math.PI * 2;
          return (
            <mesh
              key={i}
              position={[Math.cos(a) * 0.12, Math.sin(a) * 0.12, -0.65]}
              rotation={[0.15, 0, a]}
              castShadow
            >
              <boxGeometry args={[0.07, 0.85, 0.5]} />
              <meshStandardMaterial color="#881337" metalness={0.5} roughness={0.32} />
            </mesh>
          );
        })}
        {/* nozzle */}
        <mesh position={[0, 0, -1.05]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.2, 0.3, 0.28, 16]} />
          <meshStandardMaterial color="#0f172a" metalness={0.85} roughness={0.18} />
        </mesh>
        {/* afterburner outer */}
        <mesh ref={outer} position={[0, 0, -1.55]} rotation={[Math.PI / 2, 0, 0]}>
          <coneGeometry args={[0.28, 1.1, 14]} />
          <meshStandardMaterial
            color="#fb923c"
            emissive="#ea580c"
            emissiveIntensity={2.4}
            transparent
            opacity={0.55}
            toneMapped={false}
            depthWrite={false}
          />
        </mesh>
        {/* afterburner core */}
        <mesh ref={core} position={[0, 0, -1.35]} rotation={[Math.PI / 2, 0, 0]}>
          <coneGeometry args={[0.12, 0.85, 12]} />
          <meshStandardMaterial
            color="#fff7ed"
            emissive="#fdba74"
            emissiveIntensity={3.5}
            transparent
            opacity={0.9}
            toneMapped={false}
            depthWrite={false}
          />
        </mesh>
        <pointLight ref={glow} position={[0, 0, -1.3]} color="#fb923c" intensity={16} distance={70} />
      </group>
      <SmokeContrail trail={trail} active={trail.length > 1} launching={!!launching} />
    </>
  );
}
