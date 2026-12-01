import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { forwardWithAoA, quatFromForward } from "../lib/orient";
import { SmokeContrail } from "./SmokeContrail";

type Props = {
  position: THREE.Vector3;
  velocity: THREE.Vector3;
  accel?: THREE.Vector3;
  trail: THREE.Vector3[];
  launching?: boolean;
  visible?: boolean;
};

function buildBodyProfile(): THREE.LatheGeometry {
  // Tamir / AIM-9X-ish tangent-ogive, ~3 m long, 0.16 m radius (local units).
  const pts: THREE.Vector2[] = [];
  const L = 3.05;
  const R = 0.155;
  for (let i = 0; i <= 28; i++) {
    const u = i / 28;
    const z = -1.45 + u * L; // nose at +z ≈ 1.6
    let r: number;
    if (u < 0.18) {
      // ogive nose
      const t = u / 0.18;
      r = R * Math.sqrt(Math.max(0, 1 - (1 - t) * (1 - t) * 0.92));
    } else if (u > 0.92) {
      // boat-tail / nozzle
      const t = (u - 0.92) / 0.08;
      r = R * (1 - 0.35 * t);
    } else {
      r = R;
    }
    pts.push(new THREE.Vector2(Math.max(0.02, r), z));
  }
  return new THREE.LatheGeometry(pts, 24);
}

export function InterceptorCraft({
  position,
  velocity,
  accel,
  trail,
  launching,
  visible = true,
}: Props) {
  const group = useRef<THREE.Group>(null);
  const canards = useRef<THREE.Group>(null);
  const fins = useRef<THREE.Group>(null);
  const core = useRef<THREE.Mesh>(null);
  const outer = useRef<THREE.Mesh>(null);
  const diamond = useRef<THREE.Group>(null);
  const glow = useRef<THREE.PointLight>(null);
  const tmpQuat = useMemo(() => new THREE.Quaternion(), []);
  const tmpFwd = useMemo(() => new THREE.Vector3(), []);
  const bodyGeo = useMemo(() => buildBodyProfile(), []);

  useFrame(({ clock }) => {
    if (!group.current || !visible) return;
    group.current.position.copy(position);
    forwardWithAoA(tmpFwd, velocity, accel, 0.07);
    quatFromForward(tmpQuat, tmpFwd);
    group.current.quaternion.slerp(tmpQuat, 0.28);

    // Fin / canard deflection from lateral G (accel projected into body frame)
    const lat = accel ? Math.hypot(accel.x, accel.y, accel.z) / 78.5 : 0;
    const deflect = THREE.MathUtils.clamp(lat * 0.35, -0.55, 0.55);
    if (canards.current) {
      canards.current.children.forEach((c, i) => {
        c.rotation.x = deflect * (i % 2 === 0 ? 1 : -1);
      });
    }
    if (fins.current) {
      fins.current.children.forEach((c, i) => {
        c.rotation.y = deflect * 0.65 * (i % 2 === 0 ? 1 : -0.8);
      });
    }

    const flicker =
      0.75 + Math.sin(clock.elapsedTime * 52) * 0.22 + Math.random() * 0.08;
    if (core.current) {
      core.current.scale.set(flicker, flicker, launching ? 2.6 * flicker : 1.55 * flicker);
      (core.current.material as THREE.MeshStandardMaterial).emissiveIntensity =
        launching ? 6 : 3.4;
    }
    if (outer.current) {
      outer.current.scale.set(flicker * 1.05, flicker * 1.05, launching ? 2.2 : 1.4);
    }
    if (glow.current) {
      glow.current.intensity = launching ? 32 * flicker : 16 * flicker;
    }
    if (diamond.current) {
      diamond.current.visible = velocity.length() > 28;
      diamond.current.children.forEach((c, i) => {
        const m = (c as THREE.Mesh).material as THREE.MeshBasicMaterial;
        m.opacity = 0.35 + Math.sin(clock.elapsedTime * 40 + i) * 0.2;
      });
    }
  });

  return (
    <>
      <group ref={group} visible={visible} scale={1}>
        {/* titanium / olive tactical body */}
        <mesh geometry={bodyGeo} castShadow>
          <meshStandardMaterial color="#9ca3af" metalness={0.78} roughness={0.28} />
        </mesh>
        {/* IR seeker dome */}
        <mesh position={[0, 0, 1.58]} castShadow>
          <sphereGeometry args={[0.13, 20, 16]} />
          <meshStandardMaterial
            color="#0f172a"
            metalness={0.15}
            roughness={0.08}
            transparent
            opacity={0.85}
          />
        </mesh>
        {/* seeker collar */}
        <mesh position={[0, 0, 1.42]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.158, 0.158, 0.08, 20]} />
          <meshStandardMaterial color="#1f2937" metalness={0.85} roughness={0.2} />
        </mesh>
        {/* yellow ordnance band */}
        <mesh position={[0, 0, 0.55]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.158, 0.158, 0.07, 20]} />
          <meshStandardMaterial color="#ca8a04" metalness={0.35} roughness={0.45} />
        </mesh>
        {/* olive tactical band */}
        <mesh position={[0, 0, -0.15]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.158, 0.158, 0.1, 20]} />
          <meshStandardMaterial color="#3f4a3a" metalness={0.4} roughness={0.5} />
        </mesh>
        {/* wiring conduit strake */}
        <mesh position={[0.16, 0, 0.2]} castShadow>
          <boxGeometry args={[0.03, 0.04, 2.2]} />
          <meshStandardMaterial color="#374151" metalness={0.6} roughness={0.35} />
        </mesh>

        {/* forward canards — deflect with G */}
        <group ref={canards}>
          {[0, 1, 2, 3].map((i) => {
            const a = (i / 4) * Math.PI * 2 + Math.PI / 4;
            return (
              <mesh
                key={`can${i}`}
                position={[Math.cos(a) * 0.14, Math.sin(a) * 0.14, 0.85]}
                rotation={[0, 0, a]}
                castShadow
              >
                <boxGeometry args={[0.04, 0.42, 0.22]} />
                <meshStandardMaterial color="#6b7280" metalness={0.7} roughness={0.25} />
              </mesh>
            );
          })}
        </group>

        {/* cruciform tail rollerons */}
        <group ref={fins}>
          {[0, 1, 2, 3].map((i) => {
            const a = (i / 4) * Math.PI * 2;
            return (
              <mesh
                key={`fin${i}`}
                position={[Math.cos(a) * 0.1, Math.sin(a) * 0.1, -1.05]}
                rotation={[0.12, 0, a]}
                castShadow
              >
                <boxGeometry args={[0.035, 0.55, 0.38]} />
                <meshStandardMaterial color="#4b5563" metalness={0.65} roughness={0.3} />
              </mesh>
            );
          })}
        </group>

        {/* nozzle */}
        <mesh position={[0, 0, -1.48]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.1, 0.16, 0.22, 16]} />
          <meshStandardMaterial color="#111827" metalness={0.9} roughness={0.15} />
        </mesh>

        {/* Mach shock diamonds */}
        <group ref={diamond} position={[0, 0, -1.85]}>
          {[0, 1, 2].map((i) => (
            <mesh key={i} position={[0, 0, -0.22 * i]} rotation={[Math.PI / 2, 0, 0]}>
              <coneGeometry args={[0.07 - i * 0.012, 0.16, 8]} />
              <meshBasicMaterial
                color="#fdba74"
                transparent
                opacity={0.45}
                depthWrite={false}
                toneMapped={false}
              />
            </mesh>
          ))}
        </group>

        {/* afterburner outer */}
        <mesh ref={outer} position={[0, 0, -1.75]} rotation={[Math.PI / 2, 0, 0]}>
          <coneGeometry args={[0.2, 0.95, 14]} />
          <meshStandardMaterial
            color="#fb923c"
            emissive="#ea580c"
            emissiveIntensity={2.6}
            transparent
            opacity={0.5}
            toneMapped={false}
            depthWrite={false}
          />
        </mesh>
        {/* afterburner core */}
        <mesh ref={core} position={[0, 0, -1.6]} rotation={[Math.PI / 2, 0, 0]}>
          <coneGeometry args={[0.08, 0.7, 12]} />
          <meshStandardMaterial
            color="#fff7ed"
            emissive="#fdba74"
            emissiveIntensity={4}
            transparent
            opacity={0.92}
            toneMapped={false}
            depthWrite={false}
          />
        </mesh>
        <pointLight
          ref={glow}
          position={[0, 0, -1.55]}
          color="#fb923c"
          intensity={18}
          distance={55}
        />
      </group>
      <SmokeContrail trail={trail} active={trail.length > 1 && visible} launching={!!launching} />
    </>
  );
}
