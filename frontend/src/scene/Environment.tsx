import { useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import {
  Cloud,
  Clouds,
  Environment as DreiEnvironment,
  Sky,
} from "@react-three/drei";
import * as THREE from "three";
import { useSimStore } from "../store";
import type { LightingPreset } from "../types";

const LIGHT: Record<
  LightingPreset,
  {
    sun: [number, number, number];
    amb: number;
    dir: number;
    fog: string;
    bg: string;
    hemiSky: string;
    hemiGround: string;
    inclination: number;
    turbidity: number;
    rayleigh: number;
  }
> = {
  dusk: {
    sun: [220, 55, 40],
    amb: 0.28,
    dir: 1.55,
    fog: "#1a1520",
    bg: "#120e18",
    hemiSky: "#fbbf24",
    hemiGround: "#1e293b",
    inclination: 0.52,
    turbidity: 8,
    rayleigh: 2.2,
  },
  day: {
    sun: [160, 220, 80],
    amb: 0.45,
    dir: 1.8,
    fog: "#87a0b8",
    bg: "#6b8cae",
    hemiSky: "#bfdbfe",
    hemiGround: "#64748b",
    inclination: 0.42,
    turbidity: 3,
    rayleigh: 1.0,
  },
  night: {
    sun: [40, 20, -80],
    amb: 0.12,
    dir: 0.35,
    fog: "#050810",
    bg: "#03060c",
    hemiSky: "#1e3a5f",
    hemiGround: "#0a0f18",
    inclination: 0.62,
    turbidity: 2,
    rayleigh: 0.4,
  },
};

function noise2(x: number, z: number) {
  const n =
    Math.sin(x * 0.012) * Math.cos(z * 0.01) * 18 +
    Math.sin(x * 0.035 + 1.7) * Math.cos(z * 0.028) * 7 +
    Math.sin(x * 0.08) * Math.cos(z * 0.07) * 2.5;
  return n;
}

function Terrain() {
  const geo = useMemo(() => {
    const g = new THREE.PlaneGeometry(2400, 2400, 180, 180);
    g.rotateX(-Math.PI / 2);
    const pos = g.attributes.position as THREE.BufferAttribute;
    const colors = new Float32Array(pos.count * 3);
    const cFlat = new THREE.Color("#3d4a3a");
    const cHill = new THREE.Color("#5a6b4a");
    const cRock = new THREE.Color("#6b6358");
    const cPeak = new THREE.Color("#8a8578");
    const tmp = new THREE.Color();
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const z = pos.getZ(i);
      const r = Math.hypot(x, z);
      let h = 0;
      if (r > 90) {
        const edge = Math.min(1, (r - 90) / 400);
        h = noise2(x, z) * edge * edge;
        if (r > 700) h += ((r - 700) / 200) * 35;
      }
      pos.setY(i, h);
      if (r < 100) tmp.copy(cFlat);
      else if (h < 8) tmp.copy(cHill);
      else if (h < 25) tmp.copy(cRock);
      else tmp.copy(cPeak);
      colors[i * 3] = tmp.r;
      colors[i * 3 + 1] = tmp.g;
      colors[i * 3 + 2] = tmp.b;
    }
    g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    g.computeVertexNormals();
    return g;
  }, []);

  return (
    <mesh geometry={geo} receiveShadow>
      <meshStandardMaterial
        vertexColors
        roughness={0.92}
        metalness={0.04}
        flatShading={false}
      />
    </mesh>
  );
}

function RangeRings() {
  return (
    <group position={[0, 0.08, 0]}>
      {[100, 200, 400, 600].map((r) => (
        <mesh key={r} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[r - 0.6, r + 0.6, 96]} />
          <meshBasicMaterial
            color="#2dd4bf"
            transparent
            opacity={0.12}
            side={THREE.DoubleSide}
            depthWrite={false}
          />
        </mesh>
      ))}
    </group>
  );
}

function LaunchPad() {
  return (
    <group>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.04, 0]} receiveShadow>
        <circleGeometry args={[9, 8]} />
        <meshStandardMaterial color="#2a2f36" roughness={0.75} metalness={0.25} />
      </mesh>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.06, 0]}>
        <ringGeometry args={[7.2, 8.4, 8]} />
        <meshStandardMaterial
          color="#f59e0b"
          emissive="#d97706"
          emissiveIntensity={0.35}
          roughness={0.5}
        />
      </mesh>
      {[0, 1, 2, 3, 4, 5, 6, 7].map((i) => {
        const a = (i / 8) * Math.PI * 2 + Math.PI / 8;
        return (
          <mesh
            key={i}
            position={[Math.cos(a) * 5.5, 0.07, Math.sin(a) * 5.5]}
            rotation={[-Math.PI / 2, 0, a]}
          >
            <planeGeometry args={[1.8, 0.35]} />
            <meshStandardMaterial color="#fbbf24" roughness={0.6} />
          </mesh>
        );
      })}
      {[0, 1, 2, 3].map((i) => {
        const a = (i / 4) * Math.PI * 2;
        return (
          <mesh key={`p${i}`} position={[Math.cos(a) * 4.2, 0.9, Math.sin(a) * 4.2]} castShadow>
            <boxGeometry args={[0.4, 1.8, 0.4]} />
            <meshStandardMaterial color="#64748b" metalness={0.55} roughness={0.35} />
          </mesh>
        );
      })}
    </group>
  );
}

function LauncherTurret({ targetAz }: { targetAz: number }) {
  const yaw = useRef<THREE.Group>(null);
  useFrame(() => {
    if (!yaw.current) return;
    const desired = -targetAz; // ENU azimuth → Three yaw
    yaw.current.rotation.y = THREE.MathUtils.lerp(yaw.current.rotation.y, desired, 0.04);
  });
  return (
    <group position={[14, 0, -8]}>
      <mesh position={[0, 0.6, 0]} castShadow>
        <cylinderGeometry args={[1.4, 1.8, 1.2, 12]} />
        <meshStandardMaterial color="#3f4650" metalness={0.5} roughness={0.45} />
      </mesh>
      <group ref={yaw} position={[0, 1.4, 0]}>
        <mesh castShadow rotation={[0.35, 0, 0]} position={[0, 0.6, 0.2]}>
          <boxGeometry args={[2.4, 0.7, 1.6]} />
          <meshStandardMaterial color="#525a66" metalness={0.6} roughness={0.35} />
        </mesh>
        {[-0.75, -0.25, 0.25, 0.75].map((x) => (
          <mesh key={x} position={[x, 0.85, 1.2]} rotation={[Math.PI / 2.4, 0, 0]} castShadow>
            <cylinderGeometry args={[0.16, 0.18, 2.4, 12]} />
            <meshStandardMaterial color="#1f2937" metalness={0.75} roughness={0.25} />
          </mesh>
        ))}
      </group>
    </group>
  );
}

function RadarTower() {
  const dish = useRef<THREE.Group>(null);
  const sweep = useRef<THREE.Mesh>(null);
  useFrame((_, dt) => {
    if (dish.current) dish.current.rotation.y += dt * 0.55;
    if (sweep.current) sweep.current.rotation.y += dt * 1.1;
  });
  return (
    <group position={[-16, 0, 12]}>
      {/* lattice legs */}
      {[0, 1, 2, 3].map((i) => {
        const a = (i / 4) * Math.PI * 2 + Math.PI / 4;
        return (
          <mesh
            key={i}
            position={[Math.cos(a) * 1.1, 4, Math.sin(a) * 1.1]}
            castShadow
          >
            <boxGeometry args={[0.12, 8, 0.12]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.7} roughness={0.3} />
          </mesh>
        );
      })}
      {[2, 4, 6].map((y) => (
        <mesh key={y} position={[0, y, 0]}>
          <torusGeometry args={[1.15, 0.05, 8, 24]} />
          <meshStandardMaterial color="#cbd5e1" metalness={0.6} roughness={0.35} />
        </mesh>
      ))}
      <group ref={dish} position={[0, 8.2, 0]}>
        <mesh rotation={[0.5, 0, 0]} castShadow>
          <sphereGeometry args={[2.1, 32, 20, 0, Math.PI * 2, 0, Math.PI / 2.15]} />
          <meshStandardMaterial
            color="#e2e8f0"
            metalness={0.9}
            roughness={0.18}
            side={THREE.DoubleSide}
          />
        </mesh>
        <mesh position={[0, 0.15, 1.1]}>
          <boxGeometry args={[0.12, 0.12, 1.4]} />
          <meshStandardMaterial color="#fbbf24" emissive="#f59e0b" emissiveIntensity={0.8} />
        </mesh>
      </group>
      <mesh ref={sweep} position={[0, 0.2, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[28, 48, 0, Math.PI / 5]} />
        <meshBasicMaterial
          color="#4ade80"
          transparent
          opacity={0.08}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
    </group>
  );
}

function CommandShelter() {
  const beacon = useRef<THREE.Mesh>(null);
  useFrame(({ clock }) => {
    if (!beacon.current) return;
    const mat = beacon.current.material as THREE.MeshStandardMaterial;
    mat.emissiveIntensity = 0.4 + Math.sin(clock.elapsedTime * 6) * 0.6;
  });
  return (
    <group position={[-18, 0, -14]}>
      <mesh position={[0, 1.4, 0]} castShadow receiveShadow>
        <boxGeometry args={[10, 2.8, 6]} />
        <meshStandardMaterial color="#3b4450" roughness={0.82} metalness={0.15} />
      </mesh>
      <mesh position={[0, 3.05, 0]} castShadow>
        <boxGeometry args={[10.4, 0.35, 6.4]} />
        <meshStandardMaterial color="#1f2937" roughness={0.7} />
      </mesh>
      <mesh position={[3.2, 5.2, 0]} castShadow>
        <cylinderGeometry args={[0.08, 0.1, 4.2, 8]} />
        <meshStandardMaterial color="#94a3b8" metalness={0.6} roughness={0.35} />
      </mesh>
      <mesh ref={beacon} position={[3.2, 7.4, 0]}>
        <sphereGeometry args={[0.18, 12, 12]} />
        <meshStandardMaterial color="#ef4444" emissive="#ef4444" emissiveIntensity={1} />
      </mesh>
      {/* floodlights */}
      {[
        [22, 0, 18],
        [-22, 0, 18],
        [22, 0, -18],
        [-8, 0, 22],
      ].map(([x, , z], i) => (
        <group key={i} position={[x, 0, z]}>
          <mesh position={[0, 3, 0]} castShadow>
            <cylinderGeometry args={[0.12, 0.18, 6, 8]} />
            <meshStandardMaterial color="#475569" metalness={0.5} roughness={0.4} />
          </mesh>
          <spotLight
            position={[0, 5.8, 0]}
            angle={0.55}
            penumbra={0.5}
            intensity={18}
            distance={80}
            color="#fde68a"
            castShadow={false}
            target-position={[0, 0, 0]}
          />
          <mesh position={[0, 6.1, 0]}>
            <sphereGeometry args={[0.25, 10, 10]} />
            <meshStandardMaterial color="#fef3c7" emissive="#fbbf24" emissiveIntensity={1.2} />
          </mesh>
        </group>
      ))}
    </group>
  );
}

function ProtectedDome({ radius }: { radius: number }) {
  const ring = useRef<THREE.Mesh>(null);
  useFrame(({ clock }) => {
    if (ring.current) {
      ring.current.rotation.y = clock.elapsedTime * 0.3;
      const s = 1 + Math.sin(clock.elapsedTime * 1.8) * 0.015;
      ring.current.scale.set(s, 1, s);
    }
  });
  return (
    <group>
      <mesh>
        <sphereGeometry args={[radius, 64, 32, 0, Math.PI * 2, 0, Math.PI / 2]} />
        <meshPhysicalMaterial
          color="#22c55e"
          transparent
          opacity={0.07}
          roughness={0.2}
          metalness={0.1}
          transmission={0.55}
          thickness={2}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
      <mesh ref={ring} rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.2, 0]}>
        <ringGeometry args={[radius * 0.94, radius, 96]} />
        <meshBasicMaterial color="#4ade80" transparent opacity={0.4} side={THREE.DoubleSide} />
      </mesh>
    </group>
  );
}

export function Environment() {
  const lighting = useSimStore((s) => s.lighting);
  const dome = useSimStore((s) => s.episode?.protected_dome_m ?? 50);
  const episode = useSimStore((s) => s.episode);
  const time = useSimStore((s) => s.time);
  const L = LIGHT[lighting];

  const targetAz = useMemo(() => {
    if (!episode || episode.target_true.length === 0) return 0;
    const idx = Math.min(
      episode.target_true.length - 1,
      Math.max(0, Math.floor((time / Math.max(episode.t[episode.t.length - 1], 1e-6)) * (episode.n_frames - 1))),
    );
    const p = episode.target_true[idx];
    return Math.atan2(p[0], p[1]); // atan2(E, N)
  }, [episode, time]);

  return (
    <>
      <color attach="background" args={[L.bg]} />
      <fog attach="fog" args={[L.fog, lighting === "night" ? 180 : 320, lighting === "day" ? 1800 : 1200]} />
      <ambientLight intensity={L.amb} />
      <hemisphereLight args={[L.hemiSky, L.hemiGround, 0.55]} />
      <directionalLight
        castShadow
        intensity={L.dir}
        position={L.sun}
        shadow-mapSize={[2048, 2048]}
        shadow-bias={-0.0002}
        shadow-camera-far={1400}
        shadow-camera-left={-450}
        shadow-camera-right={450}
        shadow-camera-top={450}
        shadow-camera-bottom={-450}
        color={lighting === "dusk" ? "#ffd6a5" : lighting === "night" ? "#93c5fd" : "#ffffff"}
      />
      <Sky
        distance={450000}
        sunPosition={L.sun}
        inclination={L.inclination}
        azimuth={0.22}
        mieCoefficient={0.005}
        rayleigh={L.rayleigh}
        turbidity={L.turbidity}
      />
      <DreiEnvironment preset={lighting === "night" ? "night" : lighting === "dusk" ? "sunset" : "city"} />
      <Clouds material={THREE.MeshBasicMaterial} limit={18}>
        <Cloud seed={1} position={[80, 120, -200]} speed={0.08} opacity={0.35} bounds={[80, 12, 40]} volume={40} color="#f8fafc" />
        <Cloud seed={2} position={[-160, 140, 60]} speed={0.05} opacity={0.28} bounds={[100, 14, 50]} volume={50} color="#e2e8f0" />
        <Cloud seed={3} position={[200, 160, 180]} speed={0.06} opacity={0.22} bounds={[90, 10, 60]} volume={45} color="#cbd5e1" />
      </Clouds>
      <Terrain />
      <RangeRings />
      <LaunchPad />
      <LauncherTurret targetAz={targetAz} />
      <RadarTower />
      <CommandShelter />
      <ProtectedDome radius={dome} />
    </>
  );
}
