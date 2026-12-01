import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { useSimStore } from "../store";

type Props = {
  targetPos: THREE.Vector3;
  interceptorPos: THREE.Vector3;
  interceptorVel: THREE.Vector3;
  interceptorAcc: THREE.Vector3;
};

function project(
  v: THREE.Vector3,
  camera: THREE.Camera,
): { x: number; y: number; visible: boolean } {
  const p = v.clone().project(camera);
  const visible = p.z < 1 && p.x >= -1.15 && p.x <= 1.15 && p.y >= -1.15 && p.y <= 1.15;
  return { x: p.x, y: p.y, visible };
}

/** Pushes NDC projections into the zustand store for the 2D HUD canvas. */
export function HudProjector({
  targetPos,
  interceptorPos,
  interceptorVel,
  interceptorAcc,
}: Props) {
  const { camera } = useThree();
  const setHud = useSimStore((s) => s.setHud);
  const blastActive = useSimStore((s) => s.blastActive);

  useFrame(() => {
    const lead = interceptorPos
      .clone()
      .addScaledVector(interceptorVel.clone().normalize(), 12);
    const g = interceptorAcc.length() / 9.80665;
    setHud({
      hudTarget: blastActive ? { x: 0, y: 0, visible: false } : project(targetPos, camera),
      hudInterceptor: blastActive
        ? { x: 0, y: 0, visible: false }
        : project(interceptorPos, camera),
      hudLead: blastActive ? { x: 0, y: 0, visible: false } : project(lead, camera),
      hudGLoad: g,
      hudSpeed: interceptorVel.length(),
    });
  });

  return null;
}
