import { useEffect, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { useSimStore } from "../store";

type Props = {
  targetPos: THREE.Vector3;
  interceptorPos: THREE.Vector3;
  interceptorVel?: THREE.Vector3;
  impactPos: THREE.Vector3;
  launching?: boolean;
};

export function CameraDirector({
  targetPos,
  interceptorPos,
  interceptorVel,
  impactPos,
  launching,
}: Props) {
  const mode = useSimStore((s) => s.cameraMode);
  const shake = useSimStore((s) => s.shake);
  const blastActive = useSimStore((s) => s.blastActive);
  const blastAge = useSimStore((s) => s.blastAge);
  const episode = useSimStore((s) => s.episode);
  const time = useSimStore((s) => s.time);
  const controls = useRef<any>(null);
  const { camera } = useThree();
  const desired = useRef(new THREE.Vector3(40, 25, 40));
  const look = useRef(new THREE.Vector3());
  const vel = useRef(new THREE.Vector3());
  const baseFov = useRef(52);

  useEffect(() => {
    if (controls.current) controls.current.enabled = mode === "orbit";
  }, [mode]);

  useFrame((_, dt) => {
    const cam = camera as THREE.PerspectiveCamera;
    if (mode === "orbit") {
      if (shake > 0.01) {
        camera.position.x += (Math.random() - 0.5) * shake * 1.2;
        camera.position.y += (Math.random() - 0.5) * shake * 0.9;
      }
      return;
    }

    const speed = interceptorVel?.length() ?? 40;
    const impactT = episode ? (episode.t[episode.closest_idx] ?? 0) : 0;
    const tti = impactT - time;

    if (mode === "chase") {
      // Tight over-the-shoulder chase along missile velocity (not LOS, which collapses at impact)
      const back = (interceptorVel?.clone() ?? interceptorPos.clone().sub(targetPos)).multiplyScalar(-1);
      if (back.lengthSq() < 1e-6) back.set(0, 0, 1);
      else back.normalize();
      const dist = blastActive ? 16 : 9.5;
      desired.current
        .copy(interceptorPos)
        .addScaledVector(back, dist)
        .add(new THREE.Vector3(0, 2.8, 0));
      if (blastActive) {
        look.current.copy(impactPos);
      } else {
        look.current.copy(interceptorPos).addScaledVector(back.clone().multiplyScalar(-1), 18);
        look.current.lerp(targetPos, 0.35);
      }
    } else if (mode === "seeker") {
      // Missile POV — slightly behind nose looking at target
      const fwd = interceptorVel?.clone() ?? targetPos.clone().sub(interceptorPos);
      if (fwd.lengthSq() < 1e-6) fwd.set(0, 0, -1);
      else fwd.normalize();
      desired.current.copy(interceptorPos).addScaledVector(fwd, 0.35).add(new THREE.Vector3(0, 0.15, 0));
      look.current.copy(targetPos);
    } else if (mode === "target") {
      desired.current.copy(targetPos).add(new THREE.Vector3(-8, 5, 10));
      look.current.copy(targetPos);
    } else if (mode === "impact") {
      // Launch pad watch early, then flyby near impact
      if (!blastActive && tti > 0.8 && time < 1.2) {
        desired.current.set(22, 6, 14);
        look.current.copy(interceptorPos);
      } else {
        const ang = blastActive ? blastAge * 0.7 : Math.max(0, 0.8 - tti) * 2;
        desired.current.set(
          impactPos.x + Math.cos(ang) * 18,
          impactPos.y + 8,
          impactPos.z + Math.sin(ang) * 18,
        );
        look.current.copy(impactPos);
      }
    } else if (mode === "overhead") {
      const mid = interceptorPos.clone().add(targetPos).multiplyScalar(0.5);
      desired.current.set(mid.x, 160, mid.z + 2);
      look.current.copy(mid);
    }

    const spring = mode === "seeker" ? 28 : 16;
    const damp = mode === "seeker" ? 10 : 6;
    const to = desired.current.clone().sub(camera.position);
    vel.current.addScaledVector(to, spring * dt);
    vel.current.multiplyScalar(Math.exp(-damp * dt));
    camera.position.addScaledVector(vel.current, dt);

    const buffet = Math.min(1.2, speed / 55) * (mode === "chase" || mode === "seeker" ? 0.35 : 0.1);
    if (shake > 0.01 || buffet > 0.05) {
      const amp = shake * 1.6 + buffet;
      camera.position.x += (Math.random() - 0.5) * amp;
      camera.position.y += (Math.random() - 0.5) * amp * 0.7;
      camera.position.z += (Math.random() - 0.5) * amp;
    }

    camera.lookAt(look.current);
    if (controls.current) controls.current.target.copy(look.current);

    let fov = baseFov.current;
    if (mode === "seeker") fov = 68;
    if (launching) fov += 3;
    if (blastActive && blastAge < 0.35) fov += 6;
    fov += Math.min(6, speed * 0.04);
    cam.fov = THREE.MathUtils.lerp(cam.fov, fov, 0.1);
    cam.updateProjectionMatrix();
  });

  return (
    <OrbitControls
      ref={controls}
      enableDamping
      dampingFactor={0.08}
      maxPolarAngle={Math.PI * 0.49}
      minDistance={4}
      maxDistance={900}
      target={[0, 12, 0]}
    />
  );
}
