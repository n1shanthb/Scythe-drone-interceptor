import { useEffect, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { useSimStore } from "../store";

type Props = {
  targetPos: THREE.Vector3;
  interceptorPos: THREE.Vector3;
  impactPos: THREE.Vector3;
  launching?: boolean;
};

export function CameraDirector({
  targetPos,
  interceptorPos,
  impactPos,
  launching,
}: Props) {
  const mode = useSimStore((s) => s.cameraMode);
  const shake = useSimStore((s) => s.shake);
  const blastActive = useSimStore((s) => s.blastActive);
  const blastAge = useSimStore((s) => s.blastAge);
  const controls = useRef<any>(null);
  const { camera } = useThree();
  const desired = useRef(new THREE.Vector3(120, 80, 120));
  const look = useRef(new THREE.Vector3());
  const vel = useRef(new THREE.Vector3());
  const baseFov = useRef(48);

  useEffect(() => {
    if (controls.current) controls.current.enabled = mode === "orbit";
  }, [mode]);

  useFrame((_, dt) => {
    const cam = camera as THREE.PerspectiveCamera;
    if (mode === "orbit") {
      if (shake > 0.01) {
        camera.position.x += (Math.random() - 0.5) * shake * 1.8;
        camera.position.y += (Math.random() - 0.5) * shake * 1.4;
      }
      return;
    }

    if (mode === "chase") {
      const back = interceptorPos.clone().sub(targetPos);
      if (back.lengthSq() < 1e-6) back.set(0, 0, 1);
      else back.normalize();
      desired.current
        .copy(interceptorPos)
        .addScaledVector(back, 58)
        .add(new THREE.Vector3(0, 24, 0));
      look.current.copy(targetPos).add(interceptorPos).multiplyScalar(0.5);
    } else if (mode === "target") {
      desired.current.copy(targetPos).add(new THREE.Vector3(-42, 30, 50));
      look.current.copy(targetPos);
    } else if (mode === "impact") {
      const ang = blastActive ? blastAge * 0.55 : 0;
      desired.current.set(
        impactPos.x + Math.cos(ang) * 70,
        impactPos.y + 42,
        impactPos.z + Math.sin(ang) * 70,
      );
      look.current.copy(impactPos);
    } else if (mode === "overhead") {
      const mid = interceptorPos.clone().add(targetPos).multiplyScalar(0.5);
      desired.current.set(mid.x, 240, mid.z + 2);
      look.current.copy(mid);
    }

    // spring-damper
    const to = desired.current.clone().sub(camera.position);
    vel.current.addScaledVector(to, 18 * dt);
    vel.current.multiplyScalar(Math.exp(-6 * dt));
    camera.position.addScaledVector(vel.current, dt);

    if (shake > 0.01) {
      camera.position.x += (Math.random() - 0.5) * shake * 2.4;
      camera.position.y += (Math.random() - 0.5) * shake * 1.8;
      camera.position.z += (Math.random() - 0.5) * shake * 2.4;
    }

    camera.lookAt(look.current);
    if (controls.current) controls.current.target.copy(look.current);

    // FOV kick
    let fov = baseFov.current;
    if (launching) fov = baseFov.current + 4;
    if (blastActive && blastAge < 0.35) fov = baseFov.current + 7;
    cam.fov = THREE.MathUtils.lerp(cam.fov, fov, 0.08);
    cam.updateProjectionMatrix();
  });

  return (
    <OrbitControls
      ref={controls}
      enableDamping
      dampingFactor={0.08}
      maxPolarAngle={Math.PI * 0.49}
      minDistance={18}
      maxDistance={900}
      target={[0, 20, 0]}
    />
  );
}
