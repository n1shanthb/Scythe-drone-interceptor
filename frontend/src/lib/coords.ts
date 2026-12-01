import * as THREE from "three";
import type { Vec3 } from "../types";

/** ENU (East, North, Up) → Three.js (x, y, z) with y-up: x=E, y=U, z=-N */
export function enuToThree(v: Vec3 | number[]): THREE.Vector3 {
  return new THREE.Vector3(v[0], v[2], -v[1]);
}

export function enuToThreeInPlace(
  out: THREE.Vector3,
  v: Vec3 | number[],
): THREE.Vector3 {
  return out.set(v[0], v[2], -v[1]);
}

export function lerpEnu(
  a: Vec3,
  b: Vec3,
  t: number,
  out: THREE.Vector3 = new THREE.Vector3(),
): THREE.Vector3 {
  const u = THREE.MathUtils.clamp(t, 0, 1);
  return out.set(
    a[0] + (b[0] - a[0]) * u,
    a[2] + (b[2] - a[2]) * u,
    -(a[1] + (b[1] - a[1]) * u),
  );
}

/** Orient +Z nose along ENU velocity (mapped to Three). */
export function lookAlongVelocity(
  quat: THREE.Quaternion,
  velEnu: Vec3 | number[],
  up = new THREE.Vector3(0, 1, 0),
): THREE.Quaternion {
  const dir = enuToThree(velEnu as Vec3);
  if (dir.lengthSq() < 1e-8) return quat;
  dir.normalize();
  const right = new THREE.Vector3().crossVectors(up, dir);
  if (right.lengthSq() < 1e-10) right.set(1, 0, 0).cross(dir);
  right.normalize();
  const trueUp = new THREE.Vector3().crossVectors(dir, right).normalize();
  const m = new THREE.Matrix4().makeBasis(right, trueUp, dir);
  return quat.setFromRotationMatrix(m);
}
