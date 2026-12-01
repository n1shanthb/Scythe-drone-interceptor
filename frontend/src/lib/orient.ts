import * as THREE from "three";

const _right = new THREE.Vector3();
const _up = new THREE.Vector3();
const _fwd = new THREE.Vector3();
const _mat = new THREE.Matrix4();
const _worldUp = new THREE.Vector3(0, 1, 0);

/**
 * Align local +Z (nose) with forward, local +Y with up.
 * Avoids Matrix4.lookAt camera convention (which aims local -Z).
 */
export function quatFromForward(
  quat: THREE.Quaternion,
  forward: THREE.Vector3,
  worldUp: THREE.Vector3 = _worldUp,
): THREE.Quaternion {
  _fwd.copy(forward);
  if (_fwd.lengthSq() < 1e-10) {
    _fwd.set(0, 0, 1);
  } else {
    _fwd.normalize();
  }
  _right.crossVectors(worldUp, _fwd);
  if (_right.lengthSq() < 1e-10) {
    // Forward nearly parallel to worldUp — pick an arbitrary right.
    _right.set(1, 0, 0).cross(_fwd);
  }
  _right.normalize();
  _up.crossVectors(_fwd, _right).normalize();
  _mat.makeBasis(_right, _up, _fwd);
  return quat.setFromRotationMatrix(_mat);
}

/** Lead the nose slightly into lateral accel for visible AoA / turn bank. */
export function forwardWithAoA(
  out: THREE.Vector3,
  velocity: THREE.Vector3,
  accel: THREE.Vector3 | null | undefined,
  aoaGain = 0.06,
): THREE.Vector3 {
  out.copy(velocity);
  if (accel && accel.lengthSq() > 1e-6) {
    out.addScaledVector(accel, aoaGain);
  }
  if (out.lengthSq() < 1e-8) out.set(0, 0.15, -1);
  return out.normalize();
}
