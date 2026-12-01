import { useMemo } from "react";
import * as THREE from "three";
import { Line } from "@react-three/drei";
import { enuToThree } from "../lib/coords";
import type { Vec3 } from "../types";

type Props = {
  predicted: Vec3[];
  predictedStd?: Vec3[] | null;
  showUncertainty?: boolean;
};

export function PredictionRibbon({ predicted, predictedStd, showUncertainty }: Props) {
  const pts = useMemo(
    () => predicted.map((p) => enuToThree(p).toArray() as [number, number, number]),
    [predicted],
  );

  const corridor = useMemo(() => {
    if (!showUncertainty || !predictedStd || predictedStd.length < 2) return null;
    const up: [number, number, number][] = [];
    const dn: [number, number, number][] = [];
    for (let i = 0; i < predicted.length; i++) {
      const p = enuToThree(predicted[i]);
      const sig = Math.hypot(...predictedStd[i]) * 1.15;
      let lat = new THREE.Vector3();
      if (i < predicted.length - 1) {
        const n = enuToThree(predicted[i + 1]).sub(p);
        lat.set(-n.z, 0, n.x).normalize();
      } else if (i > 0) {
        const n = p.clone().sub(enuToThree(predicted[i - 1]));
        lat.set(-n.z, 0, n.x).normalize();
      } else lat.set(1, 0, 0);
      if (lat.lengthSq() < 1e-8) lat.set(1, 0, 0);
      const u = p.clone().addScaledVector(lat, sig);
      const d = p.clone().addScaledVector(lat, -sig);
      up.push([u.x, u.y, u.z]);
      dn.push([d.x, d.y, d.z]);
    }
    return { up, dn };
  }, [predicted, predictedStd, showUncertainty]);

  if (pts.length < 2) return null;
  return (
    <group>
      <Line
        points={pts}
        color="#e9d5ff"
        lineWidth={2.5}
        dashed
        dashSize={4}
        gapSize={2.5}
        transparent
        opacity={0.95}
      />
      <Line points={pts} color="#a855f7" lineWidth={6} transparent opacity={0.18} />
      {corridor && (
        <>
          <Line points={corridor.up} color="#c084fc" lineWidth={1.5} transparent opacity={0.45} />
          <Line points={corridor.dn} color="#c084fc" lineWidth={1.5} transparent opacity={0.45} />
        </>
      )}
    </group>
  );
}
