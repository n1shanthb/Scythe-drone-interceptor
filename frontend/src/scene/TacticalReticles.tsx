import { Html } from "@react-three/drei";
import * as THREE from "three";
import { useSimStore } from "../store";

type Props = {
  targetPos: THREE.Vector3;
  interceptorPos: THREE.Vector3;
  rangeM: number;
  closingMps: number;
  visibleTarget: boolean;
};

export function TacticalReticles({
  targetPos,
  interceptorPos,
  rangeM,
  closingMps,
  visibleTarget,
}: Props) {
  const blastActive = useSimStore((s) => s.blastActive);
  const episode = useSimStore((s) => s.episode);
  const hit = episode?.hit ?? false;

  return (
    <>
      {visibleTarget && !blastActive && (
        <Html position={targetPos} center distanceFactor={90} style={{ pointerEvents: "none" }}>
          <div className="reticle hostile">
            <div className="brackets" />
            <div className="tag">
              HOSTILE · TGT-01 · {rangeM.toFixed(0)}m · {closingMps.toFixed(0)} m/s
            </div>
          </div>
        </Html>
      )}
      {!blastActive && (
        <Html position={interceptorPos} center distanceFactor={90} style={{ pointerEvents: "none" }}>
          <div className="reticle friendly">
            <div className="brackets" />
            <div className="tag">INT-01</div>
          </div>
        </Html>
      )}
      {blastActive && (
        <Html position={interceptorPos} center distanceFactor={70} style={{ pointerEvents: "none" }}>
          <div className={`splash-banner ${hit ? "hit" : "miss"}`}>
            {hit ? "SPLASH — TARGET NEUTRALIZED" : "MISS — FLYBY"}
          </div>
        </Html>
      )}
    </>
  );
}
