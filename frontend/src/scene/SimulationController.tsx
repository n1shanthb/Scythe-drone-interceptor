import { useEffect, useMemo, useRef, useState } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { enuToThree, lerpEnu } from "../lib/coords";
import { playLaunchWhoosh, resumeAudio } from "../lib/audio";
import { timeToIndex, useSimStore } from "../store";
import { TargetDrone } from "./TargetDrone";
import { InterceptorCraft } from "./InterceptorCraft";
import { BlastEffect } from "./BlastEffect";
import { PredictionRibbon } from "./PredictionRibbon";
import { CameraDirector } from "./CameraDirector";
import { TacticalReticles } from "./TacticalReticles";
import type { Vec3 } from "../types";

export function SimulationController() {
  const episode = useSimStore((s) => s.episode);
  const tick = useSimStore((s) => s.tick);
  const blastActive = useSimStore((s) => s.blastActive);
  const blastKey = useSimStore((s) => s.blastKey);
  const showPrediction = useSimStore((s) => s.showPrediction);
  const showUncertainty = useSimStore((s) => s.showUncertainty);
  const muted = useSimStore((s) => s.muted);

  const targetPos = useRef(new THREE.Vector3(100, 40, -100));
  const targetVel = useRef(new THREE.Vector3());
  const intPos = useRef(new THREE.Vector3());
  const intVel = useRef(new THREE.Vector3(0, 1, 0));
  const impactPos = useRef(new THREE.Vector3());
  const trailRef = useRef<THREE.Vector3[]>([]);
  const frameIdx = useRef(0);
  const launched = useRef(false);
  const [pred, setPred] = useState<Vec3[]>([]);
  const [predStd, setPredStd] = useState<Vec3[] | null>(null);
  const [trailTick, setTrailTick] = useState(0);
  const [targetVisible, setTargetVisible] = useState(true);
  const [launching, setLaunching] = useState(true);
  const [rangeM, setRangeM] = useState(0);
  const [closingMps, setClosingMps] = useState(0);

  useEffect(() => {
    launched.current = false;
    trailRef.current = [];
    setPred([]);
    setPredStd(null);
    setTargetVisible(true);
    setLaunching(true);
  }, [episode]);

  useFrame((_, dt) => {
    tick(Math.min(dt, 0.05));
    const ep = useSimStore.getState().episode;
    const time = useSimStore.getState().time;
    const blasting = useSimStore.getState().blastActive;
    if (!ep) return;

    const { i0, i1, u } = timeToIndex(ep, time);
    frameIdx.current = i0;
    lerpEnu(ep.target_true[i0], ep.target_true[i1], u, targetPos.current);
    const tv0 = ep.target_vel[i0];
    const tv1 = ep.target_vel[i1];
    targetVel.current.copy(
      enuToThree([
        tv0[0] + (tv1[0] - tv0[0]) * u,
        tv0[1] + (tv1[1] - tv0[1]) * u,
        tv0[2] + (tv1[2] - tv0[2]) * u,
      ]),
    );

    lerpEnu(ep.interceptor[i0], ep.interceptor[i1], u, intPos.current);
    const iv0 = ep.interceptor_vel[i0];
    const iv1 = ep.interceptor_vel[i1];
    intVel.current.copy(
      enuToThree([
        iv0[0] + (iv1[0] - iv0[0]) * u,
        iv0[1] + (iv1[1] - iv0[1]) * u,
        iv0[2] + (iv1[2] - iv0[2]) * u,
      ]),
    );
    impactPos.current.copy(enuToThree(ep.interceptor[ep.closest_idx]));

    const pts: THREE.Vector3[] = [];
    const start = Math.max(0, i0 - 90);
    for (let i = start; i <= i0; i++) pts.push(enuToThree(ep.interceptor[i]));
    pts.push(intPos.current.clone());
    trailRef.current = pts;

    // Throttle React state updates (~10 Hz) for prediction ribbon / flags
    if (Math.random() < 0.2 || Math.abs(time - (ep.t[i0] ?? 0)) < 0.02) {
      setPred(ep.predicted[i0] ?? []);
      setPredStd(ep.predicted_std ? ep.predicted_std[i0] : null);
      setTrailTick((n) => n + 1);
      setTargetVisible(!(blasting && ep.hit));
      setLaunching(time < 0.4);
      setRangeM(ep.range_m[i0] ?? 0);
      setClosingMps(ep.closing_mps[i0] ?? 0);
    }

    if (!muted && !launched.current && time > 0.02) {
      resumeAudio();
      playLaunchWhoosh();
      launched.current = true;
    }
  });

  const targetTrailPts = useMemo(() => {
    if (!episode) return [] as [number, number, number][];
    const upTo = Math.min(frameIdx.current, episode.target_true.length - 1);
    return episode.target_true
      .slice(0, upTo + 1)
      .map((p) => enuToThree(p).toArray() as [number, number, number]);
  }, [episode, trailTick]);

  if (!episode) return null;

  return (
    <>
      <TargetDrone
        position={targetPos.current}
        velocity={targetVel.current}
        visible={targetVisible}
      />
      <InterceptorCraft
        position={intPos.current}
        velocity={intVel.current}
        trail={trailRef.current}
        launching={launching}
      />
      {showPrediction && pred.length > 1 && (
        <PredictionRibbon
          predicted={pred}
          predictedStd={predStd}
          showUncertainty={showUncertainty && !!episode.has_uncertainty}
        />
      )}
      <BlastEffect key={blastKey} origin={impactPos.current} hit={episode.hit} />
      <CameraDirector
        targetPos={targetPos.current}
        interceptorPos={intPos.current}
        impactPos={impactPos.current}
        launching={launching}
      />
      <TacticalReticles
        targetPos={targetPos.current}
        interceptorPos={intPos.current}
        rangeM={rangeM}
        closingMps={closingMps}
        visibleTarget={targetVisible}
      />
      {targetTrailPts.length > 1 && <TargetTrailLine points={targetTrailPts} />}
    </>
  );
}

function TargetTrailLine({ points }: { points: [number, number, number][] }) {
  // Local import-free thin wrapper using drei Line via dynamic require pattern avoided —
  // inline primitive mesh line using memoized geometry rebuilt each points change.
  const geo = useMemo(
    () =>
      new THREE.BufferGeometry().setFromPoints(
        points.map((p) => new THREE.Vector3(p[0], p[1], p[2])),
      ),
    [points],
  );
  return (
    // @ts-expect-error R3F line
    <line geometry={geo}>
      <lineBasicMaterial color="#38bdf8" transparent opacity={0.4} />
    </line>
  );
}
