import { useEffect, useMemo } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import {
  EffectComposer,
  Bloom,
  Vignette,
  ChromaticAberration,
} from "@react-three/postprocessing";
import { BlendFunction } from "postprocessing";
import * as THREE from "three";
import { Environment } from "./Environment";
import { SimulationController } from "./SimulationController";
import { useSimStore } from "../store";

function ToneMappingSetup() {
  const { gl } = useThree();
  useEffect(() => {
    gl.toneMapping = THREE.ACESFilmicToneMapping;
    gl.toneMappingExposure = 1.05;
    gl.outputColorSpace = THREE.SRGBColorSpace;
    gl.shadowMap.type = THREE.PCFShadowMap;
  }, [gl]);
  return null;
}

function PostFX() {
  const chrom = useSimStore((s) => s.chromAberration);
  const offset = useMemo(
    () => new THREE.Vector2(chrom * 0.0028, chrom * 0.002) as THREE.Vector2,
    [chrom],
  );
  return (
    <EffectComposer multisampling={4}>
      <Bloom
        intensity={1.05}
        luminanceThreshold={0.55}
        luminanceSmoothing={0.35}
        mipmapBlur
      />
      <Vignette eskil={false} offset={0.22} darkness={0.55} />
      {chrom > 0.02 ? (
        <ChromaticAberration
          blendFunction={BlendFunction.NORMAL}
          offset={offset}
          radialModulation={false}
          modulationOffset={0}
        />
      ) : (
        <></>
      )}
    </EffectComposer>
  );
}

export function World() {
  const hasEpisode = useSimStore((s) => !!s.episode);
  return (
    <Canvas
      shadows
      dpr={[1, 1.75]}
      camera={{ position: [28, 14, 32], fov: 52, near: 0.15, far: 4500 }}
      gl={{ antialias: true, powerPreference: "high-performance", stencil: false }}
    >
      <ToneMappingSetup />
      <Environment />
      {hasEpisode && <SimulationController />}
      <PostFX />
    </Canvas>
  );
}
