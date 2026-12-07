"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Camera, CameraOff, Play, Square } from "lucide-react";
import { SmartWasteLogo } from "./SmartWasteLogo";

interface CameraCaptureProps {
  disabled: boolean;
  onCaptureFrame: (blob: Blob, filename: string, previewUrl: string) => Promise<void>;
}

export function CameraCapture({ disabled, onCaptureFrame }: CameraCaptureProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const autoScanRef = useRef(false);

  const [isActive, setIsActive] = useState(false);
  const [isAutoScanning, setIsAutoScanning] = useState(false);
  const [isCapturing, setIsCapturing] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const stopCamera = useCallback(() => {
    autoScanRef.current = false;
    setIsAutoScanning(false);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsActive(false);
  }, []);

  useEffect(() => {
    return () => stopCamera();
  }, [stopCamera]);

  const startCamera = async () => {
    setCameraError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError(
        "Camera API is unavailable here. Open over HTTPS (Vercel) or localhost."
      );
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setIsActive(true);
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? `${err.message}. Allow camera access in your browser settings and try again.`
          : "Camera permission denied or unavailable. Allow access and retry."
      );
    }
  };

  const captureSingle = useCallback(async () => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0 || video.videoHeight === 0) return;

    const maxDim = 960;
    const scale = Math.min(1, maxDim / Math.max(video.videoWidth, video.videoHeight));
    const width = Math.round(video.videoWidth * scale);
    const height = Math.round(video.videoHeight * scale);

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, width, height);

    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), "image/jpeg", 0.88)
    );
    if (!blob) return;

    const previewUrl = URL.createObjectURL(blob);
    setIsCapturing(true);
    try {
      await onCaptureFrame(blob, `camera_${Date.now()}.jpg`, previewUrl);
    } finally {
      setIsCapturing(false);
    }
  }, [onCaptureFrame]);

  const toggleAutoScan = async () => {
    if (autoScanRef.current) {
      autoScanRef.current = false;
      setIsAutoScanning(false);
      return;
    }
    autoScanRef.current = true;
    setIsAutoScanning(true);

    while (autoScanRef.current) {
      try {
        await captureSingle();
      } catch {
        autoScanRef.current = false;
        setIsAutoScanning(false);
        break;
      }
      if (!autoScanRef.current) break;
      await new Promise((r) => setTimeout(r, 400));
    }
  };

  return (
    <div className="space-y-4">
      <div className="relative flex aspect-video items-center justify-center overflow-hidden rounded-ds-sm border border-white/15 bg-black/60">
        <video
          ref={videoRef}
          playsInline
          muted
          className={`h-full w-full object-cover ${isActive ? "block" : "hidden"}`}
        />
        {!isActive && (
          <div className="flex flex-col items-center gap-2.5 p-6 text-center">
            <SmartWasteLogo tone="dark" className="h-14 w-14 shrink-0" />
            <p className="text-sm font-medium text-white">Live camera stream inactive</p>
            <p className="max-w-sm text-xs text-ds-muted">
              Enable your laptop or phone camera to run snapshot or sequential live
              detection against the Hugging Face Space backend.
            </p>
          </div>
        )}
        {isAutoScanning && (
          <span className="absolute start-3 top-3 inline-flex items-center gap-1.5 rounded-ds-pill bg-ds-deep-green px-3 py-1 font-mono-label text-xs uppercase text-ds-pale-green">
            <span
              className="h-2 w-2 shrink-0 rounded-full bg-ds-pale-green motion-safe:animate-pulse"
              aria-hidden="true"
            />
            Auto-Scan Active
          </span>
        )}
      </div>

      <div role="alert" aria-live="assertive">
        {cameraError && (
          <p className="rounded-ds-sm border border-ds-danger-border-dark bg-ds-danger-bg-dark px-3 py-2 text-xs text-ds-danger-text-dark">
            {cameraError}
          </p>
        )}
      </div>

      <div className="flex flex-wrap gap-2.5">
        {!isActive ? (
          <button
            type="button"
            onClick={startCamera}
            className="inline-flex items-center gap-2 rounded-ds-pill bg-ds-canvas ps-4 pe-5 py-2.5 text-sm font-medium text-ds-primary transition-[scale,opacity] duration-150 ease-out hover:opacity-90 enabled:active:scale-[0.96]"
          >
            <Camera
              className="h-4 w-4 shrink-0"
              strokeWidth={2}
              absoluteStrokeWidth
              aria-hidden="true"
            />
            Enable Camera
          </button>
        ) : (
          <>
            <button
              type="button"
              disabled={disabled || isCapturing || isAutoScanning}
              onClick={captureSingle}
              className="inline-flex items-center gap-2 rounded-ds-pill bg-ds-canvas ps-4 pe-5 py-2.5 text-sm font-medium text-ds-primary transition-[scale,opacity] duration-150 ease-out hover:opacity-90 enabled:active:scale-[0.96] disabled:opacity-40"
            >
              <Camera
                className="h-4 w-4 shrink-0"
                strokeWidth={2}
                absoluteStrokeWidth
                aria-hidden="true"
              />
              {isCapturing ? "Analyzing…" : "Capture & Detect"}
            </button>

            <button
              type="button"
              disabled={disabled}
              aria-pressed={isAutoScanning}
              onClick={toggleAutoScan}
              className={`inline-flex items-center gap-2 rounded-ds-pill border ps-3.5 pe-4 py-2.5 text-sm font-medium transition-[scale,color,background-color,border-color] duration-150 ease-out enabled:active:scale-[0.96] disabled:opacity-40 ${
                isAutoScanning
                  ? "border-ds-danger-border-dark bg-ds-danger-bg-dark text-ds-danger-text-dark"
                  : "border-ds-border-control-dark text-white hover:bg-white/10"
              }`}
            >
              {isAutoScanning ? (
                <>
                  <Square
                    className="h-3.5 w-3.5 shrink-0"
                    strokeWidth={2}
                    absoluteStrokeWidth
                    aria-hidden="true"
                  />
                  Stop Auto-Scan
                </>
              ) : (
                <>
                  <Play
                    className="h-3.5 w-3.5 shrink-0 ltr:translate-x-px rtl:-translate-x-px"
                    strokeWidth={2}
                    absoluteStrokeWidth
                    aria-hidden="true"
                  />
                  Live Auto-Scan
                </>
              )}
            </button>

            <button
              type="button"
              onClick={stopCamera}
              className="inline-flex items-center gap-2 rounded-ds-pill border border-ds-border-control-dark ps-3.5 pe-4 py-2.5 text-sm text-ds-muted transition-[scale,color,background-color,border-color] duration-150 ease-out hover:text-white enabled:active:scale-[0.96]"
            >
              <CameraOff
                className="h-4 w-4 shrink-0"
                strokeWidth={1.75}
                absoluteStrokeWidth
                aria-hidden="true"
              />
              Stop
            </button>
          </>
        )}
      </div>
    </div>
  );
}
