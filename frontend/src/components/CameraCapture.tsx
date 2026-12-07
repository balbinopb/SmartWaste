"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Camera, CameraOff, Play, Square } from "lucide-react";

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
        "Camera API is unavailable in this browser context. Use HTTPS (e.g., Vercel) or localhost."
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
      const msg =
        err instanceof Error ? err.message : "Camera permission denied or no camera detected.";
      setCameraError(msg);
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
    <div className="space-y-3">
      <div className="relative overflow-hidden rounded-xl border border-[#dcebe0] bg-[#0f1f18] aspect-video flex items-center justify-center">
        <video
          ref={videoRef}
          playsInline
          muted
          className={`h-full w-full object-cover ${isActive ? "block" : "hidden"}`}
        />
        {!isActive && (
          <div className="flex flex-col items-center gap-2 p-6 text-center text-[#c9dfd2]">
            <Camera className="h-8 w-8 text-[#58ad83]" />
            <p className="text-sm font-medium">Camera preview inactive</p>
            <p className="max-w-xs text-xs text-[#8da799]">
              Start your camera to capture waste photos or run near real-time auto-scan.
            </p>
          </div>
        )}
        {isAutoScanning && (
          <span className="absolute left-3 top-3 inline-flex items-center gap-1.5 rounded-full bg-emerald-600/90 px-2.5 py-1 text-xs font-semibold text-white">
            <span className="h-2 w-2 animate-pulse rounded-full bg-white" />
            Auto-scanning…
          </span>
        )}
      </div>

      {cameraError && (
        <p className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
          {cameraError}
        </p>
      )}

      <div className="flex flex-wrap gap-2">
        {!isActive ? (
          <button
            type="button"
            onClick={startCamera}
            className="inline-flex items-center gap-2 rounded-xl bg-[#13845d] px-4 py-2 text-sm font-semibold text-white hover:bg-[#0d6949] transition-colors"
          >
            <Camera className="h-4 w-4" />
            Start Camera
          </button>
        ) : (
          <>
            <button
              type="button"
              disabled={disabled || isCapturing || isAutoScanning}
              onClick={captureSingle}
              className="inline-flex items-center gap-2 rounded-xl bg-[#13845d] px-4 py-2 text-sm font-semibold text-white hover:bg-[#0d6949] disabled:opacity-50 transition-colors"
            >
              <Camera className="h-4 w-4" />
              {isCapturing ? "Analyzing…" : "Capture & Detect"}
            </button>

            <button
              type="button"
              disabled={disabled}
              onClick={toggleAutoScan}
              className={`inline-flex items-center gap-2 rounded-xl border px-3.5 py-2 text-sm font-semibold transition-colors disabled:opacity-50 ${
                isAutoScanning
                  ? "border-amber-300 bg-amber-50 text-amber-800 hover:bg-amber-100"
                  : "border-[#cfe3d5] bg-[#f4f8f5] text-[#18352a] hover:bg-[#e5f4eb]"
              }`}
            >
              {isAutoScanning ? (
                <>
                  <Square className="h-3.5 w-3.5" /> Stop Auto-Scan
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5" /> Live Auto-Scan
                </>
              )}
            </button>

            <button
              type="button"
              onClick={stopCamera}
              className="inline-flex items-center gap-2 rounded-xl border border-[#e5ece7] bg-white px-3.5 py-2 text-sm font-medium text-[#64736b] hover:bg-slate-50 transition-colors"
            >
              <CameraOff className="h-4 w-4" />
              Stop
            </button>
          </>
        )}
      </div>
    </div>
  );
}
