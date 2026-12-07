interface SmartWasteLogoProps {
  className?: string;
  tone?: "light" | "dark" | "green";
}

/**
 * Minimalist SmartWaste AI mark: four object-detection bounding brackets
 * framing a geometric eco leaf (computer vision + sustainable waste sorting).
 */
export function SmartWasteLogo({
  className = "h-6 w-6 shrink-0",
  tone = "light",
}: SmartWasteLogoProps) {
  const bracketClass =
    tone === "light" ? "stroke-ds-cohere-black" : "stroke-ds-pale-green";
  const leafClass =
    tone === "light" ? "fill-ds-deep-green" : "fill-ds-pale-green";
  const veinClass =
    tone === "dark"
      ? "stroke-ds-primary"
      : tone === "green"
        ? "stroke-ds-deep-green"
        : "stroke-ds-canvas";

  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      {/* Object-detection corner brackets */}
      <path
        d="M3 8.5V5.5A2.5 2.5 0 0 1 5.5 3H8.5M15.5 3H18.5A2.5 2.5 0 0 1 21 5.5V8.5M21 15.5V18.5A2.5 2.5 0 0 1 18.5 21H15.5M8.5 21H5.5A2.5 2.5 0 0 1 3 18.5V15.5"
        className={bracketClass}
        strokeWidth="1.75"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      {/* Minimalist eco leaf inside the detection frame */}
      <path
        d="M7.5 16.5C7.5 11.2 11.2 7.5 16.5 7.5C16.5 12.8 12.8 16.5 7.5 16.5Z"
        className={leafClass}
      />
      {/* Negative-space leaf vein */}
      <path
        d="M7.5 16.5L12.75 11.25"
        className={veinClass}
        strokeWidth="1.5"
        strokeLinecap="round"
      />
    </svg>
  );
}
