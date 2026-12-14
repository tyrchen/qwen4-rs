import { useId } from "react";

interface TensaLogoProps {
  className?: string;
}

/**
 * Tactile CNC-milled obsidian + anodized terracotta-copper + ceramic-ivory
 * Tensor-T emblem for Tensa Studio (matches `public/favicon.svg`).
 */
export function TensaLogo({ className = "h-10 w-10" }: TensaLogoProps) {
  const uid = useId().replace(/:/g, "");
  const id = (name: string) => `tensa-${uid}-${name}`;

  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 64 64"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={id("chassis")} x1="10" y1="2" x2="54" y2="62" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#2F2C28" />
          <stop offset="45%" stopColor="#1B1917" />
          <stop offset="100%" stopColor="#0E0D0C" />
        </linearGradient>

        <linearGradient id={id("dish")} x1="32" y1="6" x2="32" y2="58" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#1A1816" />
          <stop offset="100%" stopColor="#121110" />
        </linearGradient>

        <radialGradient id={id("aura")} cx="32" cy="24" r="24" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#E68665" stopOpacity="0.30" />
          <stop offset="55%" stopColor="#D97757" stopOpacity="0.08" />
          <stop offset="100%" stopColor="#D97757" stopOpacity="0" />
        </radialGradient>

        <linearGradient id={id("rim")} x1="12" y1="2" x2="52" y2="62" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#F6D5C7" stopOpacity="0.55" />
          <stop offset="22%" stopColor="#7B736A" stopOpacity="0.28" />
          <stop offset="78%" stopColor="#2D2A26" stopOpacity="0.50" />
          <stop offset="100%" stopColor="#D97757" stopOpacity="0.40" />
        </linearGradient>

        <linearGradient id={id("wing-l")} x1="13" y1="16" x2="32" y2="26" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#F6AD91" />
          <stop offset="100%" stopColor="#DF7D5B" />
        </linearGradient>

        <linearGradient id={id("wing-r")} x1="32" y1="16" x2="51" y2="26" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#D97352" />
          <stop offset="100%" stopColor="#B65132" />
        </linearGradient>

        <linearGradient id={id("stem-l")} x1="27" y1="26" x2="32" y2="51" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#FFFDF9" />
          <stop offset="100%" stopColor="#EDE7DC" />
        </linearGradient>

        <linearGradient id={id("stem-r")} x1="32" y1="26" x2="37" y2="51" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#E5DFD3" />
          <stop offset="100%" stopColor="#C6BEB0" />
        </linearGradient>

        <linearGradient id={id("edge-hi")} x1="13" y1="16" x2="51" y2="16" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#FFE6DC" stopOpacity="0.35" />
          <stop offset="50%" stopColor="#FFF7F3" stopOpacity="0.95" />
          <stop offset="100%" stopColor="#FFE6DC" stopOpacity="0.25" />
        </linearGradient>
      </defs>

      <rect x="2" y="2" width="60" height="60" rx="14.5" fill={`url(#${id("chassis")})`} />
      <rect
        x="6"
        y="6"
        width="52"
        height="52"
        rx="11"
        fill={`url(#${id("dish")})`}
        stroke="#FFFFFF"
        strokeOpacity="0.05"
        strokeWidth="0.75"
      />

      <g stroke="#FAF8F3" strokeOpacity="0.11" strokeWidth="0.85" strokeLinecap="square">
        <path d="M11 15 V11 H15" />
        <path d="M49 11 H53 V15" />
        <path d="M11 49 V53 H15" />
        <path d="M49 53 H53 V49" />
      </g>

      <rect x="6" y="6" width="52" height="52" rx="11" fill={`url(#${id("aura")})`} />
      <rect
        x="2.5"
        y="2.5"
        width="59"
        height="59"
        rx="14"
        stroke={`url(#${id("rim")})`}
        strokeWidth="1"
      />

      <path
        d="M13.5 18.2 H50.5 L46.2 26.8 H37.4 V48.8 L32 52.8 L26.6 48.8 V26.8 H17.8 Z"
        fill="#000000"
        opacity="0.46"
      />

      <path d="M26.8 25.4 L32 28.6 V51.2 L26.8 47.4 Z" fill={`url(#${id("stem-l")})`} />
      <path d="M32 28.6 L37.2 25.4 V47.4 L32 51.2 Z" fill={`url(#${id("stem-r")})`} />

      <path d="M13 16.2 H32 V26.2 L26.8 23.2 H17.6 Z" fill={`url(#${id("wing-l")})`} />
      <path d="M32 16.2 H51 L46.4 23.2 H37.2 L32 26.2 Z" fill={`url(#${id("wing-r")})`} />

      <path
        d="M13.5 16.55 H50.5"
        stroke={`url(#${id("edge-hi")})`}
        strokeWidth="0.9"
        strokeLinecap="butt"
      />
      <path d="M32 16.5 V26.1" stroke="#FFF6F1" strokeOpacity="0.38" strokeWidth="0.65" />
      <path d="M32 28.7 V50.9" stroke="#FFFFFF" strokeOpacity="0.45" strokeWidth="0.65" />
    </svg>
  );
}
