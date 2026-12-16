"use client";

import { MotionConfig } from "framer-motion";

/** Follows the system's "reduce motion" setting for every Framer Motion animation. */
export function Motion({ children }: { children: React.ReactNode }) {
  return <MotionConfig reducedMotion="user">{children}</MotionConfig>;
}
