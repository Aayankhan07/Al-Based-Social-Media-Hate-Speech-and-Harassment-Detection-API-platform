import { regionStyle } from "@/lib/image";
import type { Region } from "@/lib/types";

export function RegionOverlay({ src, regions }: { src: string; regions: Region[] }) {
  return (
    <div className="relative inline-block max-w-full">
      {/* eslint-disable-next-line @next/next/no-img-element -- local object URL, not optimisable */}
      <img src={src} alt="Uploaded image" className="block max-h-96 max-w-full rounded-md border" />
      {regions.map((r, i) => (
        <div
          key={i}
          data-testid="region"
          aria-label={`Region weight ${r.weight.toFixed(2)}`}
          title={`weight ${r.weight.toFixed(2)}`}
          className="absolute rounded-sm border-2 border-red-600"
          style={{
            ...regionStyle(r),
            backgroundColor: `rgba(220, 38, 38, ${0.15 + 0.25 * r.weight})`,
          }}
        />
      ))}
    </div>
  );
}
