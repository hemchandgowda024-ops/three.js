import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

export default function PlotlyScientificChart({
  data,
  layout = {},
  className = "w-full h-80",
}: {
  data: any[];
  layout?: Record<string, any>;
  className?: string;
}) {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !data?.length) return;

    const mergedLayout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(7,27,46,0.35)",
      font: { color: "#94A3B8", family: "Inter, sans-serif", size: 11 },
      margin: { t: 28, r: 16, b: 36, l: 46 },
      autosize: true,
      ...layout,
    };

    Plotly.react(el, data, mergedLayout, { responsive: true, displaylogo: false });

    const observer = new ResizeObserver(() => {
      if (containerRef.current) {
        Plotly.Plots.resize(containerRef.current);
      }
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
      Plotly.purge(el);
    };
  }, [data, layout]);

  return <div ref={containerRef} className={className} />;
}
